import os
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.append(parent_dir)

from src.dataset import PianoTranscriptionDataset
from src.model import MultiHeadPianoCRNN

def extract_onsets_offsets(frame_targets):
    """Dynamically calculates onsets and offsets from standard frame targets."""
    padded = F.pad(frame_targets, (0, 0, 1, 0))
    diff = padded[:, 1:, :] - padded[:, :-1, :]
    onsets = (diff == 1).float()
    offsets = (diff == -1).float()
    return onsets, offsets

def build_transfer_model(device):
    print("\nBuilding Multi-Head Architecture & Performing Weight Surgery...")
    model = MultiHeadPianoCRNN().to(device)
    
    # Load single head Epoch 57 weights
    checkpoint_path = "./weights/piano_model_epoch_57.pt"
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Could not find {checkpoint_path}. Check the path.")
        
    old_state_dict = torch.load(checkpoint_path, map_location=device, weights_only=True)
    
    # Filter out the old 'fc' layer weights and keep CNN and LSTM
    pretrained_dict = {k: v for k, v in old_state_dict.items() if 'fc.' not in k}
    
    # Inject into new model
    model_dict = model.state_dict()
    model_dict.update(pretrained_dict)
    model.load_state_dict(model_dict)
    
    # FREEZE THE BACKBONE
    frozen_layers = 0
    for name, param in model.named_parameters():
        if 'head' not in name:
            param.requires_grad = False
            frozen_layers += 1
            
    print(f"Successfully loaded and frozen {frozen_layers} layers. Only 3 output heads will be trained.")
    return model

def train_transfer():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"--- Running Transfer Learning Pipeline on: {device} ---")

    batch_size = 4
    learning_rate = 0.001 # Higher LR is safe here because we are training heads from scratch
    epochs = 15

    print("Parsing dataset metadata...")
    base_dataset = PianoTranscriptionDataset(
        csv_file="maestro_subset_40.csv",
        spec_dir="./data/spectrograms/",
        midi_dir="./data/midi/"
    )
    
    df = base_dataset.df
    train_indices = df[df['split'] == 'train'].index.tolist()
    train_loader = DataLoader(Subset(base_dataset, train_indices), batch_size=batch_size, shuffle=True)
    
    model = build_transfer_model(device)
    
    # IMPORTANT: Only pass the parameters that require gradients to the optimizer
    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()), 
        lr=learning_rate
    )
    
    pos_weight = torch.tensor([10.0]).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)    
    
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        
        for specs, frame_targets in tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs} [Transfer Training]"):
            specs = specs.to(device)
            # Shape: [Batch, Time, 88]
            frame_targets = frame_targets.permute(0, 2, 1).to(device)
            
            # Generate the onset/offset targets on the fly
            onset_targets, offset_targets = extract_onsets_offsets(frame_targets)
            
            optimizer.zero_grad()
            
            # Forward pass through the frozen backbone and active heads
            pred_onsets, pred_frames, pred_offsets = model(specs)
            
            # Calculate composite loss
            loss_onset = criterion(pred_onsets, onset_targets)
            loss_frame = criterion(pred_frames, frame_targets)
            loss_offset = criterion(pred_offsets, offset_targets)
            
            # Onsets are usually the hardest to predict, so we can give them equal weight
            total_loss = loss_onset + loss_frame + loss_offset
            
            total_loss.backward()
            optimizer.step()
            
            running_loss += total_loss.item()
            
        print(f"\nEpoch {epoch+1} Complete. Average Combined Loss: {running_loss/len(train_loader):.4f}\n")
        
        os.makedirs("./weights", exist_ok=True)
        torch.save(model.state_dict(), f"./weights/multihead_epoch_{epoch+1}.pt")

if __name__ == "__main__":
    train_transfer()