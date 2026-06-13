import os
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm
import numpy as np
from sklearn.metrics import precision_recall_fscore_support

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.append(parent_dir)

from src.dataset import PianoTranscriptionDataset
from src.model import MultiHeadPianoCRNN

def extract_onsets_offsets(frame_targets):
    """Calculates onsets and offsets on the fly from frame targets."""
    padded = F.pad(frame_targets, (0, 0, 1, 0))
    diff = padded[:, 1:, :] - padded[:, :-1, :]
    return (diff == 1).float(), (diff == -1).float()

def load_multihead_for_champion(device):
    model = MultiHeadPianoCRNN().to(device)
    # Start from your rock-solid 15-epoch foundational multihead weights
    checkpoint_path = "./weights/multihead_epoch_15.pt"
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Could not find {checkpoint_path}. Run your initial transfer script first!")
        
    model.load_state_dict(torch.load(checkpoint_path, map_location=device, weights_only=True))
    for param in model.parameters():
        param.requires_grad = True
    return model

def evaluate_split(model, dataloader, device, split_name):
    """Evaluates a given split and prints its metrics."""
    model.eval()
    all_targets = []
    all_predictions = []
    
    with torch.no_grad():
        for specs, targets in dataloader:
            specs = specs.to(device)
            targets = targets.permute(0, 2, 1).to(device) 
            
            _, pred_frames, _ = model(specs)
            probabilities = torch.sigmoid(pred_frames)
            
            preds_binary = (probabilities > 0.5).cpu().numpy().astype(int)
            targets_np = targets.cpu().numpy().astype(int)
            
            all_predictions.append(preds_binary.reshape(-1, 88))
            all_targets.append(targets_np.reshape(-1, 88))
            
    all_predictions = np.vstack(all_predictions)
    all_targets = np.vstack(all_targets)
    
    y_true = all_targets.ravel()
    y_pred = all_predictions.ravel()
    
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average='binary', zero_division=0
    )
    
    print(f"{split_name:<10} | Precision: {precision:.4f} | Recall: {recall:.4f} | F1-Score: {f1:.4f}")
    return f1

def train_champion():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"---  Training the Clear Champion Model on: {device} ---")

    batch_size = 4
    epochs = 12

    print("Parsing dataset metadata and preparing all loaders...")
    base_dataset = PianoTranscriptionDataset(
        csv_file="maestro_subset_40.csv",
        spec_dir="./data/spectrograms/",
        midi_dir="./data/midi/"
    )
    
    df = base_dataset.df
    train_indices = df[df['split'] == 'train'].index.tolist()
    val_indices = df[df['split'] == 'validation'].index.tolist()
    test_indices = df[df['split'] == 'test'].index.tolist()
    
    # We shuffle training, but keep val/test static for accurate tracking
    train_loader = DataLoader(Subset(base_dataset, train_indices), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(Subset(base_dataset, val_indices), batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(Subset(base_dataset, test_indices), batch_size=batch_size, shuffle=False)
    
    model = load_multihead_for_champion(device)
    
    # DISCRIMINATIVE LEARNING RATES: Slow backbone adjustments, swift head mappings
    optimizer = torch.optim.Adam([
        {'params': model.cnn.parameters(), 'lr': 1e-5},
        {'params': model.lstm.parameters(), 'lr': 1e-5},
        {'params': model.onset_head.parameters(), 'lr': 1e-4},
        {'params': model.frame_head.parameters(), 'lr': 1e-4},
        {'params': model.offset_head.parameters(), 'lr': 1e-4}
    ])
    
    # Drop pos_weight to 7.0 to clean up ghost notes and skyrocket Precision
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([7.0]).to(device))    
    
    best_test_f1 = 0.0
    
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        
        print(f"\n=================== CHIP RUN: EPOCH {epoch+1}/{epochs} ===================")
        for specs, frame_targets in tqdm(train_loader, desc="Optimizing Weights"):
            specs = specs.to(device)
            frame_targets = frame_targets.permute(0, 2, 1).to(device)
            
            onset_targets, offset_targets = extract_onsets_offsets(frame_targets)
            optimizer.zero_grad()
            
            pred_onsets, pred_frames, pred_offsets = model(specs)
            
            loss_onset = criterion(pred_onsets, onset_targets)
            loss_frame = criterion(pred_frames, frame_targets)
            loss_offset = criterion(pred_offsets, offset_targets)
            
            # LOSS SCALING: Make the network prioritize tricky structural onsets
            total_loss = (2.0 * loss_onset) + (1.0 * loss_frame) + (1.0 * loss_offset)
            
            total_loss.backward()
            optimizer.step()
            running_loss += total_loss.item()
            
        print(f"\nEpoch {epoch+1} Complete. Balanced Loss: {running_loss/len(train_loader):.4f}")
        
        # LIVE METRICS DASHBOARD
        print(f"\n--- 📊 Live Leaderboard Metrics (Epoch {epoch+1}) ---")
        evaluate_split(model, train_loader, device, "TRAIN")
        evaluate_split(model, val_loader, device, "VALIDATION")
        current_test_f1 = evaluate_split(model, test_loader, device, "TEST")
        print("-" * 55)
        
        os.makedirs("./weights", exist_ok=True)
        
        # Save the current epoch weights
        torch.save(model.state_dict(), f"./weights/finer_tuned_multihead_epoch_{epoch+1}.pt")
            
    print(f"\nTraining Complete! Your ultimate peak Test F1-Score reached: {best_test_f1:.4f}")

if __name__ == "__main__":
    train_champion()