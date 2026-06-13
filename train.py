import os
import sys
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm
from sklearn.metrics import precision_recall_fscore_support, accuracy_score

# Ensure root workspace pathing is supported
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.append(parent_dir)

from src.dataset import PianoTranscriptionDataset
from src.model import PianoCRNN

def evaluate_loader(model, dataloader, criterion, device, desc="Evaluating"):
    """Helper function to calculate metrics over an entire dataloader split."""
    model.eval()
    running_loss = 0.0
    
    all_targets = []
    all_predictions = []
    
    with torch.no_grad():
        for specs, targets in dataloader:
            specs = specs.to(device)
            targets = targets.permute(0, 2, 1).to(device) # Shape: [Batch, Time, 88]
            
            outputs = model(specs)
            loss = criterion(outputs, targets)
            running_loss += loss.item()
            
            # --- UPDATED: Apply sigmoid to raw outputs before checking the 0.5 threshold ---
            probabilities = torch.sigmoid(outputs)
            preds_binary = (probabilities > 0.5).cpu().numpy().astype(int)
            targets_np = targets.cpu().numpy().astype(int)
            
            # Flatten across batches and time frames for scikit-learn metrics
            all_predictions.append(preds_binary.reshape(-1, 88))
            all_targets.append(targets_np.reshape(-1, 88))
            
    # Concatenate all batches together
    all_predictions = np.vstack(all_predictions)
    all_targets = np.vstack(all_targets)
    
    # Calculate Metrics
    avg_loss = running_loss / len(dataloader)
    
    # Flatten completely to calculate micro-averaged metrics across all active note states
    y_true = all_targets.ravel()
    y_pred = all_predictions.ravel()
    
    accuracy = accuracy_score(y_true, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average='binary', zero_division=0)
    
    return avg_loss, accuracy, precision, recall, f1

def train_model():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n--- Running Comprehensive Training Pipeline on: {device} ---")

    # Hyperparameters
    batch_size = 4
    learning_rate = 0.0002
    epochs = 60

    # 1. Base Dataset
    print("Parsing dataset metadata...")
    base_dataset = PianoTranscriptionDataset(
        csv_file="maestro_subset_40.csv",
        spec_dir="./data/spectrograms/",
        midi_dir="./data/midi/"
    )
    
    # Read the dataset's internal DataFrame to split indices based on the CSV metadata tags
    df = base_dataset.df
    train_indices = df[df['split'] == 'train'].index.tolist()
    val_indices = df[df['split'] == 'validation'].index.tolist()
    test_indices = df[df['split'] == 'test'].index.tolist()
    
    # Create isolated Subsets for processing
    train_loader = DataLoader(Subset(base_dataset, train_indices), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(Subset(base_dataset, val_indices), batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(Subset(base_dataset, test_indices), batch_size=batch_size, shuffle=False)
    
    print(f"Data Split Loaded -> Train: {len(train_indices)} | Val: {len(val_indices)} | Test: {len(test_indices)}")

    # Initialize Model, Objective, Optimizer
    model = PianoCRNN().to(device)
    # Tell the model that finding an active note (1) is 10x more important than finding silence (0)

    pos_weight = torch.tensor([10.0]).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)    
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=2, verbose=True)

    #Restart from epoch 43 weights if they exist
    checkpoint_path = "./weights/piano_model_epoch_43.pt"
    if os.path.exists(checkpoint_path):
        print(f"\nLoading saved weights from {checkpoint_path}...")
        model.load_state_dict(torch.load(checkpoint_path, weights_only=True))
    else:
        print("\nCould not find Epoch 43 weights! Make sure the path is correct.")
    # --------------------------------------------

    for epoch in range(43,epochs):
        model.train()
        train_running_loss = 0.0
        
        # Training Phase progress bar
        for specs, targets in tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs} [Training]"):
            specs = specs.to(device)
            targets = targets.permute(0, 2, 1).to(device)

            optimizer.zero_grad()
            outputs = model(specs)
            
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
            
            train_running_loss += loss.item()
            
        # 2. Evaluate performance over all splits at the end of the epoch
        print(f"\n=== Metrics Dashboard: End of Epoch {epoch+1} ===")
        
        # Calculate evaluation arrays
        t_loss, t_acc, t_prec, t_rec, t_f1 = evaluate_loader(model, train_loader, criterion, device)
        v_loss, v_acc, v_prec, v_rec, v_f1 = evaluate_loader(model, val_loader, criterion, device)
        te_loss, te_acc, te_prec, te_rec, te_f1 = evaluate_loader(model, test_loader, criterion, device)
        
        print(f"Split      | Loss    | Accuracy | Precision | Recall  | F1-Score")
        print(f"------------------------------------------------------------------")
        print(f"TRAIN      | {t_loss:.4f}  | {t_acc*100:.2f}%   | {t_prec:.4f}    | {t_rec:.4f}  | {t_f1:.4f}")
        print(f"VALIDATION | {v_loss:.4f}  | {v_acc*100:.2f}%   | {v_prec:.4f}    | {v_rec:.4f}  | {v_f1:.4f}")
        print(f"TEST       | {te_loss:.4f}  | {te_acc*100:.2f}%   | {te_prec:.4f}    | {te_rec:.4f}  | {te_f1:.4f}")
        print("========================================================\n")
        scheduler.step(v_loss)
        # Save structural weights check
        os.makedirs("./weights", exist_ok=True)
        torch.save(model.state_dict(), f"./weights/piano_model_epoch_{epoch+1}.pt")

if __name__ == "__main__":
    train_model()