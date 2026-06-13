import torch
import torch.nn as nn

class PianoCRNN(nn.Module):
    def __init__(self, input_freq_bins=128): 
        super(PianoCRNN, self).__init__()
        
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(2, 1)), 
            
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(2, 1))
        )
        
        reduced_freq = input_freq_bins // 4 
        rnn_input_size = 64 * reduced_freq 

        self.lstm = nn.LSTM(input_size=rnn_input_size, hidden_size=256, 
                            num_layers=2, batch_first=True, bidirectional=True)
        
        self.fc = nn.Linear(512, 88) 
        
    def forward(self, x):
        x = x.unsqueeze(1) 
        x = self.cnn(x)    
        
        x = x.permute(0, 3, 1, 2) 
        batch_size, time_steps, _, _ = x.shape
        x = x.reshape(batch_size, time_steps, -1) 
        
        x, _ = self.lstm(x) 
        out = self.fc(x)
        return out

# --- NEW MULTI-HEAD ARCHITECTURE ---

class MultiHeadPianoCRNN(nn.Module):
    def __init__(self, input_freq_bins=128): 
        super(MultiHeadPianoCRNN, self).__init__()
        
        # 1. original CNN + LSTM backbone remains unchanged
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(2, 1)), 
            
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(2, 1))
        )
        
        reduced_freq = input_freq_bins // 4 
        rnn_input_size = 64 * reduced_freq 

        self.lstm = nn.LSTM(input_size=rnn_input_size, hidden_size=256, 
                            num_layers=2, batch_first=True, bidirectional=True)
        
        # 2. THE THREE NEW INDEPENDENT HEADS
        self.onset_head = nn.Linear(512, 88)
        self.frame_head = nn.Linear(512, 88)
        self.offset_head = nn.Linear(512, 88)
        
    def forward(self, x):
        x = x.unsqueeze(1) 
        x = self.cnn(x)    
        
        x = x.permute(0, 3, 1, 2) 
        batch_size, time_steps, _, _ = x.shape
        x = x.reshape(batch_size, time_steps, -1) 
        
        x, _ = self.lstm(x) 
        
        # 3. SPLIT THE OUTPUT
        onsets = self.onset_head(x)
        frames = self.frame_head(x)
        offsets = self.offset_head(x)
        
        return onsets, frames, offsets