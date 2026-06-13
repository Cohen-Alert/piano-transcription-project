import os
import torch
import numpy as np
import pandas as pd
from torch.utils.data import Dataset
import pretty_midi

class PianoTranscriptionDataset(Dataset):
    def __init__(self, csv_file, spec_dir, midi_dir, sr=16000, hop_length=512, segment_length=1000):
        self.df = pd.read_csv(csv_file)
        self.spec_dir = spec_dir
        self.midi_dir = midi_dir
        self.hop_length = hop_length
        self.sr = sr
        # segment_length=1000 frames is roughly ~32 seconds of audio per training instance
        self.segment_length = segment_length 

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        
        # 1. Load the preprocessed spectrogram array
        audio_rel_path = row['audio_filename']
        spec_rel_path = audio_rel_path.replace('.wav', '.npy') 
        spec_path = os.path.join(self.spec_dir, spec_rel_path)
        
        spectrogram = np.load(spec_path) # Shape: [Freq, Total_Time_Steps]
        
        # 2. Load the corresponding paired MIDI file
        midi_path = os.path.join(self.midi_dir, row['midi_filename'])
        pm = pretty_midi.PrettyMIDI(midi_path)
        
        # Compute time resolution
        fs = self.sr / self.hop_length
        
        # Extract piano roll matrix
        piano_roll = pm.get_piano_roll(fs=fs)
        piano_roll_88 = piano_roll[21:109, :] # Shape: [88, Total_Time_Steps]
        
        # Align timestamps initially
        target_time_steps = spectrogram.shape[1] 
        piano_roll_88 = piano_roll_88[:, :target_time_steps]
        
        if piano_roll_88.shape[1] < target_time_steps:
            pad_width = target_time_steps - piano_roll_88.shape[1]
            piano_roll_88 = np.pad(piano_roll_88, ((0,0), (0, pad_width)), mode='constant')

        piano_roll_binary = (piano_roll_88 > 0).astype(np.float32)

        # --- RANDOM SEGMENT SAMPLING ---
        # Extract a uniform, fixed-size chunk so PyTorch can stack them smoothly into batches
        total_frames = spectrogram.shape[1]
        
        if total_frames > self.segment_length:
            # Pick a random window inside the song
            start_frame = np.random.randint(0, total_frames - self.segment_length)
            spectrogram = spectrogram[:, start_frame : start_frame + self.segment_length]
            piano_roll_binary = piano_roll_binary[:, start_frame : start_frame + self.segment_length]
        else:
            # Fallback: if the performance is somehow ultra-short, pad it out to 1000 frames
            pad_len = self.segment_length - total_frames
            spectrogram = np.pad(spectrogram, ((0, 0), (0, pad_len)), mode='constant')
            piano_roll_binary = np.pad(piano_roll_binary, ((0, 0), (0, pad_len)), mode='constant')
        # ----------------------------------------

        return torch.tensor(spectrogram, dtype=torch.float32), torch.tensor(piano_roll_binary, dtype=torch.float32)