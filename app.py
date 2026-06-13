import os
import sys
import torch
import torch.nn.functional as F
import tempfile
import numpy as np
import gradio as gr
import pretty_midi
import librosa
import webview 
import subprocess

# --- PATH CONFIGURATION ---
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.append(parent_dir)

from src.model import MultiHeadPianoCRNN

MODEL_WEIGHTS_PATH = os.path.join(current_dir, "weights", "finer_tuned_multihead_epoch_7.pt") 
SAMPLE_RATE = 16000
HOP_LENGTH = 512
N_MELS = 128
SEGMENT_LENGTH = 1000  # Matches your training dataset exactly

# ==========================================
# INFERENCE ENGINE
# ==========================================

def process_audio_to_features(wav_path):
    # 1. Load audio at 16kHz mono
    y, sr = librosa.load(wav_path, sr=SAMPLE_RATE, mono=True)
    
    # 2. Extract Mel Spectrogram
    melspec = librosa.feature.melspectrogram(
        y=y, 
        sr=SAMPLE_RATE, 
        n_fft=2048, 
        hop_length=HOP_LENGTH, 
        n_mels=N_MELS, 
        fmin=20, 
        fmax=8000
    )
    
    # 3. Convert to dB log scale
    log_melspec = librosa.power_to_db(melspec, ref=np.max)
    
    # Return shape: [128, Total_Frames]
    return torch.tensor(log_melspec, dtype=torch.float32)

def generate_midi_from_probs(probs):
    """
    Translates binary frames back into clean, playable MIDI events.
    """
    pm = pretty_midi.PrettyMIDI()
    piano_program = pretty_midi.instrument_name_to_program('Acoustic Grand Piano')
    piano = pretty_midi.Instrument(program=piano_program)
    
    frame_time = HOP_LENGTH / SAMPLE_RATE
    active_notes = {}
    
    for frame_idx, frame in enumerate(probs):
        current_time = frame_idx * frame_time
        for note_idx, prob in enumerate(frame):
            midi_note = note_idx + 21  # 0-87 maps to piano keys 21-108
            
            if prob > 0.5:
                if midi_note not in active_notes:
                    active_notes[midi_note] = current_time
            else:
                if midi_note in active_notes:
                    start_time = active_notes.pop(midi_note)
                    if current_time - start_time > 0.05: # Ignore micro glitches
                        note = pretty_midi.Note(
                            velocity=100, pitch=midi_note, start=start_time, end=current_time
                        )
                        piano.notes.append(note)
                        
    for midi_note, start_time in active_notes.items():
        note = pretty_midi.Note(
            velocity=100, pitch=midi_note, start=start_time, end=(len(probs) * frame_time)
        )
        piano.notes.append(note)
                    
    pm.instruments.append(piano)
    return pm


def open_in_midi_sheet_music(midi_path):
    """
    Launches the MidiSheetMusic executable and forces it to automatically 
    load the freshly transcribed MIDI file path string.
    """
    if not midi_path or not os.path.exists(midi_path):
        return "⚠️ Please transcribe an audio file first before opening the viewer."
    
    # Locate the executable right next to app.py
    exe_path = os.path.join(current_dir, "MidiSheetMusic-2.6.2.exe")
    
    if not os.path.exists(exe_path):
        return f"⚠️ Configuration Error: Place 'MidiSheetMusic-2.6.2.exe' inside: {current_dir}"
    
    try:
        # Popen runs the application independently without locking up your Gradio app
        subprocess.Popen([exe_path, midi_path])
        return "🎼 Successfully launched Interactive Sheet Music Viewer!"
    except Exception as e:
        return f"❌ Failed to launch viewer: {str(e)}"


def transcription_pipeline(audio_file_path):
    if audio_file_path is None:
        return "Please upload a valid .wav file.", ""
        
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    model = MultiHeadPianoCRNN().to(device)
    if os.path.exists(MODEL_WEIGHTS_PATH):
        model.load_state_dict(torch.load(MODEL_WEIGHTS_PATH, map_location=device, weights_only=True))
    else:
        return f"Error: Could not find weights at {MODEL_WEIGHTS_PATH}", ""
    
    model.eval()
    
    try:
        # 1. Get raw spectrogram matching format: Shape [128, Total_Frames]
        full_spec = process_audio_to_features(audio_file_path)
        total_frames = full_spec.shape[1]
        
        stitched_probs = []
        
        # 2. CHUNK PROCESSING LOOP: Processes full audio in 1000 frame slices
        with torch.no_grad():
            for start in range(0, total_frames, SEGMENT_LENGTH):
                end = start + SEGMENT_LENGTH
                
                chunk = full_spec[:, start:end]
                
                if chunk.shape[1] < SEGMENT_LENGTH:
                    pad_len = SEGMENT_LENGTH - chunk.shape[1]
                    chunk = F.pad(chunk, (0, pad_len), mode='constant')
                    
                chunk_tensor = chunk.unsqueeze(0).to(device)
                
                _, pred_frames, _ = model(chunk_tensor)
                chunk_probs = torch.sigmoid(pred_frames).squeeze(0).cpu().numpy()
                
                if end > total_frames:
                    valid_len = total_frames - start
                    chunk_probs = chunk_probs[:valid_len, :]
                    
                stitched_probs.append(chunk_probs)
                
        # 3. Concatenate predictions
        final_probs = np.vstack(stitched_probs)
        
        # 4. Generate and save the MIDI file
        midi_data = generate_midi_from_probs(final_probs)
        temp_dir = tempfile.gettempdir()
        output_midi_path = os.path.join(temp_dir, "output_transcription.mid")
        midi_data.write(output_midi_path)
        
        status_msg = f"🏆 Transcription complete! Processed {total_frames} frames. MIDI generated successfully!"
        
        # Return path string explicitly
        return status_msg, str(output_midi_path)
            
    except Exception as e:
        return f"An error occurred during inference: {str(e)}", ""


# ==========================================
# DESKTOP UI WINDOW
# ==========================================

# Create a professional, modern theme
portfolio_theme = gr.themes.Soft(
    primary_hue="teal",
    neutral_hue="slate",
    font=[gr.themes.GoogleFont("Inter"), "sans-serif"]
)

with gr.Blocks(title="AI Piano Studio") as demo:
    
    # --- HEADER SECTION ---
    with gr.Row():
        with gr.Column():
            gr.Markdown(
                """
                <div style="text-align: center; padding: 10px;">
                    <h1 style="color: #2d3748; margin-bottom: 0px;">🎹 AI Piano Transcription Studio</h1>
                    <p style="color: #718096; font-size: 16px; margin-top: 5px;">
                        <i>Powered by Multi-Head CRNN Architecture</i>
                    </p>
                </div>
                """
            )
            
    gr.HTML("<hr style='border: 1px solid #e2e8f0; margin-top: 10px; margin-bottom: 20px;'/>")
    
    # --- MAIN WORKSPACE ---
    with gr.Row(equal_height=True):
        
        # LEFT PANEL: Inputs
        with gr.Column(scale=4, variant="panel"):
            gr.Markdown("### 📌 Step 1: Data Input")
            gr.Markdown("Upload an acoustic piano recording (`.wav`).")
            input_audio = gr.Audio(label="Audio Source", type="filepath")
            
            gr.HTML("<br>") 
            submit_btn = gr.Button("🚀 Execute AI Transcription", variant="primary", size="lg")
            
        # RIGHT PANEL: Outputs
        with gr.Column(scale=5, variant="panel"):
            gr.Markdown("### 📊 Step 2: System Outputs")
            status_output = gr.Textbox(label="Pipeline Status", interactive=False, lines=2)
            
            output_midi = gr.File(label="Standard MIDI (.mid)", interactive=False)
            
            gr.HTML("<br>")
            view_sheet_music_btn = gr.Button("🎼 Launch Interactive Sheet Music Viewer", variant="secondary", size="lg")

    # --- FOOTER ---
    with gr.Row():
        gr.Markdown(
            """
            <div style="text-align: center; color: #a0aec0; font-size: 12px; margin-top: 20px;">
                Software Engineering Project Portfolio Build • Local Deployment Environment
            </div>
            """
        )

    # --- EVENT TRIGGERS ---
    submit_btn.click(
        fn=transcription_pipeline,
        inputs=[input_audio],
        outputs=[status_output, output_midi]
    )
    
    view_sheet_music_btn.click(
        fn=open_in_midi_sheet_music,
        inputs=[output_midi],
        outputs=[status_output]
    )

if __name__ == "__main__":
    print("\n🚀 Launching Standalone Desktop Application")
    webview.settings['ALLOW_DOWNLOADS'] = True
    webview.create_window(
        title="AI Piano Transcription Studio", 
        url="http://127.0.0.1:7860",
        width=1100,
        height=850,
        resizable=True,
        background_color='#F7FAFC' 
    )
    demo.launch(prevent_thread_lock=True, show_error=True, theme=portfolio_theme)
    webview.start()
    demo.close()