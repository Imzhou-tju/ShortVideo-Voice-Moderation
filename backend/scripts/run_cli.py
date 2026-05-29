import os
import shutil
import csv
import logging
import sys

# Suppress ONNX Runtime Warnings
os.environ['ONNXRUNTIME_LOG_LEVEL'] = '3'

# Add backend directory to path so we can import app modules
BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BACKEND_DIR)

from app.utils.video_processor import extract_audio_from_videos
from app.core import vad
from app.core import speaker_manager

def cleanup_directory(directory):
    if os.path.exists(directory):
        shutil.rmtree(directory)
        
def cleanup_file(filepath):
    if os.path.exists(filepath):
        os.remove(filepath)

def main():
    SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
    BACKEND_DIR = os.path.dirname(SCRIPT_DIR)
    PROJECT_ROOT = os.path.dirname(BACKEND_DIR)
    
    # Define directories
    video_dir = os.path.join(PROJECT_ROOT, "video")
    temp_dir = os.path.join(PROJECT_ROOT, "temp")
    audio_test_dir = os.path.join(temp_dir, "audios", "test")
    vad_out_dir = os.path.join(temp_dir, "vad")
    exp_dir = os.path.join(PROJECT_ROOT, "exp")
    
    os.makedirs(audio_test_dir, exist_ok=True)
    os.makedirs(vad_out_dir, exist_ok=True)
    enroll_dir = os.path.join(PROJECT_ROOT, "enroll")
    output_dir = os.path.join(PROJECT_ROOT, 'output') # needed?
    
    try:
        # 1. Video to Audio Conversion
        extract_audio_from_videos(video_dir, audio_test_dir)
        
        # 2. VAD - Energy Based
        # Prepare list for VAD (in memory)
        vad_file_list = []
        for file in os.listdir(audio_test_dir):
            if file.endswith('.wav'):
                filename = os.path.splitext(file)[0]
                vad_file_list.append(filename)
        
        vad_file_list = list(set(vad_file_list)) # Unique
        
        # Run VAD
        vad.process_vad(audio_test_dir, vad_out_dir, vad_file_list, threshold=0.5)
        
        # 3. Speaker Diarization / Verification (VBx)
        print("Step 3: Running VBx Prediction...")
        os.makedirs(exp_dir, exist_ok=True)
        
        # Initialize Models
        model_file = os.path.join(BACKEND_DIR, "app", "models", "vbx_resnet", "ResNet101_16kHz", "nnet", "final.onnx")
        plda_file = os.path.join(BACKEND_DIR, "app", "models", "vbx_resnet", "ResNet101_16kHz", "plda")
        xvec_transform = os.path.join(BACKEND_DIR, "app", "models", "vbx_resnet", "ResNet101_16kHz", "transform.h5")
        
        if os.path.exists(model_file):
             from app.core.xvector_extractor import XVectorExtractor
             from app.core.vbhmm_diarization import VBxDiarizer
             
             extractor = XVectorExtractor(weights=model_file, backend="onnx")
             diarizer = VBxDiarizer(plda_file=plda_file, xvec_transform=xvec_transform, init_method="AHC+VB")
             
             for filename in vad_file_list:
                print(f"Processing VBx for {filename}")
                wav_path = os.path.join(audio_test_dir, filename + ".wav")
                lab_path = os.path.join(vad_out_dir, filename + ".lab")
                ark_path = os.path.join(exp_dir, filename + ".ark")
                seg_path = os.path.join(exp_dir, filename + ".seg")
                
                with open(seg_path, 'w') as seg_f, open(ark_path, 'wb') as ark_f:
                    extractor.process_file(wav_path, lab_path, ark_f, seg_f)
                diarizer.run_diarization(filename, ark_path, seg_path, exp_dir)
        else:
             print("VBx models not found, skipping diarization step.")

        # 4. Prepare data for Speaker Filtering (In Memory)
        print("Step 4: Preparing Data for Filtering...")
        
        # Origin Data: [[id, path], ...]
        origin_data = []
        file_list = [f for f in os.listdir(audio_test_dir) if f.endswith('.wav')]
        for index, file_name in enumerate(file_list):
            full_path = os.path.join(audio_test_dir, file_name).replace('\\', '/')
            origin_data.append([index, full_path])
            
        # Enroll Data
        enroll_data = []
        if os.path.exists(enroll_dir):
            file_list = [f for f in os.listdir(enroll_dir) if os.path.isfile(os.path.join(enroll_dir, f))]
            for index, file_name in enumerate(file_list):
                full_path = os.path.join('enroll', file_name).replace('\\', '/')
                enroll_data.append([index, full_path])


        print("Pipeline Finished.")
        print("Step 5: Filtering Speakers...")
        delete_ids = speaker_manager.delete_speaker_in_enroll(
            threshold=0.6, 
            data_path=PROJECT_ROOT + "/",
            origin_data=origin_data,
            enroll_data=enroll_data
        )
        
        modified_speaker_ids = [speaker_id.split('_')[0] for speaker_id in delete_ids]
        unique_ids = list(set(modified_speaker_ids))
        print(f"Detected Speakers to Delete: {unique_ids}")
        
    finally:
        # Cleanup
        cleanup_directory(audio_test_dir)
        cleanup_directory(vad_out_dir)
        cleanup_directory(exp_dir)
        # cleanup_directory(output_dir) 
        
        # Root Files that might be created by other tools or legacy?
        cleanup_file(os.path.join(PROJECT_ROOT, "list.txt"))
        
        if os.path.exists(temp_dir):
            shutil.rmtree(temp_dir)
            
        # Clean up any root .npy files
        for f in os.listdir(PROJECT_ROOT):
            if f.endswith(".npy"):
                cleanup_file(os.path.join(PROJECT_ROOT, f))

if __name__ == "__main__":
    main()
