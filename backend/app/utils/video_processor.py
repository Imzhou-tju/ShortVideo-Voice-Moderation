import os
from moviepy.editor import VideoFileClip

def extract_audio_from_videos(video_folder, audio_folder, output_sample_rate=16000):
    """
    Extract audio from videos in the specified folder and save them as WAV files.
    """
    os.makedirs(audio_folder, exist_ok=True)
    
    extracted_files = []

    for file in os.listdir(video_folder):
        if any(file.endswith(ext) for ext in [".mp4", ".avi", ".mov", ".mkv"]):
            video_path = os.path.join(video_folder, file)
            audio_output_path = os.path.join(audio_folder, os.path.splitext(file)[0] + ".wav")
            
            print(f"Extracting audio from: {file}")

            try:
                extract_audio_from_video(video_path, audio_output_path, output_sample_rate)
                extracted_files.append(audio_output_path)
            except Exception as e:
                print(f"Error processing {file}: {e}")

    return extracted_files

def extract_audio_from_video(video_path, audio_output_path, output_sample_rate=16000):
    video_clip = VideoFileClip(video_path)
    audio_clip = video_clip.audio
    
    # Check if audio_clip exists (some videos might be silent)
    if audio_clip:
        # Save as .wav file
        # Check if directory exists
        os.makedirs(os.path.dirname(audio_output_path), exist_ok=True)
        
        audio_clip.write_audiofile(
            audio_output_path, 
            codec='pcm_s16le', 
            bitrate='16k', 
            ffmpeg_params=["-ar", str(output_sample_rate), "-ac", "1"],
            verbose=False,
            logger=None
        )
        audio_clip.close()
    video_clip.close()
    return audio_output_path
