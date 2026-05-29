from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
import os

app = FastAPI(
    title="ShortVideo Voice Moderation API",
    description="API for Audio Deepfake Detection and Speaker Diarization",
    version="1.0.0"
)

# Enable CORS for frontend integration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
def read_root():
    return {"message": "Welcome to ShortVideo Voice Moderation API"}

@app.get("/health")
def health_check():
    return {"status": "healthy"}

import shutil
from typing import List

# Determine paths relative to the project root
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
VIDEO_DIR = os.path.join(BASE_DIR, "video")
ENROLL_DIR = os.path.join(BASE_DIR, "enroll")

os.makedirs(VIDEO_DIR, exist_ok=True)
os.makedirs(ENROLL_DIR, exist_ok=True)

@app.post("/api/upload/video")
async def upload_video(file: UploadFile = File(...)):
    file_path = os.path.join(VIDEO_DIR, file.filename)
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
    return {"message": "Video uploaded successfully", "filename": file.filename}

@app.post("/api/upload/enroll")
async def upload_enroll(file: UploadFile = File(...)):
    file_path = os.path.join(ENROLL_DIR, file.filename)
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
    return {"message": "Enroll audio uploaded successfully", "filename": file.filename}

@app.get("/api/videos")
def list_videos():
    files = os.listdir(VIDEO_DIR)
    return {"files": [f for f in files if os.path.isfile(os.path.join(VIDEO_DIR, f))]}

@app.get("/api/enrolls")
def list_enrolls():
    files = os.listdir(ENROLL_DIR)
    return {"files": [f for f in files if os.path.isfile(os.path.join(ENROLL_DIR, f))]}

if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
