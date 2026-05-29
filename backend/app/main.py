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

# TODO: Add more specific routes for video upload, processing, etc.
# e.g., @app.post("/api/upload")
# e.g., @app.post("/api/process")

if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
