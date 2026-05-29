import os
import sys
import zipfile
import shutil
import matplotlib
matplotlib.use('Qt5Agg')
import matplotlib.pyplot as plt
from pathlib import Path

from PyQt5.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, 
                             QPushButton, QLabel, QListWidget, QStackedWidget, QFileDialog, 
                             QSlider, QFrame, QSplitter, QMessageBox, QGraphicsDropShadowEffect, QSizePolicy)
from PyQt5.QtCore import Qt, QTimer, QSize, QUrl, QThread, pyqtSignal
from PyQt5.QtGui import QIcon, QFont, QColor, QImage, QPixmap
from PyQt5.QtMultimedia import QMediaPlayer, QMediaContent
# QVideoWidget removed
from moviepy.editor import VideoFileClip
import time
import numpy as np
import librosa
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure

# Import Refactored Backend Modules
from src.core import speaker_manager
from src.core import vad
from src.utils import video_processor
from src.core.xvector_extractor import XVectorExtractor
from src.core.vbhmm_diarization import VBxDiarizer

# --- Stylesheet ---
STYLESHEET = """
QMainWindow {
    background-color: #f0f2f5;
}

QWidget#Sidebar {
    background-color: #2c3e50;
    color: white;
    border-right: 1px solid #dcdcdc;
}

QPushButton.SidebarBtn {
    text-align: left;
    padding: 15px 20px;
    border: none;
    color: #ecf0f1;
    font-size: 14px;
    background-color: transparent;
}
QPushButton.SidebarBtn:hover {
    background-color: #34495e;
    border-left: 4px solid #3498db;
}
QPushButton.SidebarBtn:checked {
    background-color: #34495e;
    border-left: 4px solid #3498db;
    font-weight: bold;
}

QWidget#ContentArea {
    background-color: #ffffff;
    border-radius: 8px;
    margin: 10px;
}

QListWidget {
    border: 1px solid #e0e0e0;
    border-radius: 4px;
    padding: 5px;
    background-color: #fafafa;
    font-size: 13px;
}
QListWidget::item {
    padding: 8px;
    margin-bottom: 2px;
}
QListWidget::item:selected {
    background-color: #e8f0fe;
    color: #1a73e8;
    border-radius: 4px;
}

QPushButton.ActionBtn {
    background-color: #3498db;
    color: white;
    border: none;
    padding: 8px 16px;
    border-radius: 4px;
    font-weight: bold;
}
QPushButton.ActionBtn:hover {
    background-color: #2980b9;
}
QPushButton.DangerBtn {
    background-color: #e74c3c;
    color: white;
    border: none;
    padding: 8px 16px;
    border-radius: 4px;
    font-weight: bold;
}
QPushButton.DangerBtn:hover {
    background-color: #c0392b;
}

QLabel#Header {
    font-size: 18px;
    font-weight: bold;
    color: #2c3e50;
    margin-bottom: 10px;
}
"""

class VideoReaderThread(QThread):
    sig_frame = pyqtSignal(QImage)
    sig_finished = pyqtSignal()

    def __init__(self, path):
        super().__init__()
        self.path = path
        self.running = True
        self.clip = None
        self.seek_request = None # Timestamp in seconds
        self.start_time = 0

    def seek(self, timestamp):
        self.seek_request = timestamp

    def run(self):
        try:
            self.clip = VideoFileClip(self.path)
            self.start_time = time.time()
            duration = self.clip.duration
            
            while self.running:
                # Handle Seek
                if self.seek_request is not None:
                     self.start_time = time.time() - self.seek_request
                     self.seek_request = None

                elapsed = time.time() - self.start_time
                
                # Loop video if needed or just stop? 
                # Don't break, so we can seek back
                if elapsed > duration:
                    time.sleep(0.1)
                    continue
                    
                # Get frame
                # clamp elapsed to be safe
                t = max(0, min(elapsed, duration))
                if t < duration:
                    frame = self.clip.get_frame(t)
                    
                    # Convert to QImage
                    h, w, ch = frame.shape
                    bytes_per_line = ch * w
                    qt_img = QImage(frame.tobytes(), w, h, bytes_per_line, QImage.Format_RGB888)
                    self.sig_frame.emit(qt_img)
                
                # Sleep to match FPS roughly (simple sync)
                time.sleep(1/self.clip.fps) 
                
        except Exception as e:
            print(f"Video thread error: {e}")
                
        except Exception as e:
            print(f"Video thread error: {e}")
        finally:
            if self.clip:
                self.clip.close()
            self.sig_finished.emit()

    def stop(self):
        self.running = False
        self.wait()

class SpectrogramWorker(QThread):
    sig_done = pyqtSignal(object) # Returns figure or data

    def __init__(self, path):
        super().__init__()
        self.path = path

    def run(self):
        try:
            y, sr = librosa.load(self.path)
            spectrogram = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128)
            spectrogram_db = librosa.power_to_db(spectrogram, ref=np.max)
            self.sig_done.emit(spectrogram_db)
        except Exception as e:
            print(f"Spectrogram error: {e}")
            self.sig_done.emit(None)

class SpectrogramWidget(QWidget):
    def __init__(self):
        super().__init__()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        
        self.figure = Figure(figsize=(5, 1.5), dpi=100)
        self.canvas = FigureCanvas(self.figure)
        self.canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.canvas.setMaximumHeight(200) # Restrict height
        
        self.ax = self.figure.add_subplot(111)
        self.ax.axis('off') # Hide axes for cleaner look
        self.figure.patch.set_facecolor('#f0f2f5') # Match background
        
        layout.addWidget(self.canvas)
        
        self.worker = None

    def show_spectrogram(self, path):
         if self.worker and self.worker.isRunning():
             self.worker.wait() # Or cancel
         
         self.ax.clear()
         self.ax.text(0.5, 0.5, "Loading...", ha='center', va='center')
         self.canvas.draw()
         
         self.worker = SpectrogramWorker(path)
         self.worker.sig_done.connect(self.update_plot)
         self.worker.start()

    def update_plot(self, data):
        self.ax.clear()
        self.ax.axis('off')
        if data is not None:
             self.ax.imshow(data, aspect='auto', origin='lower', cmap='magma')
             self.figure.tight_layout()
        else:
             self.ax.text(0.5, 0.5, "Error", ha='center', va='center')
        self.canvas.draw()

class ModernWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("声纹识别短视频审核系统")
        self.resize(1200, 800)
        self.setStyleSheet(STYLESHEET)
        
        # State
        self.unique_modified_speaker_ids = []
        self.video_thread = None
        self.current_media_path = None
        self.is_current_media_video = False
        
        # Media Player (Initialize before UI)
        self.player = QMediaPlayer(self)
        
        self.init_ui()
        
        # Connect Player to Video Widget (Video Widget created in init_ui)
        # self.player.setVideoOutput(self.video_widget) # Removed for software rendering
        self.player.positionChanged.connect(self.update_position)
        self.player.durationChanged.connect(self.update_duration)
        
        # Timer
        self.timer = QTimer()
        self.timer.setInterval(2000) # Refresh every 2s
        self.timer.timeout.connect(self.refresh_lists)
        self.timer.start()

    def init_ui(self):
        main_widget = QWidget()
        self.setCentralWidget(main_widget)
        main_layout = QHBoxLayout(main_widget)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)

        # --- Sidebar ---
        sidebar = QWidget()
        sidebar.setObjectName("Sidebar")
        sidebar.setFixedWidth(250)
        sidebar_layout = QVBoxLayout(sidebar)
        sidebar_layout.setContentsMargins(0, 20, 0, 20)
        sidebar_layout.setSpacing(5)

        title_label = QLabel("  Audit System")
        title_label.setStyleSheet("font-size: 20px; font-weight: bold; color: white; margin-bottom: 20px;")
        sidebar_layout.addWidget(title_label)
        
        self.btn_dashboard = self.create_sidebar_btn("  仪表盘 (Dashboard)")
        self.btn_data = self.create_sidebar_btn("  数据管理 (Data)")
        self.btn_audit = self.create_sidebar_btn("  审核执行 (Audit)")
        
        self.btn_dashboard.setChecked(True)
        self.btn_dashboard.clicked.connect(lambda: self.switch_page(0))
        self.btn_data.clicked.connect(lambda: self.switch_page(1))
        self.btn_audit.clicked.connect(lambda: self.switch_page(2))
        
        sidebar_layout.addWidget(self.btn_dashboard)
        sidebar_layout.addWidget(self.btn_data)
        sidebar_layout.addWidget(self.btn_audit)
        sidebar_layout.addStretch()
        
        main_layout.addWidget(sidebar)

        # --- Content Area ---
        content_area = QWidget()
        content_layout = QVBoxLayout(content_area)
        content_layout.setContentsMargins(20, 20, 20, 20)
        
        self.stack = QStackedWidget()
        self.stack.addWidget(self.create_dashboard_page())
        self.stack.addWidget(self.create_data_page())
        self.stack.addWidget(self.create_audit_page())
        
        content_layout.addWidget(self.stack)
        main_layout.addWidget(content_area)

    def create_sidebar_btn(self, text):
        btn = QPushButton(text)
        btn.setObjectName("SidebarBtn")
        btn.setCheckable(True)
        btn.setAutoExclusive(True)
        btn.setCursor(Qt.PointingHandCursor)
        btn.addClassName = "SidebarBtn" # Helper
        return btn

    def switch_page(self, index):
        self.stack.setCurrentIndex(index)

    # --- Pages ---
    
    def create_dashboard_page(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        
        # Splitter for Video and Info/Spectrogram
        splitter = QSplitter(Qt.Vertical)
        
        # Top: Video Player
        video_container = QWidget()
        video_layout = QVBoxLayout(video_container)
        video_layout.setContentsMargins(0, 0, 0, 0)
        
        header = QLabel("视频预览 & 操作 (Preview)")
        header.setObjectName("Header")
        video_layout.addWidget(header)
        
        video_frame = QFrame()
        video_frame.setStyleSheet("background-color: black; border-radius: 8px;")
        vf_layout = QVBoxLayout(video_frame)
        vf_layout.setContentsMargins(0,0,0,0)
        
        self.video_label = QLabel()
        self.video_label.setAlignment(Qt.AlignCenter)
        self.video_label.setStyleSheet("background-color: black;")
        vf_layout.addWidget(self.video_label)
        
        video_layout.addWidget(video_frame)
        
        # Controls
        controls_layout = QHBoxLayout()
        self.play_btn = QPushButton("Play")
        self.stop_btn = QPushButton("Stop")
        self.slider = QSlider(Qt.Horizontal)
        self.time_label = QLabel("00:00 / 00:00")
        
        controls_layout.addWidget(self.play_btn)
        controls_layout.addWidget(self.stop_btn)
        controls_layout.addWidget(self.slider)
        controls_layout.addWidget(self.time_label)
        
        self.play_btn.clicked.connect(self.resume_play)
        self.stop_btn.clicked.connect(self.stop_play)
        self.slider.sliderMoved.connect(self.set_position)
        
        video_layout.addLayout(controls_layout)
        
        video_container.setLayout(video_layout)
        splitter.addWidget(video_container)
        
        # Bottom: Spectrogram
        self.spectrogram_widget = SpectrogramWidget()
        
        # Wrap in a group box or colored widget
        spec_container = QWidget()
        spec_layout = QVBoxLayout(spec_container)
        spec_layout.addWidget(QLabel("音频可视化 (Audio Visualization)", objectName="Header"))
        spec_layout.addWidget(self.spectrogram_widget)
        
        splitter.addWidget(spec_container)
        
        # Set initial sizes/ratios (Video : Spectrogram)
        # Since Spectrogram has Fixed height policy, we can just give Video all stretch
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 0)
        
        # Collapsible behavior: ensure spectrogram doesn't explode
        splitter.setCollapsible(0, False) # Video not collapsible
        
        layout.addWidget(splitter)
        
        return page

    def create_data_page(self):
        page = QWidget()
        layout = QHBoxLayout(page)
        
        # Left: Enroll
        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)
        left_layout.addWidget(QLabel("注册音频库 (Enrollment)", objectName="Header"))
        
        self.enroll_list = QListWidget()
        self.enroll_list.itemClicked.connect(self.play_enroll_audio)
        left_layout.addWidget(self.enroll_list)
        
        btn_upload_enroll = QPushButton("上传音频")
        btn_upload_enroll.addClassName = "ActionBtn"
        btn_upload_enroll.setStyleSheet("background-color: #3498db; color: white; padding: 8px; border-radius: 4px;")
        btn_upload_enroll.clicked.connect(self.upload_enroll)
        left_layout.addWidget(btn_upload_enroll)
        
        # Right: Audit Video
        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        right_layout.addWidget(QLabel("待审核视频 (Audit Videos)", objectName="Header"))
        
        self.video_list = QListWidget()
        self.video_list.itemClicked.connect(self.play_audit_video)
        right_layout.addWidget(self.video_list)
        
        btn_upload_video = QPushButton("上传视频")
        btn_upload_video.setStyleSheet("background-color: #3498db; color: white; padding: 8px; border-radius: 4px;")
        btn_upload_video.clicked.connect(self.upload_video)
        right_layout.addWidget(btn_upload_video)
        
        layout.addWidget(left_panel)
        layout.addWidget(right_panel)
        
        return page

    def create_audit_page(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        
        layout.addWidget(QLabel("系统控制 (System Control)", objectName="Header"))
        
        actions_layout = QHBoxLayout()
        
        btn_process_audio = QPushButton("1. 视频转音频")
        btn_process_va = QPushButton("2. 说话人分割 (VAD)")
        btn_audit = QPushButton("3. 开始审核")
        
        for btn in [btn_process_audio, btn_process_va, btn_audit]:
            btn.setMinimumHeight(40)
            btn.setStyleSheet("background-color: #2ecc71; color: white; border-radius: 4px; font-weight: bold;")
            actions_layout.addWidget(btn)
            
        layout.addLayout(actions_layout)
        
        btn_process_audio.clicked.connect(self.run_video_to_audio)
        btn_process_va.clicked.connect(self.run_vad)
        btn_audit.clicked.connect(self.run_audit)
        
        layout.addSpacing(20)
        layout.addWidget(QLabel("违规视频列表 (Flagged Videos)", objectName="Header"))
        
        self.flagged_list = QListWidget()
        self.flagged_list.setStyleSheet("border: 1px solid #e74c3c;")
        layout.addWidget(self.flagged_list)
        
        bottom_actions = QHBoxLayout()
        btn_delete = QPushButton("下架选中/所有违规视频")
        btn_delete.setObjectName("DangerBtn")
        btn_delete.setStyleSheet("background-color: #e74c3c; color: white; padding: 10px; border-radius: 4px; font-weight: bold;")
        btn_delete.clicked.connect(self.offline_video)
        
        btn_download = QPushButton("打包下载视频")
        btn_download.setStyleSheet("background-color: #9b59b6; color: white; padding: 10px; border-radius: 4px;")
        btn_download.clicked.connect(self.download_video)
        
        bottom_actions.addWidget(btn_delete)
        bottom_actions.addWidget(btn_download)
        layout.addLayout(bottom_actions)
        
        return page

    # --- Logic ---
    
    def refresh_lists(self):
        CDIR = self.get_project_root()
        enroll_dir = os.path.join(CDIR, "enroll")
        video_dir = os.path.join(CDIR, "video")
        
        # Refresh Enroll
        current_enrolls = set([self.enroll_list.item(i).text() for i in range(self.enroll_list.count())])
        if os.path.exists(enroll_dir):
            files = [f for f in os.listdir(enroll_dir) if f.endswith(".wav")]
            for f in files:
                if f not in current_enrolls:
                    self.enroll_list.addItem(f)
                    
        # Refresh Videos
        current_videos = set([self.video_list.item(i).text() for i in range(self.video_list.count())])
        if os.path.exists(video_dir):
            files = [f for f in os.listdir(video_dir) if f.endswith(".mp4")]
            for f in files:
                if f not in current_videos:
                    self.video_list.addItem(f)

    def upload_enroll(self):
        file, _ = QFileDialog.getOpenFileName(self, "选择注册音频文件", os.getcwd(), "音频文件 (*.wav)")
        if file:
            CDIR = self.get_project_root()
            enroll_dir = os.path.join(CDIR, "enroll")
            os.makedirs(enroll_dir, exist_ok=True)
            shutil.copy(file, os.path.join(enroll_dir, os.path.basename(file)))
            QMessageBox.information(self, "Success", "Uploaded successfully!")

    def upload_video(self):
        file, _ = QFileDialog.getOpenFileName(self, "选择审核视频文件", os.getcwd(), "视频文件 (*.mp4)")
        if file:
            CDIR = self.get_project_root()
            video_dir = os.path.join(CDIR, "video")
            os.makedirs(video_dir, exist_ok=True)
            shutil.copy(file, os.path.join(video_dir, os.path.basename(file)))
            QMessageBox.information(self, "Success", "Uploaded successfully!")

    def get_project_root(self):
        return os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

    def play_enroll_audio(self, item):
        CDIR = self.get_project_root()
        path = os.path.join(CDIR, "enroll", item.text())
        print(f"Playing Audio: {path}") # Debug path
        self.play_media(path, is_video=False)

    def play_audit_video(self, item):
        CDIR = self.get_project_root()
        path = os.path.join(CDIR, "video", item.text())
        print(f"Playing Video: {path}") # Debug path
        self.play_media(path, is_video=True)
        self.switch_page(0) # Go to dashboard to watch

    def play_media(self, path, is_video):
        self.stop_play()
        
        if not os.path.exists(path):
             QMessageBox.critical(self, "Error", f"File not found: {path}")
             return

        self.current_media_path = path
        self.is_current_media_video = is_video

        if is_video:
            self.video_label.show()
            # 1. Start Audio (Extract if needed)
            # Try to find existing audio in example/audios/test
            base_name = os.path.splitext(os.path.basename(path))[0]
            CDIR = self.get_project_root()
            audio_path = os.path.join(CDIR, "example", "audios", "test", base_name + ".wav")
            
            # If not found, extract to temp
            if not os.path.exists(audio_path):
                temp_dir = os.path.join(CDIR, "temp")
                os.makedirs(temp_dir, exist_ok=True)
                audio_path = os.path.join(temp_dir, "temp_playback.wav")
                try:
                    clip = VideoFileClip(path)
                    if clip.audio:
                        clip.audio.write_audiofile(audio_path, logger=None)
                        clip.close()
                    else:
                        audio_path = None
                        clip.close()
                except Exception as e:
                    print(f"Audio msg extraction failed: {e}")
                    audio_path = None

            if audio_path and os.path.exists(audio_path):
                self.player.setMedia(QMediaContent(QUrl.fromLocalFile(audio_path)))
                self.player.play()
                # Show Spectrogram
                self.spectrogram_widget.show_spectrogram(audio_path)

            # 2. Start Video Thread
            self.video_thread = VideoReaderThread(path)
            self.video_thread.sig_frame.connect(self.update_frame)
            self.video_thread.start()

        else:
            self.video_label.hide() 
            self.player.setMedia(QMediaContent(QUrl.fromLocalFile(path)))
            self.player.play()
            self.spectrogram_widget.show_spectrogram(path)

    def update_frame(self, image):
        # Scale image to label size
        pixmap = QPixmap.fromImage(image)
        # Keep aspect ratio
        scaled_pixmap = pixmap.scaled(self.video_label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self.video_label.setPixmap(scaled_pixmap)

    def stop_play(self):
        self.player.stop()
        if self.video_thread:
            self.video_thread.stop()
            self.video_thread = None

    def resume_play(self):
        self.player.play()
        # If video was playing and thread is gone (Stop was clicked), recreate it
        if self.is_current_media_video and self.video_thread is None and self.current_media_path:
             self.video_thread = VideoReaderThread(self.current_media_path)
             self.video_thread.sig_frame.connect(self.update_frame)
             self.video_thread.start()
             # Sync with player (handles both Stop->Play from 0 and potentially Pause->Play)
             self.video_thread.seek(self.player.position() / 1000.0)

    def set_position(self, position):
        self.player.setPosition(position)
        # Sync video thread if playing
        if self.video_thread:
            # position is ms, video_thread needs seconds
            self.video_thread.seek(position / 1000.0)

    def update_position(self, position):
        self.slider.setValue(position)
        self.update_time_label()

    def update_duration(self, duration):
        self.slider.setRange(0, duration)
        self.update_time_label()

    def update_time_label(self):
        pos = self.player.position()
        dur = self.player.duration()
        self.time_label.setText(f"{self.format_time(pos)} / {self.format_time(dur)}")

    def format_time(self, ms):
        seconds = (ms // 1000) % 60
        minutes = (ms // 60000)
        return f"{minutes:02d}:{seconds:02d}"

    # --- Pipeline Logic ---
    
    def run_video_to_audio(self):
        self.stop_play() # Stop before processing
        self.player.setMedia(QMediaContent()) # Clear media

        video_dir = os.path.join(self.get_project_root(), "video")
        temp_dir = os.path.join(self.get_project_root(), "temp")
        audio_test_dir = os.path.join(temp_dir, "audios", "test")
        vad_out_dir = os.path.join(temp_dir, "vad")
        os.makedirs(vad_out_dir, exist_ok=True)
        
        os.makedirs(audio_test_dir, exist_ok=True)
        
        self.log_output.append("Extracting audio from videos...")
        QApplication.processEvents()
        try:
             video_processor.extract_audio_from_videos(video_dir, audio_test_dir)
             self.log_output.append("Audio extraction complete.")
        except Exception as e:
             self.log_output.append(f"Error extracting audio: {e}"))

    def run_vad(self):
         # 1. Release file locks
         self.stop_play()
         self.player.setMedia(QMediaContent())

         # Logic from run_pipeline Step 2
         CDIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
         audio_test_dir = os.path.join(CDIR, 'example', 'audios', 'test')
         vad_out_dir = os.path.join(CDIR, 'example', 'vad')
         
         files = [os.path.splitext(f)[0] for f in os.listdir(audio_test_dir) if f.endswith('.wav')]
         files = list(set(files))
         
         try:
             vad.process_vad(audio_test_dir, vad_out_dir, files)
             QMessageBox.information(self, "Success", "VAD 分割完成!")
         except Exception as e:
             QMessageBox.critical(self, "Error", str(e))

    def run_audit(self):
        # 1. Release file locks
        self.stop_play()
        self.player.setMedia(QMediaContent())

        # Full logic
        # CDIR = os.path.dirname(os.path.abspath(__file__)) -> src/gui
        # We need project root
        CDIR = self.get_project_root()
        temp_dir = os.path.join(CDIR, "temp")
        audio_test_dir = os.path.join(temp_dir, "audios", "test")
        vad_out_dir = os.path.join(temp_dir, "vad")
        exp_dir = os.path.join(CDIR, "exp")
        enroll_dir = os.path.join(CDIR, "enroll")
        
        # 1. Pipeline VBx (simplified call for GUI - ideally run in thread)
        files = [os.path.splitext(f)[0] for f in os.listdir(audio_test_dir) if f.endswith('.wav')]
        files = list(set(files))
        
        QMessageBox.information(self, "Processing", "开始审核... 界面可能会暂时卡顿。")
        QApplication.processEvents()
        
        os.makedirs(exp_dir, exist_ok=True)
        
        # Initialize Models & Extractor
        model_file = os.path.join(CDIR, "src", "models", "vbx_resnet", "ResNet101_16kHz", "nnet", "final.onnx")
        # Check model existence
        if not os.path.exists(model_file):
             QMessageBox.critical(self, "Error", f"Model not found: {model_file}")
             return

        try:
            extractor = XVectorExtractor(weights=model_file, backend="onnx")
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Failed to load model: {e}")
            return
            
        plda_file = os.path.join(CDIR, "src", "models", "vbx_resnet", "ResNet101_16kHz", "plda")
        xvec_transform = os.path.join(CDIR, "src", "models", "vbx_resnet", "ResNet101_16kHz", "transform.h5")
        diarizer = VBxDiarizer(plda_file=plda_file, xvec_transform=xvec_transform, init_method="AHC+VB")

        for filename in files:
            # Paths
            wav_path = os.path.join(audio_test_dir, filename + ".wav")
            lab_path = os.path.join(vad_out_dir, filename + ".lab")
            ark_path = os.path.join(exp_dir, filename + ".ark")
            seg_path = os.path.join(exp_dir, filename + ".seg")
            
            # 1. Extract X-Vectors
            # 1. Extract X-Vectors
            with open(seg_path, 'w') as seg_f, open(ark_path, 'wb') as ark_f:
                extractor.process_file(wav_path, lab_path, ark_f, seg_f)
            
            # 2. Diarization
            diarizer.run_diarization(filename, ark_path, seg_path, exp_dir)
            
        # 2. Speaker Filter
        origin_data = []
        if os.path.exists(audio_test_dir):
            file_list = [f for f in os.listdir(audio_test_dir) if f.endswith('.wav')]
            for index, file_name in enumerate(file_list):
                full_path = os.path.join(audio_test_dir, file_name).replace('\\', '/')
                origin_data.append([index, full_path])
        
        enroll_data = []
        if os.path.exists(enroll_dir):
            file_list = [f for f in os.listdir(enroll_dir) if f.endswith('.wav')]
            for index, file_name in enumerate(file_list):
                full_path = os.path.join('enroll', file_name).replace('\\', '/')
                enroll_data.append([index, full_path])
        
        try:
            delete_ids = speaker_manager.delete_speaker_in_enroll(
                threshold=0.6, 
                data_path=CDIR + "/",
                origin_data=origin_data,
                enroll_data=enroll_data
            )
            
            # delete_ids contains filenames like 'geng1.wav'
            # We need 'geng1' to map to 'geng1.mp4'
            modified_ids = []
            for sid in delete_ids:
                # Remove extension first
                base = os.path.splitext(sid)[0]
                # Apply split('_') if intended for legacy ID format, otherwise keep base
                # modified_ids.append(base.split('_')[0]) 
                modified_ids.append(base)
            
            self.unique_modified_speaker_ids = list(set(modified_ids))
            
            self.flagged_list.clear()
            for uid in self.unique_modified_speaker_ids:
                self.flagged_list.addItem(uid + ".mp4")
                
            QMessageBox.information(self, "Done", f"审核完成! 发现 {len(self.unique_modified_speaker_ids)} 个违规视频。")
            
            # Cleanup Intermediate files
            self.cleanup_directory(exp_dir)
            self.cleanup_directory(vad_out_dir)
            
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Audit failed: {e}")

    def offline_video(self):
        CDIR = self.get_project_root()
        video_dir = os.path.join(CDIR, 'video')
        deleted_count = 0
        for uid in self.unique_modified_speaker_ids:
            fname = uid + ".mp4"
            path = os.path.join(video_dir, fname)
            if os.path.exists(path):
                os.remove(path)
                deleted_count += 1
        
        QMessageBox.information(self, "Result", f"已下架 {deleted_count} 个视频。")
        self.flagged_list.clear()
        self.unique_modified_speaker_ids = []
        self.refresh_lists()

    def download_video(self):
        name, _ = QFileDialog.getSaveFileName(self, "保存视频文件", "dataset.zip", "Zip Files (*.zip)")
        if name:
            CDIR = self.get_project_root()
            video_dir = os.path.join(CDIR, "video")
            with zipfile.ZipFile(name, 'w') as zip_file:
                for f in os.listdir(video_dir):
                    if f.endswith(".mp4"):
                        zip_file.write(os.path.join(video_dir, f), f)
            QMessageBox.information(self, "Success", "打包下载完成。")

    def cleanup_directory(self, dir_path):
        if os.path.exists(dir_path):
            try:
                shutil.rmtree(dir_path)
            except Exception as e:
                print(f"Error cleaning up {dir_path}: {e}")

    def closeEvent(self, event):
        self.stop_play()
        # Clean temp directory used for playback
        CDIR = self.get_project_root()
        temp_dir = os.path.join(CDIR, "temp")
        self.cleanup_directory(temp_dir)
        super().closeEvent(event)

if __name__ == "__main__":
    app = QApplication(sys.argv)
    
    # Font Setup
    font = QFont("Segoe UI", 10)
    app.setFont(font)
    
    window = ModernWindow()
    window.show()
    sys.exit(app.exec_())
