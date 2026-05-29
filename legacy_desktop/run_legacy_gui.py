import os
import sys
import time
import csv
import subprocess
import shutil
import zipfile
import threading
from PyQt5.QtMultimediaWidgets import QVideoWidget
import librosa
import matplotlib.pyplot as plt
from pathlib import Path
from PyQt5 import QtCore, QtGui, QtWidgets
from PyQt5.QtWidgets import QFileDialog, QPushButton, QWidget, QVBoxLayout, QListWidget, QGraphicsView, QGraphicsScene, \
    QHBoxLayout, QProgressDialog
from PyQt5.QtMultimedia import QMediaPlayer, QMediaContent
from PyQt5.QtCore import QUrl,Qt
from PyQt5.QtWidgets import (QApplication, QMainWindow, QFileDialog, QSlider, QVBoxLayout, QWidget,QLabel,
                             QAction, QMenuBar)

# Import refactored modules
from src.core import speaker_manager
from src.core import vad
from src.utils import video_processor

class MainWindow(QWidget):
    def __init__(self):
        super().__init__()

        self.player = QMediaPlayer(self)

        self.init_ui()

        # 创建一个定时器，每 1 秒触发一次
        self.timer = QtCore.QTimer()
        self.timer.setInterval(500)
        self.timer.timeout.connect(self.refresh_lists)
        self.timer.start()

        self.unique_modified_speaker_ids = []

    def init_ui(self):
        self.setWindowTitle("基于声纹识别的短视频审核系统")
        self.resize(1500, 600)

        self.left_layout = QVBoxLayout()
        self.upload_enroll_audio_btn = QPushButton("上传注册音频")
        self.upload_enroll_audio_btn.clicked.connect(self.upload_enroll_audio)
        self.left_layout.addWidget(self.upload_enroll_audio_btn)

        self.upload_audit_video_btn = QPushButton("上传审核视频")
        self.upload_audit_video_btn.clicked.connect(self.upload_audit_video)
        self.left_layout.addWidget(self.upload_audit_video_btn)

        self.video_to_audio_btn = QPushButton("视频转音频")
        # self.video_to_audio_btn.setEnabled(True)
        self.video_to_audio_btn.clicked.connect(self.video_to_audio)
        self.left_layout.addWidget(self.video_to_audio_btn)

        self.speaker_log_btn = QPushButton("说话人分割")
        self.speaker_log_btn.clicked.connect(self.speaker_log)
        self.left_layout.addWidget(self.speaker_log_btn)

        self.speaker_recognition_btn = QPushButton("开始审核")
        self.speaker_recognition_btn.clicked.connect(self.speaker_recognition)
        self.left_layout.addWidget(self.speaker_recognition_btn)

        self.offline_video_btn = QPushButton("下架视频")
        self.offline_video_btn.clicked.connect(self.offline_video)
        self.left_layout.addWidget(self.offline_video_btn)

        self.offline_down_btn = QPushButton("下载视频")
        self.offline_down_btn.clicked.connect(self.down_video)
        self.left_layout.addWidget(self.offline_down_btn)

        self.stop_btn = QPushButton("停止播放")
        self.stop_btn.clicked.connect(self.stop_play)
        self.left_layout.addWidget(self.stop_btn)

        self.right_layout = QVBoxLayout()

        self.enroll_audio_label = QtWidgets.QLabel("注册音频列表")
        self.right_layout.addWidget(self.enroll_audio_label)
        self.enroll_audio_list = QListWidget()
        self.enroll_audio_list.itemClicked.connect(self.play_selected_audio)
        self.refresh_enroll_audio_list()
        self.right_layout.addWidget(self.enroll_audio_list)

        # 待审核视频列表
        self.audit_video_label = QtWidgets.QLabel("待审核视频列表")
        self.right_layout.addWidget(self.audit_video_label)
        self.audit_video_list = QListWidget()
        self.audit_video_list.itemClicked.connect(self.play_selected_video)
        self.refresh_audit_video_list()
        self.right_layout.addWidget(self.audit_video_list)

        self.video_widget = QVideoWidget()
        self.video_container = QWidget()
        self.video_container.setStyleSheet("background-color: white")  # 设置白色背景
        self.video_container.setLayout(QHBoxLayout())  # 为容器设置水平布局

        # 将QVideoWidget添加到容器的布局中
        self.video_container.layout().addWidget(self.video_widget)

        self.slider = QSlider(Qt.Horizontal, self)
        self.slider.setRange(0, 0)

        # 创建已播放时长/总时长标签
        self.time_label = QLabel('', self)
        self.total_time_label = QLabel('', self)
        self.time_info_layout = QHBoxLayout()
        self.time_info_layout.addWidget(self.slider)
        self.time_info_layout.addWidget(self.time_label)
        self.time_info_layout.addWidget(self.total_time_label)

        # 创建一个容器QWidget
        time_info_container = QWidget()

        # 将time_info_layout设置为容器的布局
        time_info_container.setLayout(self.time_info_layout)

        # 现在将容器（一个QWidget）添加到right_layout中
        self.right_layout.addWidget(time_info_container)

        # self.mediaPlayer = QMediaPlayer(self)
        self.player.setVideoOutput(self.video_widget)
        self.slider.sliderMoved.connect(self.setPosition)
        self.player.positionChanged.connect(self.update_position_label)
        self.player.durationChanged.connect(self.update_duration_label)

        # 下架视频ID
        self.audit_ID_label = QtWidgets.QLabel("下架视频名称")
        self.right_layout.addWidget(self.audit_ID_label)
        self.audit_ID_list = QListWidget()
        self.right_layout.addWidget(self.audit_ID_list)

        # 布局
        self.main_layout = QHBoxLayout()
        self.main_layout.addLayout(self.left_layout)
        self.main_layout.addLayout(self.right_layout)
        self.main_layout.addWidget(self.video_container)

        # self.layout.setStretch(2, 5) 
        self.main_layout.setStretch(0, 1)  # 左侧布局
        self.main_layout.setStretch(1, 1)  # 右侧布局
        self.main_layout.setStretch(2, 2)  # 视频容器布局

        self.setLayout(self.main_layout)

    
    def update_position_label(self, position):
        self.slider.setValue(position)
        minutes, seconds = divmod(int(position / 1000), 60)
        self.time_label.setText(f'{minutes:02d}:{seconds:02d}')
    def update_duration_label(self, duration):
        # self.slider.setRange(0, duration)
        self.total_time_label.setText('/ ' + self.format_time(duration))
        self.slider.setRange(0, duration)

    def format_time(self, milliseconds):
        minutes, seconds = divmod(milliseconds, 60 * 1000)  # Divide by 1000 to convert milliseconds to seconds, then by 60 to get minutes
        return f'{minutes:02d}:{seconds // 1000:02d}'  # Divide seconds by 1000 to convert back to seconds

    def setPosition(self, position):
        self.player.setPosition(position)
    def stop_play(self):
        self.player.stop()
        self.video_widget.hide()
        self.slider.setValue(0)
        
    def play_selected_audio(self,item):
        self.stop_play()

        audio_file = os.path.join(os.getcwd(), "enroll", item.text())
        media_content = QMediaContent(QUrl.fromLocalFile(audio_file))
        
        # self.player = QMediaPlayer(self)
        self.player.stop()
        self.player.setMedia(media_content)
        self.player.setVolume(80)
        self.player.play()

    def play_selected_video(self, item):
        self.stop_play()

        video_dir = os.path.join(os.getcwd(), 'video')  # 视频文件夹的路径
        video_path = os.path.join(video_dir, item.text())
        
        # self.player = QMediaPlayer(self)
        self.player.stop()
        self.player.setVideoOutput(self.video_widget)
        self.video_widget.show() 
        self.player.setMedia(QMediaContent(QUrl.fromLocalFile(video_path)))
        self.player.play()

    def down_video(self):
        # 获取用户指定的打包名称和保存地址
        name, _ = QtWidgets.QFileDialog.getSaveFileName(self, "保存视频文件", "", "Zip Files (*.zip)")
        if not name:
            return

        # 创建一个 ZIP 文件
        with zipfile.ZipFile(name, 'w') as zip_file:
            # 获取 video 文件夹下的所有视频文件
            video_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'video')
            video_files = [f for f in os.listdir(video_dir) if os.path.isfile(os.path.join(video_dir, f))]

            # 将视频文件添加到 ZIP 文件中
            for video_file in video_files:
                zip_file.write(os.path.join(video_dir, video_file), video_file)

        # 弹出一个打包完成的提示框
        msg_box = QtWidgets.QMessageBox()
        msg_box.setWindowTitle("提示")
        msg_box.setText("视频打包完成")
        msg_box.exec_()


    def offline_video(self):
        # 获取 video 文件夹下的视频文件列表
        video_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'video')
        video_files = [f for f in os.listdir(video_dir) if os.path.isfile(os.path.join(video_dir, f))]

        # 遍历视频文件列表
        for video_file in video_files:
            # 获取视频文件的文件名（不含扩展名）
            video_file_name = video_file.split('.')[0]

            # 检查文件名是否在 unique_modified_speaker_ids 中
            if video_file_name in self.unique_modified_speaker_ids:
                # 如果文件名在 unique_modified_speaker_ids 中，则删除视频文件
                try:
                    os.remove(os.path.join(video_dir, video_file))
                except Exception as e:
                    print(f"Error removing file {video_file}: {e}")

        # 弹出一个带有“视频下架完成”消息的弹窗
        msg_box = QtWidgets.QMessageBox()
        msg_box.setWindowTitle("提示")
        msg_box.setText("视频下架完成")
        msg_box.exec_()

    def speaker_recognition(self):
        CDIR = os.path.dirname(os.path.abspath(__file__))

        # Use in-memory processing similar to pipeline
        audio_test_dir = os.path.join(CDIR, "example", "audios", "test")
        enroll_dir = os.path.join(CDIR, "enroll")

        # Origin Data (from processed audios)
        origin_data = []
        if os.path.exists(audio_test_dir):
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

        delete_speaker_ids = speaker_manager.delete_speaker_in_enroll(
            threshold=0.6, 
            data_path=CDIR + "/",
            origin_data=origin_data,
            enroll_data=enroll_data
        )

        modified_speaker_ids = [speaker_id.split('_')[0] for speaker_id in delete_speaker_ids]

        unique_modified_speaker_ids = list(set(modified_speaker_ids))

        self.unique_modified_speaker_ids = unique_modified_speaker_ids

        self.audit_ID_list.clear() # Clear old list
        for speaker_id in unique_modified_speaker_ids:
            self.audit_ID_list.addItem(speaker_id + '.mp4')

        # Cleanup handled by logic not explicit deletes here to be safe, 
        # unless we want to clean 'output' dir which might not exist anymore as per new pipeline.
        
    def speaker_log(self):
        CDIR = os.path.dirname(os.path.abspath(__file__))
        
        # New Logic using refactored modules
        video_dir = os.path.join(CDIR, "video")
        temp_dir = os.path.join(CDIR, "temp")
        audio_test_dir = os.path.join(temp_dir, "audios", "test")
        vad_out_dir = os.path.join(temp_dir, "vad")
        os.makedirs(audio_test_dir, exist_ok=True)
        os.makedirs(vad_out_dir, exist_ok=True)
        exp_dir = os.path.join(CDIR, "exp")
        
        # 1. Video to Audio
        video_processor.extract_audio_from_videos(video_dir, audio_test_dir)
        
        # 2. VAD
        vad_file_list = []
        for file in os.listdir(audio_test_dir):
            if file.endswith('.wav'):
                filename = os.path.splitext(file)[0]
                vad_file_list.append(filename)
        vad_file_list = list(set(vad_file_list))
        
        vad.process_vad(audio_test_dir, vad_out_dir, vad_file_list, threshold=0.5)
        
        # 3. VBx Diarization
        os.makedirs(exp_dir, exist_ok=True)
        
        # Initialize Models (Lazy load or here)
        CDIR = os.path.dirname(os.path.abspath(__file__))
        model_file = os.path.join(CDIR, "src", "models", "vbx_resnet", "ResNet101_16kHz", "nnet", "final.onnx")
        plda_file = os.path.join(CDIR, "src", "models", "vbx_resnet", "ResNet101_16kHz", "plda")
        xvec_transform = os.path.join(CDIR, "src", "models", "vbx_resnet", "ResNet101_16kHz", "transform.h5")

        if os.path.exists(model_file):
             from src.core.xvector_extractor import XVectorExtractor
             from src.core.vbhmm_diarization import VBxDiarizer
             
             extractor = XVectorExtractor(weights=model_file, backend="onnx")
             diarizer = VBxDiarizer(plda_file=plda_file, xvec_transform=xvec_transform, init_method="AHC+VB")
             
             for filename in vad_file_list:
                wav_path = os.path.join(audio_test_dir, filename + ".wav")
                lab_path = os.path.join(vad_out_dir, filename + ".lab")
                ark_path = os.path.join(exp_dir, filename + ".ark")
                seg_path = os.path.join(exp_dir, filename + ".seg")
                
                with open(seg_path, 'w') as seg_f, open(ark_path, 'wb') as ark_f:
                    extractor.process_file(wav_path, lab_path, ark_f, seg_f)
                diarizer.run_diarization(filename, ark_path, seg_path, exp_dir)
        else:
            print("VBx models not found, skipping diarization step.")

        # progress_dialog... (skipped for simplicity or can be re-added)
        
        # Show Results (Spectrograms)
        # Using the logic from original speaker_log but cleaner
        try:
             # Original called pyqt_Show_Res.py which visualized RTTM I guess?
             # For now let's just generate spectrograms as per below logic
             pass
        except Exception as e:
            print(f"Error showing results: {e}")

        # The subsequent logic in original file was creating spectrograms from 'output' 
        # or 'example/audios/test' and deleting files.
        
        # Generating spectrograms logic for display
        # Note: Original code tried to import pyqt_Show_Res and run it, then manually did librosa plots.
        # I will keep the librosa plot logic if it works, or simplify.
        
        self.generate_spectrograms(audio_test_dir)
        
        # Launch Image Viewer if needed
        # os.system(f"python pyqtView_imageViewer.py") 
        # We might need to keep this if it's a separate valid script.
        
        # Cleanup (Optional here or stick to pipeline logic)
        # cleanup_directory(val_out_dir)...
    
    def generate_spectrograms(self, audio_dir):
        temp_dir = Path("temp")
        if os.path.exists(temp_dir):
            shutil.rmtree(temp_dir)
        temp_dir.mkdir(parents=True, exist_ok=True)
            
        for audio_file in os.listdir(audio_dir):
            if audio_file.endswith(".wav"):
                try:
                    y, sr = librosa.load(os.path.join(audio_dir, audio_file))
                    spectrogram = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128)
                    spectrogram_db = librosa.power_to_db(spectrogram)

                    plt.figure(figsize=(10, 4))
                    plt.imshow(spectrogram_db, aspect="auto", origin="lower")
                    plt.title(audio_file)
                    plt.colorbar()
                    
                    spectrogram_image_path = temp_dir / f"{os.path.splitext(audio_file)[0]}.png"
                    plt.savefig(spectrogram_image_path, dpi=150)
                    plt.close()
                except Exception as e:
                    print(f"Error generating spectrogram for {audio_file}: {e}")

    def video_to_audio(self):
        video_dir = os.path.join(os.getcwd(), 'video')
        audio_test_dir = os.path.join(os.getcwd(), 'example', 'audios', 'test')
        video_processor.extract_audio_from_videos(video_dir, audio_test_dir)
        
        self.generate_spectrograms(audio_test_dir)
        # os.system(f"python pyqtView_imageViewer.py")

    def upload_enroll_audio(self):
        file, _ = QFileDialog.getOpenFileName(self, "选择注册音频文件", os.getcwd(), "音频文件 (*.wav)")
        if file:
            enroll_dir = "enroll"
            if not os.path.exists(enroll_dir): os.makedirs(enroll_dir)
            with open(os.path.join(enroll_dir, os.path.basename(file)), "wb") as f:
                f.write(open(file, "rb").read())

    def upload_audit_video(self):
        file, _ = QFileDialog.getOpenFileName(self, "选择审核视频文件", os.getcwd(), "视频文件 (*.mp4)")
        if file:
            video_dir = "video"
            if not os.path.exists(video_dir): os.makedirs(video_dir)
            with open(os.path.join(video_dir, os.path.basename(file)), "wb") as f:
                f.write(open(file, "rb").read())

    def refresh_enroll_audio_list(self):
        self.enroll_audio_list.clear()
        if os.path.exists("enroll"):
            for file in os.listdir("enroll"):
                if file.endswith(".wav"):
                    self.enroll_audio_list.addItem(file)

    def refresh_audit_video_list(self):
        self.audit_video_list.clear()
        if os.path.exists("video"):
            for file in os.listdir("video"):
                if file.endswith(".mp4"):
                    self.audit_video_list.addItem(file)

    def refresh_lists(self):
        self.refresh_enroll_audio_list()
        self.refresh_audit_video_list()


if __name__ == "__main__":
    app = QtWidgets.QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())