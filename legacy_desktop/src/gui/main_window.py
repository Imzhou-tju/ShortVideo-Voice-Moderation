import threading
import matplotlib
import numpy
import numpy as np
import torch
import torch.nn.functional as F
import librosa
import soundfile

from src.core.dataset import dataloader
from src.models.model_loader import load_model
# from resource.main_views import Ui_Form
from PyQt5.Qt import *
import csv
import os
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
import librosa
import soundfile
import librosa.core as lc  # 计算stft使用
from src.core import speaker_manager
# from utils.mov2wav import mov2wav
# from utils.visualize_TSNE import drawTSNE


class MainViewPane(QWidget):
    plot_spec_signal = pyqtSignal()

    # 用于标志sne图绘制完成进行更新
    plot_sne_signal = pyqtSignal()

    # 用于通知进度条更新  范围（0 - 100）
    update_progress_bar = pyqtSignal(int)
    # 处理视频结束信号 传入输出文件列表
    process_mov_final = pyqtSignal(str)
    extract_embedding_final = pyqtSignal(str)
    select_mov_final = pyqtSignal(list)

    def __init__(self, parent=None, model_path=os.path.join(os.path.dirname(__file__), "../models/spk_model.pt"), 
                 audio_output_dir="./temp/audios/test", embedding_output_dir="../resource/output/emb",
                 threshold=0.6, video_data_path="./video", audio_data_path="./enroll" , *args, **kwargs):
        """
        :param parent:   父组件
        :param model_path:  加载模型的路径
        :param resource_dir:  资源文件夹
        :param audio_output_dir:  音频输出文件夹  用于输出视频转化的音频
        :param embedding_output_dir:  说话人嵌入输出的文件夹
        :param threshold:  阈值
        :param args:
        :param kwargs:
        """

        super(MainViewPane, self).__init__()
        self.enroll_emb_path = ""
        self.threshold = threshold
        # self.resource_dir = resource_dir  # 音视频资源位置
        self.audio_output_dir = audio_output_dir  # 输出音频位置
        self.embedding_output_dir = embedding_output_dir  # 输出特征位置
        self.video_data_path = video_data_path                       # 监测视频所在路径
        self.audio_data_path = audio_data_path                       # 注册语音所在路径

        self.model = load_model(model_path)
        self.model.eval()
        self.model.to("cuda:0")

        self.setupUi(self)
        self.setWindowTitle("声纹审核系统")

        # 表格头
        self.columns_name = ["预期下架说话人音频列表", "待审核视频列表", "下架视频列表"]

        # id path分割符号
        self.split = "    "

        # 注册音频数据库
        self.enroll_database = []

        # 原始视频库列表
        self.video_database = []

        # 下架视频列表
        self.illegal_video_database = []

        # 选中的视频库 0 表示未选中 1 表示选中了video  2 表述选中了illegal
        self.dataset = 0

        # 视频播放器
        self.player = QMediaPlayer()
        # 视频播放对话框
        self.video_dialog = QDialog(self)
        self.video_dialog.setWindowTitle("视频播放窗口")

        # self.dialog.resize()
        self.video_dialog.setFixedHeight(600)
        self.video_dialog.setFixedWidth(1000)

        self.horizontalLayout = QHBoxLayout(self.video_dialog)
        self.vw = QVideoWidget(self.video_dialog)
        self.horizontalLayout.addWidget(self.vw)
        self.vw.show()
        self.player.setVideoOutput(self.vw)
        # 对话框关闭 视频要结束
        self.video_dialog.finished.connect(self.player.stop)
        self.update_list()

        # t-SNE 展示窗口
        self.sne_figure = Figure()
        self.sne_canvas = FigureCanvas(self.sne_figure)
        layout = QVBoxLayout(self.display_scatter)
        layout.addWidget(self.sne_canvas)


        # 图片展示窗口
        self.spec_dialog = QDialog(self)
        self.spec_dialog.setWindowTitle("频谱展示窗口")
        # self.spec_dialog.resize(400, 400)

        # 创建一个主窗口布局
        layout = QVBoxLayout(self.spec_dialog)

        # 创建一个spec Matplotlib图像容器
        self.spec_figure = Figure()
        self.spec_canvas = FigureCanvas(self.spec_figure)

        # 将Matplotlib图像容器添加到布局中
        layout.addWidget(self.spec_canvas)

        # 连接信号于槽
        self.plot_spec_signal.connect(self.__update_spec_canvas)
        self.plot_sne_signal.connect(self.__update_sne_canvas)
        self.update_progress_bar.connect(self.__update_progress)
        self.process_mov_final.connect(self.extract_embedding)
        self.extract_embedding_final.connect(self.select_mov)
        self.select_mov_final.connect(self.remove_selected)

        # 初始化 进度条 和 文本提示框
        self.progressBar.setValue(0)
        self.detail_display.setText("")

    # 更新进度条的槽函数
    def __update_progress(self, progress_num: int):
        # print(progress_num)
        self.progressBar.setValue(progress_num)

    # 用于更新列表中的数据
    def update_list(self):
        # 注册列表
        self.enroll_list.clear()
        self.enroll_list.addItem(self.columns_name[0])
        self.enroll_list.addItems(self.enroll_database)

        # 视频列表
        self.legitimate_video_list.clear()
        self.legitimate_video_list.addItem(self.columns_name[1])
        self.legitimate_video_list.addItems(self.video_database)

        # 下架列表
        self.ilegal_video_list.clear()
        self.ilegal_video_list.addItem(self.columns_name[2])
        self.ilegal_video_list.addItems(self.illegal_video_database)

    # 获取视频列表
    def get_file(self):
        self.video_database = []
        self.illegal_video_database = []
        # 获取文件路径
        file = QFileDialog.getOpenFileName(self, caption="选取文件", directory="./", filter="CSV Files (*.csv)")[0]
        # print("file:"+file)
        if file == "" or file is None:
            self.detail_display.append("没有选择文件\n")
            return
        self.detail_display.append("正在读取{}文件内容\n".format(file))
        # 读取文件内容 并存入video_database数据库
        try:
            with open(file, "r") as f:
                csv_reader = csv.reader(f)
                for row in csv_reader:
                    self.video_database.append(self.split.join([row[0],
                                                                os.path.normpath(os.path.join(self.video_data_path,
                                                                                              row[1][1:]))]))
        except Exception as e:
            QMessageBox.warning(self, "文件读取错误", str(e))
            print(e)
            return

        # 将内容存入对应列表进行展示
        self.update_list()

        self.detail_display.append("读取文件内容完成\n")

    def mov_wav_wrapper(self, paths: str, output_dir: str):
        audio_files = []
        for i, path in enumerate(paths):
            id = path.split(self.split)[0]
            path = path.split(self.split)[1]
            # 用于获取音频输出路径
            mv_name = os.path.basename(path)
            real_out_dir = path.replace(mv_name, "")
            real_out_dir = real_out_dir.replace(os.path.normpath(self.video_data_path), output_dir)
            # print(real_out_dir)
            # print("===============================================")
            # audio_file = mov2wav(path, real_out_dir)
            from src.utils.video_processor import extract_audio_from_video
            # Ensure real_out_dir is a file path with .wav
            if not real_out_dir.endswith('.wav'):
                 # Inspecting original logic: real_out_dir seemed to be a directory in video_tran?
                 # original: real_out_dir = path.replace(mv_name, "") ...
                 # logic in mov2wav is unknown but context implies it returns audio file path.
                 # Let's construct a wav name.
                 wav_name = os.path.splitext(mv_name)[0] + ".wav"
                 real_out_path = os.path.join(real_out_dir, wav_name)
            else:
                 real_out_path = real_out_dir
                 
            extract_audio_from_video(path, real_out_path)
            audio_file = real_out_path
            audio_files.append([id, audio_file])
            progress_num = int(((i + 1) / len(paths)) * 100)
            self.update_progress_bar.emit(progress_num)

        # 保存CSV文件
        self.write_emb_csv(os.path.join(output_dir, "video_emb_path.csv"), audio_files)

        self.process_mov_final.emit(os.path.join(output_dir, "video_emb_path.csv"))

    def write_emb_csv(self, output_file, data):
        with open(output_file, "w", encoding="utf-8", newline="") as f:
            # 2. 基于文件对象构建 csv写入对象
            csv_writer = csv.writer(f)
            # 3. 构建列表头
            name = ["artist_id", "full_path"]
            csv_writer.writerow(name)
            # 4. 写入csv文件内容
            for audio_file in data:
                csv_writer.writerow(audio_file)
            # 5. 关闭文件
            f.close()

    # 用于提取embeddding文件
    # mode 用于区分注册和测试  enroll origin
    def extract_embedding_wrapper(self, audio_paths: str, output_dir, mode):
        if not os.path.exists(output_dir):
            os.mkdir(output_dir)

        # 提取审核音频的embedding
        embeddings = dict()
        self.model.eval()
        origin_loader = dataloader(csv_path=audio_paths, data_path="")
        for i, (data, labels, wav_path) in enumerate(origin_loader):
            # speaker_embedding = model(data.cuda())
            with torch.no_grad():
                speaker_embedding = self.model(data.to("cuda:0"))
                if mode == "origin":
                    embeddings[wav_path] = speaker_embedding.cpu()
                else:
                    if labels not in embeddings:
                        embeddings[labels] = []
                    embeddings[labels].append(speaker_embedding.cpu())

            # del data
            # 更新进度条
            progress_num = int(((i + 1) / len(origin_loader)) * 100)
            self.update_progress_bar.emit(progress_num)

        numpy.save(os.path.join(output_dir, mode + "_embeddings.npy"), embeddings)

        # 如果是处理视频库中的数据，通知下一步，开始筛选
        if mode == "origin":
            self.extract_embedding_final.emit(os.path.join(output_dir, mode + "_embeddings.npy"))
        else:
            # 否则将注册音频的enbedding路径保存
            self.enroll_emb_path = os.path.join(output_dir, mode + "_embeddings.npy")
            self.detail_display.append("enroll embedding 提取完毕\n")

    # 用于提取embedding 由视频转音频结束调用
    def extract_embedding(self, audio_paths: str):
        self.detail_display.append("视频转音频完成\n")
        self.detail_display.append("音频保存至：{}\n".format(self.audio_output_dir))
        self.detail_display.append("正在提取embeeding.....\n")
        self.thread_it(func=self.extract_embedding_wrapper, args=[audio_paths, self.embedding_output_dir, "origin"])

    def select_mov_wrapper(self, origin_emb_path, enroll_emb_path, threshold):
        origin_embedding = numpy.load(origin_emb_path, allow_pickle=True).item()
        origin_embedding = {k: v for k, v in origin_embedding.items()}
        enroll_embedding = numpy.load(enroll_emb_path, allow_pickle=True).item()
        enroll_embedding = {k: v for k, v in enroll_embedding.items()}

        temp = {}
        # print(enroll_embedding)
        for id, embeddings in enroll_embedding.items():
            embeddings = torch.stack(embeddings)
            embeddings.mean()
            temp[id] = embeddings[0]

        enroll_embedding = temp

        delete_ids = []
        i = 0
        for origin_key, origin_embed in origin_embedding.items():
            for enroll_key, enroll_embed in enroll_embedding.items():
                score = F.cosine_similarity(origin_embed, enroll_embed, dim=1)[0]
                # score = torch.mean(torch.matmul(origin_embedding, enroll_embedding.T))  #
                if score > threshold:
                    delete_ids.append(origin_key)
                    break
            # 更新进度条
            progress_num = int(((i + 1) / len(origin_embedding.items())) * 100)
            i += 1
            self.update_progress_bar.emit(progress_num)

        self.select_mov_final.emit(delete_ids)

    # 绘制t-SNE图
    def display_tsne_wrapper(self, embedding_path: str):
        origin_embedding = numpy.load(embedding_path, allow_pickle=True)
        self.sne_figure.clear()

        # 在Matplotlib图像中绘制图形
        ax = self.sne_figure.add_subplot(111)
        drawTSNE(origin_embedding, ax)
        self.plot_sne_signal.emit()

    # 启动筛选视频线程
    def select_mov(self, origin_emb_path):
        self.detail_display.append("开始筛选视频.....\n")
        self.thread_it(func=self.select_mov_wrapper, args=[origin_emb_path, self.enroll_emb_path, self.threshold])
        # 同时绘制t-SNE图
        self.thread_it(func=self.display_tsne_wrapper, args=[origin_emb_path])

    # 将挑选的音频删除
    def remove_selected(self, selected):
        selected = [path.replace(".wav", ".mp4") for path in selected]
        selected = [os.path.normpath(path) for path in selected]
        selected = [path.replace(os.path.normpath(self.audio_output_dir), os.path.normpath(self.video_data_path)) for path in selected]
        # print(selected)
        temp_dataset = []
        for video in self.video_database:
            path = video.split(self.split)[1]
            path = os.path.normpath(path)
            # print(path)
            if path in selected:
                self.illegal_video_database.append(video)
            else:
                temp_dataset.append(video)
        self.video_database = temp_dataset
        self.update_list()
        self.detail_display.append("筛选完毕\n")

    def processing(self):
        # 处理视频 将视频转化为音频 并存入self.audio_output_dir
        self.detail_display.append("正在提取音频.....\n")
        self.thread_it(func=self.mov_wav_wrapper, args=[self.video_database, self.audio_output_dir])

    def get_enroll_files(self):
        self.enroll_database = []
        # 获取文件路径
        file = QFileDialog.getOpenFileName(self, caption="选取文件", directory="./", filter="CSV Files (*.csv)")[0]
        # print(file)
        if file == "" or file is None:
            self.detail_display.append("没有选择文件\n")
            return
        self.detail_display.append("正在读取{}文件内容\n".format(file))
        # 读取文件内容 存入enroll数据库
        try:
            with open(file, "r") as f:
                csv_reader = csv.reader(f)
                for row in csv_reader:
                    self.enroll_database.append(self.split.join([row[0],
                                                                os.path.normpath(os.path.join(
                                                                    self.audio_data_path,
                                                                    row[1][1:]))]))

        except Exception as e:
            QMessageBox.warning(self, "文件读取错误", str(e))
            print(e)
            return

        # 伪造数据
        # self.enroll_database = ["A{}.flac".format(i) + self.split
        #                         + "D:/study/Master materials/Project/speaker-demo/resource/audio/A{}.flac".format(i)
        #                         for i in range(6)]
        data = []
        for enroll in self.enroll_database:
            id, path = enroll.split(self.split)
            data.append([id, path])

        self.write_emb_csv(os.path.join(self.audio_output_dir, "enroll_path.csv"), data)

        # 将内容存入对应列表进行展示
        self.update_list()
        self.detail_display.append("读取完毕\n")
        self.detail_display.append("正在提取注册embeeding.....\n")
        self.thread_it(func=self.extract_embedding_wrapper,
                       args=[os.path.join(self.audio_output_dir, "enroll_path.csv"),
                             self.embedding_output_dir, "enroll"])

    def play_video(self, index: QModelIndex):
        if index is None or index.row() < 1:
            QMessageBox.warning(self, "未选择视频文件",
                                "没有选择视频文件，请进行选择")
            return
        # 获取文件路径
        self.player.stop()
        # self.player.clear()
        path = index.data()
        path = path.split(self.split)[1]
        try:
            # if QUrl.isRelative(path):
            #     path = QUrl.resolved(path)

            # print(QUrl.fromLocalFile(path))
            self.player.setMedia(QMediaContent(QUrl.fromLocalFile(path)))
            self.video_dialog.show()
            self.player.play()
        except Exception as e:
            QMessageBox.warning(self, "视频播放异常", e)
            print(e)

    def draw_warapper(self, func, *args):
        # print(args)
        func(*args)
        self.plot_spec_signal.emit()

    def display_spec(self, index: QModelIndex):
        if index is None or index.row() < 1:
            QMessageBox.warning(self, "未选择音频文件",
                                "没有选择音频文件，请进行选择")
            return
        path = index.data()
        path = path.split(self.split)[1]
        # 清空Matplotlib图像
        self.spec_figure.clear()

        # 在Matplotlib图像中绘制图形
        ax = self.spec_figure.add_subplot(111)
        # 计算谱图
        try:
            self.thread_it(func=self.draw_warapper, args=[self.draw_spec, ax, path])
        except Exception as e:
            QMessageBox.warning(self, "绘制谱图异常", e)
            print(e)

    def __update_spec_canvas(self):
        self.spec_canvas.draw()
        self.spec_dialog.show()

    def __update_sne_canvas(self):
        try:
            self.sne_canvas.draw()
            # self.sne_dialog.show()
        except Exception as e:
            print(e)
            QMessageBox.warning(self, "更新tsne出现问题", str(e))

    def draw_spec(self, ax, path):
        y = self.load_wav(path)
        if len(y) > 2 * 16000:
            y = y[1 * 16000: 3 * 16000]
        mel = self.spec(y)
        # # print(mel)
        librosa.display.specshow(mel, sr=16000, hop_length=100, x_axis='s', y_axis='linear', ax=ax)
        # ax.specgram(y, Fs=16000, NFFT=1024, noverlap=100, window=np.hamming(400))
        # ax.specgram(y, Fs=16000, cmap='viridis')
        ax.set_xlabel('Time (s)')
        ax.set_ylabel('Frequency (Hz)')
        ax.set_title('Spectrogram')

    # 线程函数
    def thread_it(self, func, args):
        t = threading.Thread(target=func, args=args)
        t.setDaemon(True)
        t.start()

    def load_wav(self, path):

        # y, sr = librosa.load(path)
        y, sr = soundfile.read(path)

        y = librosa.resample(y, orig_sr=sr, target_sr=16000)

        if type(20) is int:
            y, _ = librosa.effects.trim(y, top_db=20)
        y = np.clip(y, -1.0, 1.0)
        return y

    def build_mel_basis(self):
        mel_basis = librosa.filters.mel(sr=16000, n_fft=1024,
                                        fmin=0, fmax=8000,
                                        n_mels=80)

        return mel_basis

    def wav2mel(self, y):
        mel_basis = self.build_mel_basis()
        D = np.abs(librosa.stft(y, n_fft=1024,
                                hop_length=100, win_length=400) ** 2)
        D = np.sqrt(D)
        S = np.dot(mel_basis, D)
        log_S = np.log10(S + 1e-10)
        return log_S

    def spec(self, y):
        mag1 = np.abs(lc.stft(y, n_fft=1024, hop_length=100, win_length=400, window='hamming'))
        mag1_log = 20 * np.log(mag1)
        D1 = librosa.amplitude_to_db(mag1, ref=np.max)
        return D1


if __name__ == '__main__':
    import sys

    app = QApplication(sys.argv)

    window = MainViewPane()
    window.show()

    sys.exit(app.exec_())
