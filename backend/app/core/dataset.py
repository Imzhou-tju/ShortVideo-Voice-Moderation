import csv
import glob, numpy, os, random, soundfile, torch

import torch.nn as nn
import torch.nn.functional as F
import torchaudio
from scipy import signal


class PreEmphasis(torch.nn.Module):

    def __init__(self, coef: float = 0.97):
        super().__init__()
        self.coef = coef
        self.register_buffer(
            'flipped_filter', torch.FloatTensor([-self.coef, 1.]).unsqueeze(0).unsqueeze(0)
        )

    def forward(self, input: torch.tensor) -> torch.tensor:
        input = input.unsqueeze(1)
        input = F.pad(input, (1, 0), 'reflect')
        return F.conv1d(input, self.flipped_filter).squeeze(1)


class dataloader(object):
    def __init__(self, data_source, data_path, num_frames):
        self.num_frames = num_frames

        self.wav_name = []
        self.wav_path = []
        self.wav_spk_id = []
        self.wav_label = []

        self.torchfbank = torch.nn.Sequential(
            PreEmphasis(),
            # mfcc维度： 80维
            torchaudio.transforms.MelSpectrogram(sample_rate=16000, n_fft=512, win_length=400, hop_length=160, \
                                                 f_min = 20, f_max = 7600, window_fn=torch.hamming_window, n_mels=80),
            )

        if isinstance(data_source, list):
             # data_source is list of [id, path]
             for item in data_source:
                 spk_id = str(item[0]) # ensure id is str
                 path = item[1]
                 wav_path = path if os.path.isabs(path) else os.path.join(data_path, path)
                 self.wav_path.append(wav_path)
                 self.wav_spk_id.append(spk_id)
        else:
            # Assume csv file path
            with open(data_source, 'r', encoding='utf-8') as file:
                # 创建csv对象
                csv_reader = csv.reader(file)
                # 跳过csv文件的头部
                next(csv_reader)

                # 遍历csv的每一行
                for row in csv_reader:
                    spk_id, path = row
                    wav_path = os.path.join(data_path, path)
                    self.wav_path.append(wav_path)
                    self.wav_spk_id.append(spk_id)

        # # 保存所有标签id和分类序号的键值对
        # print("wav_spk_id:", self.wav_spk_id)
        dictkeys = {key: ii for ii, key in enumerate(set(list(self.wav_spk_id)))}
        # print("dictkeys:", dictkeys)

        # 获得说话人标签
        for id in self.wav_spk_id:
            label = dictkeys[id]
            # print("label:", label)
            self.wav_label.append(label)

    def __getitem__(self, index):
        # 读取双声道音频文件
        audio, sr = soundfile.read(self.wav_path[index])

        # # 提取左声道和右声道
        # left_channel = audio[:, 0]
        # right_channel = audio[:, 1]
        #
        # # 对左右声道进行平均处理，得到单声道音频
        # mono_audio = (left_channel + right_channel) / 2
        # audio = mono_audio

        # 定长话语
        # length = self.num_frames * 160 + 240
        # # audio.shape[0]:波形数据的总长度
        # if audio.shape[0] <= length:
        #     shortage = length - audio.shape[0]
        #     # 如果长度低于length，就补0
        #     audio = numpy.pad(audio, (0, shortage), 'wrap')
        # # 随机选择一个起点
        # start_frame = numpy.int64(random.random() * (audio.shape[0] - length))
        # audio = audio[start_frame:start_frame + length]4

        #  输入全长话语
        audio = numpy.stack([audio], axis=0)  # (1,length)

        # 提取mfcc特征
        mfcc = self.torchfbank(torch.FloatTensor(audio + 1e-6))  # (1,80，402)
        mfcc = mfcc.log()
        mfcc = mfcc - torch.mean(mfcc, dim=-1, keepdim=True)
        mfcc = mfcc.permute(0, 2, 1)  # 变成(1,402,80)
        # print("self.wav_label[index]:", self.wav_label[index])
        # print("self.wav_path[index]:", self.wav_path[index])
        return mfcc, self.wav_label[index], self.wav_path[index]

    def __len__(self):
        return len(self.wav_path)