# 声纹识别短视频审核系统

## 简介

本项目实现了一个基于声纹识别技术的短视频审核系统。该系统能够自动提取视频文件中的音频轨道，检测语音活动（VAD），使用 VBx（Bayesian HMM clustering of x-vector sequences）算法进行说话人分割与聚类，并将提取的声纹特征与已知的声纹库（注册库）进行比对。

系统的设计目标是从大规模视频数据集中自动识别并过滤包含特定目标说话人的视频。本项目使用的测试数据来源于 Bilibili，仅用于科研目的。<span style="color:red">（如果有帮助的话请给孩子star一下叭）</span>

## 功能特性

- **视频处理**：自动从 MP4 视频文件中提取音频轨道。
- **语音活动检测 (VAD)**：基于能量的 VAD 算法，有效过滤静音和非语音片段。
- **说话人分割 (Diarization)**：集成 VBx 算法，实现鲁棒的说话人分割与聚类。
- **声纹匹配**：计算声纹特征（x-vectors）与注册库声纹的余弦相似度。
- **用户界面**：
    - **现代化 GUI**：基于 PyQt5 开发的图形界面，支持视频播放、数据管理和可视化审核。
    - **命令行工具 (CLI)**：提供命令行接口。

## 技术栈

- **开发语言**：Python 3
- **GUI 框架**：PyQt5
- **核心算法**：
    - VBx (声纹分割与聚类)
- **推理引擎**：ONNX Runtime
- **媒体处理**：MoviePy, Librosa, SoundFile, NumPy, SciPy

## 安装说明

1. 克隆本项目仓库。
2. 安装必要的依赖库：
   ```bash
   pip install -r requirements.txt
   ```

## 数据准备

由于 GitHub 仓库限制，原始的视频和注册音频数据未上传。您需要自行准备数据放入以下目录：

1.  **待审核视频**：将需要审核的 MP4/AVI 视频文件放入 `video/` 文件夹。
2.  **注册音频（黑名单）**：将已知目标说话人的音频文件（WAV 格式）放入 `enroll/` 文件夹。系统会将这些音频作为声纹黑名单进行比对。

## 使用说明

### 图形用户界面 (推荐)

启动主应用程序：
```bash
python run_audit_gui.py
```
该界面提供以下功能：
- **仪表盘**：实时视频预览和频谱图可视化。
- **数据管理**：导入注册音频（黑名单）和待审核视频。
- **审核控制**：分步或一键执行完整的审核流水线。

### 命令行接口

会不使用图形界面执行整个流程：
```bash
python run_audit_cli.py
```

### 旧版界面

旧版 GUI(很丑但是)：
```bash
python run_legacy_gui.py
```

## 项目结构

```text
e:/VBx
├── run_audit_cli.py       # 命令行入口脚本
├── run_audit_gui.py       # 现代化 GUI 入口脚本
├── run_legacy_gui.py      # 旧版 GUI 入口脚本
├── src/
│   ├── core/              # 核心逻辑 (VBx, VAD, 说话人管理)
│   ├── gui/               # 界面实现
│   ├── models/            # 模型权重 (ResNet, PLDA)
│   └── utils/             # 辅助工具
├── video/                 # 待审核视频目录
├── enroll/                # 注册音频目录
└── temp/                  # 临时文件目录
```

## 致谢

本项目集成了 **VBx** 对话人分割方案。我们遵循开源精神，感谢 Brno University of Technology 的原创工作。
- 原仓库地址：[BUTSpeechFIT/VBx](https://github.com/BUTSpeechFIT/VBx)

## 许可证

本项目仅供教育和研究使用。
