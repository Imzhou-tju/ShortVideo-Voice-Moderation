# 声纹识别短视频审核系统

## 简介

本项目实现了一个基于声纹识别技术的短视频审核系统。该系统能够自动提取视频文件中的音频轨道，检测语音活动（VAD），使用 VBx（Bayesian HMM clustering of x-vector sequences）算法进行说话人分割与聚类，并将提取的声纹特征与已知的声纹库（注册库）进行比对。

系统的设计目标是从大规模视频数据集中自动识别并过滤包含特定目标说话人的视频。本项目使用的测试数据来源于 Bilibili，仅用于科研目的。<span style="color:red">（如果有帮助的话请给孩子star一下叭）</span>

## 功能特性

- **视频处理**：自动从 MP4 视频文件中提取音频轨道。
- **语音活动检测 (VAD)**：基于VAD 算法，有效过滤静音和非语音片段。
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
2. 安装后端依赖库：
   ```bash
   pip install -r backend/requirements.txt
   ```
3. 安装前端依赖 (需 Node.js 环境)：
   ```bash
   cd frontend
   npm install
   ```

## 数据准备

由于 GitHub 仓库限制，原始的视频和注册音频数据未上传。您需要自行准备数据放入以下目录：

1.  **待审核视频**：将需要审核的 MP4/AVI 视频文件放入 `video/` 文件夹。
2.  **注册音频（黑名单）**：将已知目标说话人的音频文件（WAV 格式）放入 `enroll/` 文件夹。系统会将这些音频作为声纹黑名单进行比对。

## 使用说明

本项目已重构为标准的前后端分离架构（FastAPI + Vue）。

### 1. 启动后端 API 服务

```bash
cd backend/app
uvicorn main:app --reload
```
后端启动后，浏览器打开 `http://localhost:8000/docs` 可查看并测试自动生成的 API 文档。

### 2. 启动前端 Web 界面

```bash
cd frontend
npm run dev
```
打开终端提示的本地链接（如 `http://localhost:5173`）即可使用现代化的 Web 审核界面。

### 3. 命令行接口 (CLI)

如果不需要图形界面，可直接在项目根目录执行命令行审核流程：
```bash
python backend/scripts/run_cli.py
```

### 4. 历史桌面版 GUI (已归档)

如果您仍希望运行旧版的 PyQt 桌面应用，我们已将其归档在 `legacy_desktop` 目录中：
```bash
cd legacy_desktop
python run_audit_gui.py
```
*(注意：旧版代码不再作为主要维护方向)*

## 项目结构

```text
ShortVideo-Voice-Moderation/
├── backend/               # Python FastAPI 后端服务
│   ├── app/               # 核心逻辑 (API, VAD, VBx, Models)
│   ├── scripts/           # 命令行工具
│   └── requirements.txt   # 后端依赖
├── frontend/              # Vue + Vite 现代 Web 前端
├── legacy_desktop/        # 归档的旧版 PyQt 桌面应用代码
├── video/                 # 待审核视频目录
├── enroll/                # 注册音频（黑名单）目录
└── temp/                  # 临时文件目录
```

## 致谢

本项目集成了 **VBx** 对话人分割方案。我们遵循开源精神，感谢 Brno University of Technology 的原创工作。
- VBx仓库地址：[BUTSpeechFIT/VBx](https://github.com/BUTSpeechFIT/VBx)

## 许可证

本项目仅供教育和研究使用。
