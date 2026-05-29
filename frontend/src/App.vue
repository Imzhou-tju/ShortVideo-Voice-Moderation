<script setup>
import { ref, onMounted } from 'vue'

const videos = ref([])
const enrolls = ref([])
const videoFile = ref(null)
const enrollFile = ref(null)

const API_BASE = 'http://localhost:8000/api'

const fetchVideos = async () => {
  try {
    const res = await fetch(`${API_BASE}/videos`)
    const data = await res.json()
    videos.value = data.files
  } catch (e) {
    console.error("Error fetching videos:", e)
  }
}

const fetchEnrolls = async () => {
  try {
    const res = await fetch(`${API_BASE}/enrolls`)
    const data = await res.json()
    enrolls.value = data.files
  } catch (e) {
    console.error("Error fetching enrolls:", e)
  }
}

const handleVideoChange = (e) => {
  if(e.target.files.length > 0) {
    videoFile.value = e.target.files[0]
  }
}

const handleEnrollChange = (e) => {
  if(e.target.files.length > 0) {
    enrollFile.value = e.target.files[0]
  }
}

const uploadVideo = async () => {
  if (!videoFile.value) return alert("请先选择视频文件")
  const formData = new FormData()
  formData.append('file', videoFile.value)
  try {
    await fetch(`${API_BASE}/upload/video`, { method: 'POST', body: formData })
    videoFile.value = null
    fetchVideos()
  } catch(e) {
    console.error(e)
    alert("上传视频失败")
  }
}

const uploadEnroll = async () => {
  if (!enrollFile.value) return alert("请先选择音频文件")
  const formData = new FormData()
  formData.append('file', enrollFile.value)
  try {
    await fetch(`${API_BASE}/upload/enroll`, { method: 'POST', body: formData })
    enrollFile.value = null
    fetchEnrolls()
  } catch(e) {
    console.error(e)
    alert("上传音频失败")
  }
}

const startAudit = () => {
  alert("系统已经集成了上传功能，后续的审核调度 API 还在开发中。")
}

onMounted(() => {
  fetchVideos()
  fetchEnrolls()
})
</script>

<template>
  <div class="app-container">
    <div class="header">
      <h1>短视频声纹审核系统</h1>
      <p>AI-Powered Audio Deepfake Detection</p>
    </div>

    <div class="cards-wrapper">
      <!-- 视频上传卡片 -->
      <div class="glass-card">
        <div class="card-header">
          <div class="icon video-icon"></div>
          <h2>待审核视频</h2>
        </div>
        <p class="desc">上传您需要审核的短视频文件 (MP4/AVI)</p>
        
        <div class="upload-area">
          <input type="file" accept="video/*" @change="handleVideoChange" class="file-input" />
          <button class="btn btn-primary" @click="uploadVideo" :disabled="!videoFile">
            {{ videoFile ? `上传 ${videoFile.name}` : '选择视频并上传' }}
          </button>
        </div>

        <div class="file-list">
          <h3>已上传视频 ({{ videos.length }})</h3>
          <ul>
            <li v-for="v in videos" :key="v">{{ v }}</li>
            <li v-if="videos.length === 0" class="empty">暂无文件</li>
          </ul>
        </div>
      </div>

      <!-- 黑名单上传卡片 -->
      <div class="glass-card">
        <div class="card-header">
          <div class="icon audio-icon"></div>
          <h2>注册黑名单库</h2>
        </div>
        <p class="desc">上传已知目标说话人的音频文件 (WAV格式)</p>

        <div class="upload-area">
          <input type="file" accept="audio/*" @change="handleEnrollChange" class="file-input" />
          <button class="btn btn-secondary" @click="uploadEnroll" :disabled="!enrollFile">
            {{ enrollFile ? `上传 ${enrollFile.name}` : '选择音频并上传' }}
          </button>
        </div>

        <div class="file-list">
          <h3>黑名单声纹 ({{ enrolls.length }})</h3>
          <ul>
            <li v-for="a in enrolls" :key="a">{{ a }}</li>
            <li v-if="enrolls.length === 0" class="empty">暂无文件</li>
          </ul>
        </div>
      </div>
    </div>

    <div class="action-area">
      <button class="btn btn-glow" @click="startAudit">开始智能审核</button>
    </div>
  </div>
</template>

<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;800&display=swap');

:root {
  --bg-color: #0b0f19;
  --text-primary: #ffffff;
  --text-secondary: #94a3b8;
  --accent-primary: #3b82f6;
  --accent-secondary: #8b5cf6;
}

* {
  box-sizing: border-box;
  margin: 0;
  padding: 0;
  font-family: 'Inter', sans-serif;
}

body {
  background-color: var(--bg-color);
  background-image: 
    radial-gradient(circle at 15% 50%, rgba(59, 130, 246, 0.15) 0%, transparent 50%),
    radial-gradient(circle at 85% 30%, rgba(139, 92, 246, 0.15) 0%, transparent 50%);
  color: var(--text-primary);
  min-height: 100vh;
  display: flex;
  justify-content: center;
  align-items: center;
}

.app-container {
  width: 100%;
  max-width: 1100px;
  padding: 2rem;
  display: flex;
  flex-direction: column;
  gap: 3rem;
}

.header {
  text-align: center;
}

.header h1 {
  font-size: 2.5rem;
  font-weight: 800;
  background: linear-gradient(to right, #60a5fa, #c084fc);
  -webkit-background-clip: text;
  color: transparent;
  margin-bottom: 0.5rem;
}

.header p {
  color: var(--text-secondary);
  font-size: 1.1rem;
}

.cards-wrapper {
  display: flex;
  gap: 2rem;
  flex-wrap: wrap;
}

.glass-card {
  flex: 1;
  min-width: 300px;
  background: rgba(255, 255, 255, 0.03);
  backdrop-filter: blur(10px);
  -webkit-backdrop-filter: blur(10px);
  border: 1px solid rgba(255, 255, 255, 0.1);
  border-radius: 24px;
  padding: 2rem;
  box-shadow: 0 25px 50px -12px rgba(0, 0, 0, 0.25);
  transition: transform 0.3s ease, border-color 0.3s ease;
}

.glass-card:hover {
  transform: translateY(-5px);
  border-color: rgba(255, 255, 255, 0.2);
}

.card-header {
  display: flex;
  align-items: center;
  gap: 1rem;
  margin-bottom: 0.5rem;
}

.card-header h2 {
  font-size: 1.5rem;
  font-weight: 600;
}

.icon {
  width: 32px;
  height: 32px;
  border-radius: 8px;
}

.video-icon {
  background: linear-gradient(135deg, #3b82f6, #2dd4bf);
}

.audio-icon {
  background: linear-gradient(135deg, #8b5cf6, #f43f5e);
}

.desc {
  color: var(--text-secondary);
  font-size: 0.9rem;
  margin-bottom: 2rem;
}

.upload-area {
  display: flex;
  flex-direction: column;
  gap: 1rem;
  margin-bottom: 2rem;
}

.file-input {
  color: var(--text-secondary);
}

.file-input::file-selector-button {
  border: none;
  background: rgba(255,255,255,0.1);
  padding: 0.5rem 1rem;
  border-radius: 8px;
  color: white;
  cursor: pointer;
  margin-right: 1rem;
  transition: background 0.3s;
}

.file-input::file-selector-button:hover {
  background: rgba(255,255,255,0.2);
}

.btn {
  border: none;
  padding: 1rem;
  border-radius: 12px;
  font-size: 1rem;
  font-weight: 600;
  cursor: pointer;
  color: white;
  transition: all 0.3s ease;
}

.btn:disabled {
  opacity: 0.5;
  cursor: not-allowed;
}

.btn-primary {
  background: linear-gradient(to right, #2563eb, #3b82f6);
}

.btn-primary:hover:not(:disabled) {
  box-shadow: 0 0 20px rgba(59, 130, 246, 0.5);
}

.btn-secondary {
  background: linear-gradient(to right, #7c3aed, #8b5cf6);
}

.btn-secondary:hover:not(:disabled) {
  box-shadow: 0 0 20px rgba(139, 92, 246, 0.5);
}

.file-list {
  background: rgba(0, 0, 0, 0.2);
  border-radius: 12px;
  padding: 1rem;
  min-height: 150px;
}

.file-list h3 {
  font-size: 0.9rem;
  color: var(--text-secondary);
  margin-bottom: 1rem;
  text-transform: uppercase;
  letter-spacing: 0.05em;
}

.file-list ul {
  list-style: none;
}

.file-list li {
  padding: 0.5rem 0;
  border-bottom: 1px solid rgba(255,255,255,0.05);
  font-size: 0.9rem;
}

.file-list li.empty {
  color: rgba(255,255,255,0.3);
  border-bottom: none;
  font-style: italic;
}

.file-list li:last-child {
  border-bottom: none;
}

.action-area {
  display: flex;
  justify-content: center;
}

.btn-glow {
  background: linear-gradient(45deg, #ff007a, #7a00ff);
  padding: 1.2rem 4rem;
  border-radius: 50px;
  font-size: 1.2rem;
  text-transform: uppercase;
  letter-spacing: 2px;
  box-shadow: 0 0 30px rgba(255, 0, 122, 0.4);
}

.btn-glow:hover {
  transform: scale(1.05);
  box-shadow: 0 0 50px rgba(255, 0, 122, 0.6);
}
</style>
