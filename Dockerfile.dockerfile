# 基础镜像：Python 3.9轻量版
FROM python:3.9-slim

# 设置工作目录
WORKDIR /app

# 安装系统依赖（FFmpeg、gcc用于编译部分Python依赖）
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    gcc \
    && rm -rf /var/lib/apt/lists/*

# 复制项目文件
COPY . /app

# 安装Python依赖
RUN pip install --no-cache-dir -r requirements.txt

# 下载预训练模型（避免容器运行时下载，节省时间）
RUN python -c "import whisper; whisper.load_model('base.en')" && \
    python -c "from TTS.api import TTS; TTS(model_name='tts_models/en/ljspeech/tacotron2-DDC_ph', gpu=False)" && \
    python -m spacy download en_core_web_sm

# 暴露音频输入输出目录（可选，用于外部挂载）
VOLUME ["/app/audio"]

# 容器启动命令（运行语音助手服务）
CMD ["python", "assistant_main.py"]
