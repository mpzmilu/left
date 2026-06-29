# Agent 框架 — Docker 镜像
# 构建: docker build -t agent-framework .
# 运行: docker run -e OPENAI_API_KEY=sk-xxx agent-framework --task "你好"

FROM python:3.11-slim

# 设置工作目录
WORKDIR /app

# 安装系统依赖
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    git \
    && rm -rf /var/lib/apt/lists/*

# 复制依赖文件并安装
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 复制项目代码
COPY . .

# 创建必要目录
RUN mkdir -p skills memory

# 设置环境变量
ENV PYTHONUNBUFFERED=1
ENV PYTHONPATH=/app

# 默认入口
ENTRYPOINT ["python", "entry.py"]
CMD ["--help"]
