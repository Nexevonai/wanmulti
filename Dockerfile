# Use an NVIDIA CUDA devel image (has toolchain) and install PyTorch CU121
FROM nvidia/cuda:12.1.1-cudnn8-devel-ubuntu22.04

# Helpful env for CUDA builds (if attempted)
ENV CUDA_HOME=/usr/local/cuda \
    FORCE_CUDA=1 \
    TORCH_CUDA_ARCH_LIST="8.0;8.6;8.9;9.0"

WORKDIR /app

# System dependencies
RUN apt-get update && apt-get install -y \
    python3 \
    python3-pip \
    git \
    ffmpeg \
    build-essential \
 && rm -rf /var/lib/apt/lists/*

# Clone the upstream MultiTalk code
RUN git clone https://github.com/MeiGen-AI/MultiTalk.git .

# Python deps
COPY requirements.txt .

# Install PyTorch CU121 first (required for xformers/flash-attn pin)
RUN pip3 install --no-cache-dir \
    torch==2.4.1 torchvision==0.19.1 torchaudio==2.4.1 \
    --index-url https://download.pytorch.org/whl/cu121

# Ensure compatible xformers/flash-attn pinned to Torch 2.4.1 CU121
RUN pip3 install -U xformers==0.0.28 --index-url https://download.pytorch.org/whl/cu121 \
    && pip3 install -U setuptools wheel cmake \
    && pip3 install misaki[en] ninja psutil packaging triton==3.0.0 \
    && (pip3 install flash-attn==2.7.4.post1 --no-build-isolation || echo "flash-attn build failed; continuing without it")

# Install remaining Python requirements
RUN pip3 install --no-cache-dir -r requirements.txt

# Prefetch models into the image
COPY builder /builder
RUN python3 /builder/fetch_models.py

# Serverless entrypoint
COPY handler.py .

CMD ["python3", "-u", "handler.py"]
