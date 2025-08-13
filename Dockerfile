# Use a GPU-ready PyTorch image to avoid CUDA/toolchain issues
FROM runpod/pytorch:2.4.1-py3.10-cu121

WORKDIR /app

# System dependencies
RUN apt-get update && apt-get install -y \
    git \
    ffmpeg \
 && rm -rf /var/lib/apt/lists/*

# Clone the upstream MultiTalk code
RUN git clone https://github.com/MeiGen-AI/MultiTalk.git .

# Python deps
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Ensure compatible xformers/flash-attn pinned to Torch 2.4.1 CU121
RUN pip install -U xformers==0.0.28 --index-url https://download.pytorch.org/whl/cu121 \
    && pip install flash-attn==2.7.4.post1 --no-build-isolation

# Prefetch models into the image
COPY builder /builder
RUN python3 /builder/fetch_models.py

# Serverless entrypoint
COPY handler.py .

CMD ["python3", "-u", "handler.py"]
