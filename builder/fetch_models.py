import os
from huggingface_hub import snapshot_download

# Define model repositories and their target directories
models = {
    "Wan-AI/Wan2.1-I2V-14B-480P": "weights/Wan2.1-I2V-14B-480P",
    "TencentGameMate/chinese-wav2vec2-base": "weights/chinese-wav2vec2-base",
    "hexgrad/Kokoro-82M": "weights/Kokoro-82M",
    "MeiGen-AI/MeiGen-MultiTalk": "weights/MeiGen-MultiTalk"
}

# Download all the main models
for repo_id, local_dir in models.items():
    print(f"Downloading {repo_id} to {local_dir}...")
    os.makedirs(local_dir, exist_ok=True)
    snapshot_download(repo_id=repo_id, local_dir=local_dir, local_dir_use_symlinks=False)
    print(f"Finished downloading {repo_id}.")

# The original repo has a special download step for one file, let's replicate that
print("Downloading special wav2vec file...")
os.system("huggingface-cli download TencentGameMate/chinese-wav2vec2-base model.safetensors --revision refs/pr/1 --local-dir ./weights/chinese-wav2vec2-base")
print("Finished special download.")

# Link the MultiTalk models into the main Wan directory, as per instructions
print("Linking MultiTalk models...")
wan_path = "weights/Wan2.1-I2V-14B-480P"
multitalk_path = "weights/MeiGen-MultiTalk"
abs_multitalk_path = os.path.abspath(multitalk_path)

os.makedirs(wan_path, exist_ok=True)
os.makedirs(multitalk_path, exist_ok=True)

def safe_symlink(src: str, dst: str):
    if not os.path.exists(src):
        raise FileNotFoundError(f"Source not found for symlink: {src}")
    # Remove existing file or link at destination
    if os.path.lexists(dst):
        os.remove(dst)
    os.symlink(src, dst)

# Backup original index if present
old_index = os.path.join(wan_path, "diffusion_pytorch_model.safetensors.index.json")
backup_index = old_index + "_old"
if os.path.exists(old_index) and not os.path.exists(backup_index):
    try:
        os.rename(old_index, backup_index)
    except OSError as e:
        print(f"Warning: could not backup original index file: {e}")

# Create symbolic links
try:
    safe_symlink(
        os.path.join(abs_multitalk_path, "diffusion_pytorch_model.safetensors.index.json"),
        os.path.join(wan_path, "diffusion_pytorch_model.safetensors.index.json"),
    )
    safe_symlink(
        os.path.join(abs_multitalk_path, "multitalk.safetensors"),
        os.path.join(wan_path, "multitalk.safetensors"),
    )
    print("Model preparation complete.")
except Exception as e:
    print(f"Error while linking models: {e}")
