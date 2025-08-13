import os
import subprocess
import json
import runpod
import requests
import tempfile
import uuid
import base64


def download_file(url, temp_dir):
    """Download a file from a URL to a temporary directory."""
    if not url:
        return None
    try:
        resp = requests.get(url, stream=True, timeout=60)
        resp.raise_for_status()
        ext = os.path.splitext(url.split('?')[0])[1] or '.bin'
        local_name = f"{uuid.uuid4()}{ext}"
        local_path = os.path.join(temp_dir, local_name)
        with open(local_path, 'wb') as f:
            for chunk in resp.iter_content(chunk_size=8192):
                if chunk:
                    f.write(chunk)
        return local_path
    except Exception as e:
        print(f"Download failed for {url}: {e}")
        return None


def handler(job):
    job_input = job.get('input', {})

    with tempfile.TemporaryDirectory() as tmp:
        # 1) download inputs
        image_path = download_file(job_input.get('image_path'), tmp)
        if not image_path:
            return {"error": "image_path download failed"}

        audio_paths = {}
        for speaker, audio_url in (job_input.get('audio_paths') or {}).items():
            lp = download_file(audio_url, tmp)
            if not lp:
                return {"error": f"audio download failed for {speaker}"}
            audio_paths[speaker] = lp

        # 2) write input json expected by upstream script
        input_json = {
            "prompt": job_input.get("prompt"),
            "image_path": image_path,
            "audio_paths": audio_paths
        }
        input_json_path = os.path.join(tmp, 'input.json')
        with open(input_json_path, 'w') as f:
            json.dump(input_json, f)

        # 3) run generation
        os.makedirs('outputs', exist_ok=True)
        out_prefix = f"outputs/{job.get('id', uuid.uuid4().hex)}"
        args = [
            "python", "generate_multitalk.py",
            "--ckpt_dir", "weights/Wan2.1-I2V-14B-480P",
            "--wav2vec_dir", "weights/chinese-wav2vec2-base",
            "--input_json", input_json_path,
            "--sample_steps", str(job_input.get("sample_steps", 40)),
            "--sample_audio_guide_scale", str(job_input.get("sample_audio_guide_scale", 2.0)),
            "--sample_text_guide_scale", str(job_input.get("sample_text_guide_scale", 1.0)),
            "--mode", "streaming",
            "--save_file", out_prefix
        ]

        # Optional flags
        if job_input.get("use_teacache", True):
            args.append("--use_teacache")
        if job_input.get("num_persistent_param_in_dit") is not None:
            args += ["--num_persistent_param_in_dit", str(job_input["num_persistent_param_in_dit"])]
        if job_input.get("audio_mode") in {"tts"}:
            args += ["--audio_mode", job_input["audio_mode"]]
        if job_input.get("lora_dir"):
            args += ["--lora_dir", job_input["lora_dir"]]
        if job_input.get("lora_scale") is not None:
            args += ["--lora_scale", str(job_input["lora_scale"])]
        if job_input.get("quant"):
            args += ["--quant", str(job_input["quant"])]
        if job_input.get("quant_dir"):
            args += ["--quant_dir", job_input["quant_dir"]]
        if job_input.get("sample_shift") is not None:
            args += ["--sample_shift", str(job_input["sample_shift"])]

        print("Running:", " ".join(args))
        proc = subprocess.run(args, capture_output=True, text=True)
        if proc.returncode != 0:
            return {"error": "generation failed", "stdout": proc.stdout, "stderr": proc.stderr}

        # 4) mux frames and audio to mp4
        video_path = f"{out_prefix}.mp4"
        audio_file = os.path.join(out_prefix, "audio.wav")
        frame_glob = os.path.join(out_prefix, "%5d.png")
        ffmpeg_cmd = [
            "ffmpeg", "-y", "-i", frame_glob, "-i", audio_file,
            "-c:v", "libx264", "-preset", "fast", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k", "-shortest", video_path
        ]
        mux = subprocess.run(ffmpeg_cmd, capture_output=True, text=True)
        if mux.returncode != 0:
            return {"error": "ffmpeg failed", "stdout": mux.stdout, "stderr": mux.stderr, "gen_stdout": proc.stdout}

        with open(video_path, "rb") as f:
            b64 = base64.b64encode(f.read()).decode("utf-8")
        return {"video_base64": b64}


runpod.serverless.start({"handler": handler})
