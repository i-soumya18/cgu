"""
download_models.py
==================
Downloads all required model weights from HuggingFace Hub at startup
if they are not already present on disk.

Models downloaded:
  - ViT:     dima806/deepfake_vs_real_image_detection  → ImageDetection/models/vit/
  - SigLIP:  prithivMLmods/deepfake-detector-model-v1  → ImageDetection/models/siglip/
  - GenConViT-ED:  Deressa/GenConViT (genconvit_ed_inference.pth)  → VideoDetection/weights/
  - GenConViT-VAE: Deressa/GenConViT (genconvit_vae_inference.pth) → VideoDetection/weights/
  - Wav2Vec2: mo-thecreator/Deepfake-audio-detection   → AudioDetection/models/
"""

import os
import shutil

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def _ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def download_hf_model(repo_id: str, local_dir: str, files: list[str] | None = None) -> bool:
    """
    Download a HuggingFace model to a local directory.
    If ``files`` is given, only those filenames are downloaded.
    Returns True if download was needed/attempted, False if already cached.
    Raises RuntimeError on download failure so callers can handle it.
    """
    try:
        from huggingface_hub import snapshot_download, hf_hub_download
    except ImportError:
        raise RuntimeError(
            "huggingface_hub is not installed. "
            "Run: pip install huggingface_hub"
        )

    _ensure_dir(local_dir)

    if files:
        needed = [f for f in files if not os.path.isfile(os.path.join(local_dir, f))]
        if not needed:
            return False  # already present
        print(f"[download_models] Downloading {needed} from {repo_id} …", flush=True)
        for filename in needed:
            dest = os.path.join(local_dir, filename)
            tmp_path = hf_hub_download(repo_id=repo_id, filename=filename)
            shutil.copy2(tmp_path, dest)
    else:
        # Check if the key files already exist (config.json is always present even without weights)
        weight_files = [
            f for f in os.listdir(local_dir)
            if f.endswith((".safetensors", ".bin", ".pt", ".pth"))
        ] if os.path.isdir(local_dir) else []
        if weight_files:
            return False  # already present
        print(f"[download_models] Downloading snapshot from {repo_id} …", flush=True)
        snapshot_download(repo_id=repo_id, local_dir=local_dir)

    return True


def ensure_image_models() -> bool:
    """Ensure ViT and SigLIP model weights are present. Returns True if all weights exist."""
    vit_dir    = os.path.join(BASE_DIR, "ImageDetection", "models", "vit")
    siglip_dir = os.path.join(BASE_DIR, "ImageDetection", "models", "siglip")
    ok = True

    if not os.path.isfile(os.path.join(vit_dir, "model.safetensors")):
        print("[download_models] ViT weights missing — downloading …", flush=True)
        try:
            download_hf_model(
                "dima806/deepfake_vs_real_image_detection",
                vit_dir,
                files=["model.safetensors"],
            )
            print("[download_models] ViT weights ready.", flush=True)
        except Exception as exc:
            print(f"[download_models] ⚠️  Could not download ViT weights: {exc}", flush=True)
            print("[download_models]    Run setup.sh or download manually from:", flush=True)
            print("[download_models]    https://huggingface.co/dima806/deepfake_vs_real_image_detection", flush=True)
            ok = False
    else:
        print("[download_models] ViT weights already present.", flush=True)

    if not os.path.isfile(os.path.join(siglip_dir, "model.safetensors")):
        print("[download_models] SigLIP weights missing — downloading …", flush=True)
        try:
            download_hf_model(
                "prithivMLmods/deepfake-detector-model-v1",
                siglip_dir,
                files=["model.safetensors"],
            )
            print("[download_models] SigLIP weights ready.", flush=True)
        except Exception as exc:
            print(f"[download_models] ⚠️  Could not download SigLIP weights: {exc}", flush=True)
            print("[download_models]    Run setup.sh or download manually from:", flush=True)
            print("[download_models]    https://huggingface.co/prithivMLmods/deepfake-detector-model-v1", flush=True)
            ok = False
    else:
        print("[download_models] SigLIP weights already present.", flush=True)

    return ok


def ensure_video_models() -> bool:
    """Ensure GenConViT ED and VAE model weights are present. Returns True if all weights exist."""
    weights_dir = os.path.join(BASE_DIR, "VideoDetection", "weights")
    _ensure_dir(weights_dir)

    ed_path  = os.path.join(weights_dir, "genconvit_ed_inference.pth")
    vae_path = os.path.join(weights_dir, "genconvit_vae_inference.pth")

    if not os.path.isfile(ed_path) or not os.path.isfile(vae_path):
        missing = []
        if not os.path.isfile(ed_path):
            missing.append("genconvit_ed_inference.pth")
        if not os.path.isfile(vae_path):
            missing.append("genconvit_vae_inference.pth")
        print(f"[download_models] GenConViT weights missing — downloading {missing} …", flush=True)
        try:
            download_hf_model("Deressa/GenConViT", weights_dir, files=missing)
            print("[download_models] GenConViT weights ready.", flush=True)
        except Exception as exc:
            print(f"[download_models] ⚠️  Could not download GenConViT weights: {exc}", flush=True)
            print("[download_models]    Run setup.sh or download manually from:", flush=True)
            print("[download_models]    https://huggingface.co/Deressa/GenConViT", flush=True)
            return False
    else:
        print("[download_models] GenConViT weights already present.", flush=True)

    return True


def ensure_audio_models() -> bool:
    """Ensure Wav2Vec2 model weights are present. Returns True if all weights exist."""
    audio_dir = os.path.join(BASE_DIR, "AudioDetection", "models")
    _ensure_dir(audio_dir)

    if not os.path.isfile(os.path.join(audio_dir, "model.safetensors")):
        print("[download_models] Wav2Vec2 weights missing — downloading …", flush=True)
        try:
            download_hf_model(
                "mo-thecreator/Deepfake-audio-detection",
                audio_dir,
                files=["model.safetensors"],
            )
            print("[download_models] Wav2Vec2 weights ready.", flush=True)
        except Exception as exc:
            print(f"[download_models] ⚠️  Could not download Wav2Vec2 weights: {exc}", flush=True)
            print("[download_models]    Run setup.sh or download manually from:", flush=True)
            print("[download_models]    https://huggingface.co/mo-thecreator/Deepfake-audio-detection", flush=True)
            return False
    else:
        print("[download_models] Wav2Vec2 weights already present.", flush=True)

    return True


def ensure_all_models() -> None:
    """
    Download all model weights that are not already present.
    Prints warnings for any that cannot be downloaded but does not raise.
    """
    print("[download_models] Checking model weights …", flush=True)
    ensure_image_models()
    ensure_video_models()
    ensure_audio_models()
    print("[download_models] Model weight check complete.", flush=True)


if __name__ == "__main__":
    ensure_all_models()
