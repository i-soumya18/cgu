import torch
from torchvision import transforms
from PIL import Image
import numpy as np
import os
import sys

# ── Optional decord import with OpenCV fallback ───────────────────────────────
try:
    from decord import VideoReader, cpu as decord_cpu
    _USE_DECORD = True
except ImportError:
    _USE_DECORD = False
    try:
        import cv2 as _cv2
        _USE_CV2 = True
    except ImportError:
        _USE_CV2 = False

# Ensure we import GenConViTDetector from THIS directory's models.py
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))

# Import models.py from VideoDetection using absolute path
import importlib.util
_models_path = os.path.join(_THIS_DIR, 'models.py')
_spec = importlib.util.spec_from_file_location('video_models', _models_path)
_video_models = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_video_models)
GenConViTDetector = _video_models.GenConViTDetector

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

def _extract_frames_decord(video_path, num_frames):
    vr = VideoReader(video_path, ctx=decord_cpu(0))
    total_frames = len(vr)
    if total_frames < num_frames:
        indices = list(range(total_frames))
    else:
        indices = np.linspace(0, total_frames - 1, num_frames, dtype=int)
    frames = []
    for idx in indices:
        frame = vr[idx].asnumpy()
        frames.append(transform(Image.fromarray(frame)))
    return frames


def _extract_frames_cv2(video_path, num_frames):
    cap = _cv2.VideoCapture(video_path)
    total_frames = int(cap.get(_cv2.CAP_PROP_FRAME_COUNT))
    if total_frames < 1:
        total_frames = num_frames
    if total_frames < num_frames:
        indices = list(range(total_frames))
    else:
        indices = np.linspace(0, total_frames - 1, num_frames, dtype=int)
    frames = []
    for idx in indices:
        cap.set(_cv2.CAP_PROP_POS_FRAMES, int(idx))
        ret, frame = cap.read()
        if not ret:
            continue
        rgb = _cv2.cvtColor(frame, _cv2.COLOR_BGR2RGB)
        frames.append(transform(Image.fromarray(rgb)))
    cap.release()
    return frames


def extract_frames(video_path, num_frames=10):
    if _USE_DECORD:
        frames = _extract_frames_decord(video_path, num_frames)
    elif _USE_CV2:
        frames = _extract_frames_cv2(video_path, num_frames)
    else:
        raise RuntimeError(
            "Neither decord nor opencv-python is installed. "
            "Install one with: pip install decord  OR  pip install opencv-python-headless"
        )
    if not frames:
        raise RuntimeError(f"Could not extract any frames from {video_path}")
    return torch.stack(frames)

def predict_video(video_path):
    detector = GenConViTDetector()
    frames_tensor = extract_frames(video_path).to(detector.device)
    score = detector.predict(frames_tensor)
    
    is_fake = score > 0.5
    confidence = score if is_fake else (1 - score)
    label = "FAKE" if is_fake else "REAL"
    
    return label, confidence * 100, score
