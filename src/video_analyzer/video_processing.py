"""Video loading, frame sampling, and audio extraction helpers."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import List, Tuple

try:
    import cv2
except Exception:  # optional dependency
    cv2 = None


def extract_audio_with_ffmpeg(video_path: Path, output_wav_path: Path) -> Tuple[bool, str]:
    """Extract mono 16 kHz PCM WAV audio with ffmpeg."""
    try:
        cmd = [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(video_path),
            "-vn",
            "-acodec",
            "pcm_s16le",
            "-ac",
            "1",
            "-ar",
            "16000",
            str(output_wav_path),
        ]
        result = subprocess.run(cmd, capture_output=True, text=True)

        if result.returncode == 0 and output_wav_path.exists() and output_wav_path.stat().st_size > 0:
            return True, "Audio extracted with ffmpeg as mono 16 kHz WAV."

        error_message = (result.stderr or result.stdout or "").strip()
        if error_message:
            return False, f"ffmpeg audio extraction failed: {error_message}"
        return False, "ffmpeg ran but did not create a usable audio file."
    except FileNotFoundError:
        return False, "ffmpeg not found in PATH."
    except Exception as exc:
        return False, f"Audio extraction error: {exc}"


def sample_video_frames(
    video_path: Path,
    interval_seconds: int,
    max_frames: int,
) -> Tuple[List, str]:
    """Sample frames from the video at regular timestamps."""
    frames = []
    if cv2 is None:
        return frames, "OpenCV not installed; frame sampling skipped."

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return frames, "Could not open video for frame sampling."

    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    if not fps or fps <= 0:
        fps = 25.0

    duration_seconds = frame_count / fps if frame_count and frame_count > 0 else 0
    timestamps = [index * max(1, interval_seconds) for index in range(max_frames)]
    if duration_seconds > 0:
        timestamps = [timestamp for timestamp in timestamps if timestamp <= duration_seconds]

    for timestamp in timestamps:
        cap.set(cv2.CAP_PROP_POS_MSEC, float(timestamp) * 1000.0)
        ok, frame = cap.read()
        if ok and frame is not None:
            frames.append(frame)

    cap.release()

    if not frames:
        return frames, "No frames sampled."

    duration_note = f" over {duration_seconds:.1f}s" if duration_seconds > 0 else ""
    return frames, f"Sampled {len(frames)} frame(s){duration_note}."
