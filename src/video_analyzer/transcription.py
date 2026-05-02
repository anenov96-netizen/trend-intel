"""Local Whisper transcription helpers."""

from __future__ import annotations

import json
import subprocess
import sys
import textwrap
from pathlib import Path
from typing import Tuple

from src.config import (
    DEFAULT_WHISPER_COMPUTE_TYPE,
    DEFAULT_WHISPER_DEVICE,
    DEFAULT_WHISPER_MODEL_SIZE,
)


def _friendly_subprocess_error(stderr_text: str, return_code: int) -> str:
    cleaned = " ".join(stderr_text.split())
    if cleaned:
        return (
            "Local Whisper subprocess failed. "
            f"Exit code: {return_code}. Details: {cleaned}"
        )
    return (
        "Local Whisper subprocess exited unexpectedly without a Python traceback. "
        "This usually points to a local runtime compatibility issue with native libraries."
    )


def transcribe_media(media_path: Path) -> Tuple[str, str]:
    """Transcribe local media with faster-whisper in a subprocess.

    The subprocess keeps the main report flow alive even if native inference
    libraries fail hard on the current machine.
    """
    if not media_path.exists():
        return "", "Media file not available for transcription."

    helper_code = textwrap.dedent(
        """
        import json
        import sys

        def friendly_error(exc):
            message = str(exc).strip() or exc.__class__.__name__
            lower_message = message.lower()
            if "not found" in lower_message and "model" in lower_message:
                return f"Whisper model load failed: {message}"
            if any(token in lower_message for token in ["download", "connection", "timeout", "huggingface", "network"]):
                return (
                    "Whisper model could not be downloaded. "
                    "The first run needs internet to download the model once. "
                    f"Original error: {message}"
                )
            return f"Local Whisper transcription failed: {message}"

        try:
            from faster_whisper import WhisperModel
        except Exception as exc:
            print(json.dumps({"ok": False, "note": f"faster-whisper import failed: {exc}"}))
            raise SystemExit(0)

        media_path = sys.argv[1]
        model_size = sys.argv[2]
        device = sys.argv[3]
        compute_type = sys.argv[4]

        try:
            model = WhisperModel(model_size, device=device, compute_type=compute_type)
            segments, info = model.transcribe(
                media_path,
                beam_size=5,
                vad_filter=True,
                condition_on_previous_text=False,
            )

            segment_text = []
            for segment in segments:
                text = " ".join(segment.text.split())
                if text:
                    segment_text.append(text)

            transcript_text = " ".join(segment_text).strip()
            if not transcript_text:
                note = (
                    f"Local Whisper model '{model_size}' loaded on {device} with compute_type={compute_type}. "
                    "Whisper ran but did not return readable speech. "
                    "The video may have no speech, very noisy audio, or music-only audio."
                )
                print(json.dumps({"ok": True, "text": "", "note": note}))
                raise SystemExit(0)

            language = getattr(info, "language", "unknown")
            probability = getattr(info, "language_probability", None)
            if isinstance(probability, (float, int)):
                language_note = f"Detected language: {language} ({probability:.2f} confidence)."
            else:
                language_note = f"Detected language: {language}."

            note = (
                f"Local Whisper model '{model_size}' loaded on {device} with compute_type={compute_type}. "
                f"{language_note}"
            )
            print(json.dumps({"ok": True, "text": transcript_text, "note": note}))
        except Exception as exc:
            print(json.dumps({"ok": False, "note": friendly_error(exc)}))
        """
    )

    compute_types = [DEFAULT_WHISPER_COMPUTE_TYPE, "float32"]
    failure_notes = []

    for compute_type in compute_types:
        command = [
            sys.executable,
            "-c",
            helper_code,
            str(media_path),
            DEFAULT_WHISPER_MODEL_SIZE,
            DEFAULT_WHISPER_DEVICE,
            compute_type,
        ]
        result = subprocess.run(command, capture_output=True, text=True)

        if result.returncode != 0:
            failure_notes.append(f"{compute_type}: {_friendly_subprocess_error(result.stderr, result.returncode)}")
            continue

        stdout_text = result.stdout.strip()
        if not stdout_text:
            failure_notes.append(
                f"{compute_type}: Local Whisper subprocess finished without returning transcription data."
            )
            continue

        last_line = stdout_text.splitlines()[-1]
        try:
            payload = json.loads(last_line)
        except json.JSONDecodeError:
            failure_notes.append(f"{compute_type}: Local Whisper subprocess returned unreadable output.")
            continue

        transcript_text = payload.get("text", "").strip()
        note = payload.get("note", "Local Whisper transcription attempted.")
        if payload.get("ok", False):
            return transcript_text, note

        failure_notes.append(f"{compute_type}: {note}")

    return "", " | ".join(failure_notes)
