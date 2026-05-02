"""OCR helpers for sampled frames."""

from __future__ import annotations

import re
from typing import Iterable, Tuple

from src.config import OCR_MAX_TEXT_LINES, OCR_MIN_LINE_LENGTH

try:
    import cv2
except Exception:  # optional dependency
    cv2 = None

try:
    import pytesseract
except Exception:  # optional dependency
    pytesseract = None


def _preprocess_for_ocr(frame):
    if cv2 is None:
        return frame

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    enlarged = cv2.resize(gray, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
    blurred = cv2.medianBlur(enlarged, 3)
    _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return thresh


def _looks_like_noise(text: str) -> bool:
    if len(text) < OCR_MIN_LINE_LENGTH:
        return True

    alpha_count = sum(1 for char in text if char.isalpha())
    if alpha_count < max(4, len(text) // 3):
        return True

    symbol_count = sum(1 for char in text if not char.isalnum() and not char.isspace())
    return symbol_count > len(text) * 0.25


def _clean_ocr_line(text: str) -> str:
    text = " ".join(text.split())
    text = re.sub(r"[|`~]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def extract_text_from_frames(frames: Iterable) -> Tuple[str, str]:
    if cv2 is None or pytesseract is None:
        return "", "OCR dependencies not installed; OCR skipped."

    cleaned_lines = []

    try:
        for frame in frames:
            preprocessed = _preprocess_for_ocr(frame)
            chunk = pytesseract.image_to_string(preprocessed, config="--psm 6")
            for raw_line in chunk.splitlines():
                cleaned = _clean_ocr_line(raw_line)
                if cleaned and not _looks_like_noise(cleaned):
                    cleaned_lines.append(cleaned)
    except pytesseract.TesseractNotFoundError:
        return "", "tesseract not found in PATH."
    except Exception as exc:
        return "", f"OCR failed: {exc}"

    unique_lines = list(dict.fromkeys(cleaned_lines))
    trimmed_lines = unique_lines[:OCR_MAX_TEXT_LINES]

    if not trimmed_lines:
        return "", "OCR ran but did not find clean on-screen text."

    return "\n".join(trimmed_lines), f"OCR kept {len(trimmed_lines)} cleaned text line(s)."
