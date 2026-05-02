"""Project configuration constants."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
TEMP_DIR = PROJECT_ROOT / "outputs" / "temp"

# Keep frame sampling small because OCR is only supporting evidence.
DEFAULT_MAX_FRAMES = 8
DEFAULT_FRAME_INTERVAL_SECONDS = 2

# Local Whisper defaults are tuned for beginner-friendly CPU usage.
DEFAULT_WHISPER_MODEL_SIZE = "base"
DEFAULT_WHISPER_DEVICE = "cpu"
DEFAULT_WHISPER_COMPUTE_TYPE = "int8"

# OCR is optional and should stay low-weight in the analysis.
OCR_MIN_LINE_LENGTH = 8
OCR_MAX_TEXT_LINES = 6
