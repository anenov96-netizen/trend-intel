"""Simple data models for analysis results."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional


@dataclass
class ProcessingNotes:
    audio_extraction_note: str = "Not attempted"
    transcription_note: str = "Not attempted"
    ocr_note: str = "Not attempted"


@dataclass
class VideoAnalysisResult:
    video_path: Path
    file_exists: bool
    transcript_text: str = ""
    ocr_text: str = ""
    combined_text: str = ""
    analysis_basis: str = "No reliable text extracted"
    short_summary: str = ""
    main_topic: str = "Unknown"
    niche_category: str = "General"
    hook: str = "No clear hook detected"
    first_3_seconds_analysis: str = "Insufficient evidence"
    keep_watching_reasons: str = "Insufficient evidence"
    video_format: str = "Unknown"
    story_structure: str = "Unknown"
    emotional_trigger: str = "Unknown"
    target_audience: str = "General audience"
    repeatability_score: int = 5
    original_remake_ideas: List[str] = field(default_factory=list)
    risk_of_copying: str = "Medium"
    creator_rewards_suitability_score: int = 5
    product_affiliate_angle: str = "No clear product angle detected"
    suggested_script_angles: List[str] = field(default_factory=list)
    processing_notes: ProcessingNotes = field(default_factory=ProcessingNotes)
    output_path: Optional[Path] = None
