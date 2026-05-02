"""Markdown report writer for analysis output."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

from src.config import OUTPUTS_DIR
from src.models import VideoAnalysisResult


def write_markdown_report(result: VideoAnalysisResult) -> Path:
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_stem = result.video_path.stem if result.video_path else "video"
    output_path = OUTPUTS_DIR / f"report_{safe_stem}_{timestamp}.md"

    ideas = "\n".join([f"- {item}" for item in result.original_remake_ideas]) or "- None"
    script_angles = "\n".join([f"- {item}" for item in result.suggested_script_angles]) or "- None"

    content = f"""# Video Analysis Report

## Video
- File name: `{result.video_path.name}`
- File exists: `{result.file_exists}`
- Primary analysis source: {result.analysis_basis}

## Summary
- Short summary: {result.short_summary}
- Main topic: {result.main_topic}
- Niche/category: {result.niche_category}
- Hook: {result.hook}
- First 3 seconds analysis: {result.first_3_seconds_analysis}
- Why someone might keep watching: {result.keep_watching_reasons}

## Content Breakdown
- Video format: {result.video_format}
- Story structure: {result.story_structure}
- Emotional trigger: {result.emotional_trigger}
- Audience it targets: {result.target_audience}
- Repeatability score (1-10): {result.repeatability_score}
- Risk of copying: {result.risk_of_copying}

## Creator Rewards Fit
- Creator Rewards suitability score (1-10): {result.creator_rewards_suitability_score}
- Product/affiliate angle: {result.product_affiliate_angle}

## Original Remake Ideas
{ideas}

## Suggested Original TikTok Script Angles
{script_angles}

## Extracted Signals
### Transcript
{result.transcript_text or '_No transcript extracted._'}

### OCR Support Text
{result.ocr_text or '_No clean OCR text extracted._'}

## Processing Notes
- Audio extraction: {result.processing_notes.audio_extraction_note}
- Transcription: {result.processing_notes.transcription_note}
- OCR/frame sampling: {result.processing_notes.ocr_note}
"""

    output_path.write_text(content, encoding="utf-8")
    return output_path
