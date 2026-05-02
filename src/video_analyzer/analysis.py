"""Rule-based analysis logic for MVP Creator Rewards-style insights."""

from __future__ import annotations

import re
from pathlib import Path

from src.config import DEFAULT_FRAME_INTERVAL_SECONDS, DEFAULT_MAX_FRAMES, OUTPUTS_DIR, TEMP_DIR
from src.models import VideoAnalysisResult
from src.video_analyzer.ocr import extract_text_from_frames
from src.video_analyzer.transcription import transcribe_media
from src.video_analyzer.video_processing import extract_audio_with_ffmpeg, sample_video_frames

TOPIC_KEYWORDS = {
    "finance": ["money", "income", "invest", "side hustle", "profit", "budget"],
    "fitness": ["workout", "gym", "fat loss", "muscle", "protein"],
    "productivity": ["focus", "habits", "discipline", "time", "routine"],
    "marketing": ["brand", "content", "audience", "conversion", "sales"],
    "education": ["how to", "learn", "tutorial", "explained", "guide"],
}

EMOTION_WORDS = {
    "urgency": ["now", "before", "fast", "quick", "today"],
    "curiosity": ["secret", "nobody", "truth", "why", "what happens"],
    "fear_of_missing_out": ["miss", "too late", "mistake", "warning"],
    "aspiration": ["success", "rich", "better", "level up", "grow"],
}


def _split_sentences(text: str) -> list[str]:
    return [part.strip() for part in re.split(r"(?<=[.!?])\s+|\n+", text) if part.strip()]


def _truncate_words(text: str, limit: int) -> str:
    words = text.split()
    if len(words) <= limit:
        return text.strip()
    return " ".join(words[:limit]).strip() + "..."


def _pick_topic(text: str) -> tuple[str, str]:
    text_low = text.lower()
    scores = {}
    for topic, keywords in TOPIC_KEYWORDS.items():
        scores[topic] = sum(1 for keyword in keywords if keyword in text_low)

    best_topic = max(scores, key=scores.get) if scores else "general"
    if scores.get(best_topic, 0) == 0:
        return "General information", "General"

    mapping = {
        "finance": ("Money / income", "Finance"),
        "fitness": ("Fitness improvement", "Health & Fitness"),
        "productivity": ("Productivity habits", "Self-improvement"),
        "marketing": ("Content/marketing growth", "Business & Marketing"),
        "education": ("Educational explainer", "Education"),
    }
    return mapping.get(best_topic, ("General information", "General"))


def _detect_hook(primary_text: str, supporting_text: str) -> str:
    primary_sentences = _split_sentences(primary_text)
    if primary_sentences:
        first_sentence = primary_sentences[0]
        if len(first_sentence) >= 12:
            return _truncate_words(first_sentence, 22)

    support_lines = [line.strip() for line in supporting_text.splitlines() if line.strip()]
    if support_lines:
        return _truncate_words(support_lines[0], 22)

    return "No clear hook detected"


def _detect_emotion(text: str) -> str:
    text_low = text.lower()
    scored = {key: sum(1 for word in words if word in text_low) for key, words in EMOTION_WORDS.items()}
    best = max(scored, key=scored.get)
    if scored[best] == 0:
        return "Neutral / informational"

    readable = {
        "urgency": "Urgency",
        "curiosity": "Curiosity",
        "fear_of_missing_out": "Fear of missing out",
        "aspiration": "Aspiration",
    }
    return readable[best]


def _creator_rewards_score(text: str, has_transcript: bool) -> int:
    text_low = text.lower()
    score = 3
    if has_transcript:
        score += 2
    if len(text.split()) > 120:
        score += 2
    if any(keyword in text_low for keyword in ["how to", "step", "guide", "explained", "mistake", "lesson"]):
        score += 2
    if any(keyword in text_low for keyword in ["story", "when i", "then", "result"]):
        score += 1
    if any(keyword in text_low for keyword in ["buy now", "follow for follow", "giveaway"]):
        score -= 2
    return max(1, min(10, score))


def _simple_summary(primary_text: str, supporting_text: str) -> str:
    sentences = _split_sentences(primary_text)
    if sentences:
        return _truncate_words(" ".join(sentences[:2]), 45)

    support_lines = [line.strip() for line in supporting_text.splitlines() if line.strip()]
    if support_lines:
        return "Transcript unavailable. Summary is based only on limited on-screen text: " + _truncate_words(
            " ".join(support_lines[:2]),
            30,
        )

    return "Limited signal detected. No reliable transcript was extracted, so the analysis is low confidence."


def _first_three_seconds_analysis(hook: str, has_transcript: bool) -> str:
    if hook == "No clear hook detected":
        if has_transcript:
            return "Speech was transcribed, but the opening promise was not distinct enough to isolate as a strong hook."
        return "No reliable opening speech or readable caption signal was extracted."

    if has_transcript:
        return f"The opening likely starts with this spoken promise or claim: '{hook}'. That gives the viewer immediate context."

    return f"The opening appears to rely on on-screen text such as '{hook}', but transcript evidence is missing."


def _keep_watching_reasons(text: str, video_format: str) -> str:
    text_low = text.lower()
    reasons = []

    if any(keyword in text_low for keyword in ["how to", "step", "tips", "ways"]):
        reasons.append("clear practical value")
    if any(keyword in text_low for keyword in ["secret", "why", "what happens", "mistake"]):
        reasons.append("curiosity about the payoff")
    if video_format == "Storytelling":
        reasons.append("desire to hear the outcome of the story")
    if any(keyword in text_low for keyword in ["result", "before", "after"]):
        reasons.append("expectation of a concrete result")

    if not reasons:
        return "The retention case is unclear because the extracted text does not show a strong payoff, structure, or curiosity gap."

    joined = ", ".join(dict.fromkeys(reasons))
    return f"Someone might keep watching for {joined}."


def _detect_format(text: str) -> tuple[str, str]:
    text_low = text.lower()

    if any(keyword in text_low for keyword in ["when i", "then", "story", "happened", "after that"]):
        return "Storytelling", "Hook -> Context -> Turning point -> Takeaway"
    if any(keyword in text_low for keyword in ["how to", "step", "tips", "3 ways", "guide"]):
        return "Educational / Listicle", "Hook -> Value points -> Recap / CTA"
    if any(keyword in text_low for keyword in ["review", "tool", "app", "product"]):
        return "Review / Recommendation", "Hook -> Demo / proof -> Verdict"
    return "Talking-head / Commentary", "Hook -> Core point -> Supporting detail"


def _target_audience(niche: str) -> str:
    if niche in {"Finance", "Business & Marketing"}:
        return "Aspiring creators, freelancers, or side-hustle audience"
    if niche == "Health & Fitness":
        return "Fitness and self-improvement audience"
    if niche == "Education":
        return "Learners seeking practical guidance"
    return "General short-form content audience"


def _product_angle(text: str) -> str:
    text_low = text.lower()
    if any(keyword in text_low for keyword in ["tool", "app", "software", "product", "course", "template"]):
        return "Possible soft-sell angle: explain the tool, show one use case, and keep any affiliate mention transparent."
    return "No explicit product angle detected from the transcript."


def _original_remake_ideas(topic: str, hook: str) -> list[str]:
    base_topic = topic.lower() if topic != "General information" else "the same core idea"
    hook_reference = hook if hook != "No clear hook detected" else f"{base_topic} for beginners"
    return [
        f"Rebuild the concept around a fresh example instead of repeating '{hook_reference}'.",
        f"Turn {base_topic} into a '3 mistakes beginners make' version with clearer lessons.",
        f"Make a before/after version that shows one measurable outcome tied to {base_topic}.",
    ]


def _script_angles(topic: str) -> list[str]:
    base_topic = topic if topic != "General information" else "this topic"
    return [
        f"'What most people get wrong about {base_topic.lower()}' angle.",
        f"'If I had to explain {base_topic.lower()} to a beginner in 30 seconds' angle.",
        f"'3 things that matter more than people think in {base_topic.lower()}' angle.",
    ]


def analyze_video_for_report(video_path: Path) -> VideoAnalysisResult:
    result = VideoAnalysisResult(video_path=video_path, file_exists=video_path.exists())

    if not result.file_exists:
        result.short_summary = "Input video file not found."
        result.first_3_seconds_analysis = "Could not analyze first 3 seconds because the file is missing."
        result.keep_watching_reasons = "Not available."
        result.original_remake_ideas = ["Add a valid video file and re-run analysis."]
        result.suggested_script_angles = ["Once the video is available, re-run analysis to generate script angles."]
        return result

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    TEMP_DIR.mkdir(parents=True, exist_ok=True)

    audio_path = TEMP_DIR / f"{video_path.stem}_audio.wav"
    audio_ok, audio_note = extract_audio_with_ffmpeg(video_path, audio_path)
    result.processing_notes.audio_extraction_note = audio_note

    transcript_source_path = audio_path if audio_ok else video_path
    transcript, transcription_note = transcribe_media(transcript_source_path)
    if not audio_ok:
        transcription_note = (
            f"Audio extraction note: {audio_note} "
            f"Transcription fallback attempted directly on the video file. {transcription_note}"
        )

    result.transcript_text = transcript
    result.processing_notes.transcription_note = transcription_note

    frames, frame_note = sample_video_frames(
        video_path,
        interval_seconds=DEFAULT_FRAME_INTERVAL_SECONDS,
        max_frames=DEFAULT_MAX_FRAMES,
    )
    ocr_text, ocr_note = extract_text_from_frames(frames) if frames else ("", "OCR skipped because no frames were sampled.")
    result.ocr_text = ocr_text
    result.processing_notes.ocr_note = f"{frame_note} {ocr_note}".strip()

    combined_parts = [part.strip() for part in [transcript, ocr_text] if part and part.strip()]
    result.combined_text = "\n\n".join(combined_parts)

    primary_text = transcript.strip()
    supporting_text = ocr_text.strip()

    if primary_text:
        result.analysis_basis = "Transcript-led analysis"
        analysis_text = primary_text
    elif supporting_text:
        result.analysis_basis = "OCR-only fallback analysis"
        analysis_text = supporting_text
    else:
        result.analysis_basis = "No reliable extracted text"
        analysis_text = ""

    result.short_summary = _simple_summary(primary_text, supporting_text)
    main_topic, niche = _pick_topic(analysis_text)
    result.main_topic = main_topic
    result.niche_category = niche
    result.hook = _detect_hook(primary_text, supporting_text)

    result.video_format, result.story_structure = _detect_format(analysis_text)
    result.first_3_seconds_analysis = _first_three_seconds_analysis(result.hook, bool(primary_text))
    result.keep_watching_reasons = _keep_watching_reasons(analysis_text, result.video_format)
    result.emotional_trigger = _detect_emotion(analysis_text)
    result.target_audience = _target_audience(niche)
    result.repeatability_score = 7 if primary_text else 4
    result.risk_of_copying = (
        "Medium: reuse the underlying structure, but rewrite the hook, examples, wording, and proof points."
    )
    result.creator_rewards_suitability_score = _creator_rewards_score(analysis_text, bool(primary_text))
    result.product_affiliate_angle = _product_angle(analysis_text)
    result.original_remake_ideas = _original_remake_ideas(main_topic, result.hook)
    result.suggested_script_angles = _script_angles(main_topic)

    if not analysis_text:
        result.first_3_seconds_analysis = "No reliable transcript or clean caption text was extracted."
        result.keep_watching_reasons = "Unknown because the video could not be converted into usable text."
        result.video_format = "Unknown"
        result.story_structure = "Unknown"
        result.emotional_trigger = "Unknown"
        result.target_audience = "Unknown"
        result.repeatability_score = 3
        result.creator_rewards_suitability_score = 2
        result.product_affiliate_angle = "Could not assess because usable speech/caption text was not extracted."

    return result
