"""
Transcription module using OpenAI Whisper.
Transcribes audio/video to text with timestamps for dubbing alignment.
"""

import logging
from pathlib import Path
from typing import List, Optional, Union

logger = logging.getLogger(__name__)


def transcribe(
    audio_path: str,
    model_size: str = "base",
    language: Optional[str] = None,
    device: Optional[str] = None,
) -> List[dict]:
    """
    Transcribe audio file to text using Whisper.

    Args:
        audio_path: Path to audio file (WAV, MP3, etc.) or video file.
        model_size: Whisper model size: tiny, base, small, medium, large, large-v2, large-v3.
        language: Source language code (e.g. 'en' for English). None = auto-detect.
        device: Device to run on ('cuda', 'cpu', or None for auto).

    Returns:
        List of segments, each with keys: start, end, text.
    """
    import whisper

    path = Path(audio_path)
    if not path.exists():
        logger.error("Audio file not found: %s", audio_path)
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    if device is None:
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"

    logger.info("Loading Whisper model: %s on %s", model_size, device)
    model = whisper.load_model(model_size, device=device)

    logger.info("Transcribing: %s", audio_path)
    result = model.transcribe(
        str(path),
        language=language,
        word_timestamps=False,
        verbose=False,
    )

    segments = [
        {"start": s["start"], "end": s["end"], "text": s["text"].strip()}
        for s in result["segments"]
        if s["text"].strip()
    ]

    logger.info("Transcribed %d segments from %s", len(segments), audio_path)
    return segments


def transcribe_to_srt(
    audio_path: str,
    output_path: str,
    model_size: str = "base",
    language: Optional[str] = None,
) -> str:
    """
    Transcribe audio and save as SRT subtitle file.

    Args:
        audio_path: Path to audio/video file.
        output_path: Path to save SRT file.
        model_size: Whisper model size.
        language: Source language code or None for auto-detect.

    Returns:
        Path to the saved SRT file.
    """
    segments = transcribe(audio_path, model_size=model_size, language=language)

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with open(out_path, "w", encoding="utf-8") as f:
        for i, seg in enumerate(segments, 1):
            start = _format_srt_time(seg["start"])
            end = _format_srt_time(seg["end"])
            f.write(f"{i}\n{start} --> {end}\n{seg['text']}\n\n")

    logger.info("Saved SRT to %s", output_path)
    return str(out_path)


def _format_srt_time(seconds: float) -> str:
    """Format seconds as SRT timestamp HH:MM:SS,mmm."""
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    ms = int((seconds % 1) * 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    audio = "output/audio.wav"
    segments = transcribe(audio, model_size="base")
    for seg in segments:
        print(f"[{seg['start']:.1f}s - {seg['end']:.1f}s] {seg['text']}")
