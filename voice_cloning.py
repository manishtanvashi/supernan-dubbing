"""
Voice cloning module using Coqui XTTS.
Generates Hindi speech from text using a reference voice.
Supports time-stretching to match original segment duration for lip sync.
"""

import logging
from pathlib import Path
from typing import List, Optional

import numpy as np

logger = logging.getLogger(__name__)

# Clamp stretch ratio to avoid robotic artifacts
STRETCH_RATIO_MIN = 0.7
STRETCH_RATIO_MAX = 1.4
XTTS_SAMPLE_RATE = 24000


def _time_stretch_audio(
    audio: np.ndarray,
    sample_rate: int,
    target_duration: float,
) -> np.ndarray:
    """
    Time-stretch audio to match target duration (preserves pitch).
    Uses librosa; falls back to resample if unavailable.
    """
    actual_duration = len(audio) / sample_rate
    if actual_duration <= 0:
        return audio
    rate = actual_duration / target_duration  # rate>1 = speed up, rate<1 = slow down
    rate = max(STRETCH_RATIO_MIN, min(STRETCH_RATIO_MAX, rate))

    try:
        import librosa
        stretched = librosa.effects.time_stretch(audio, rate=rate)
        return stretched.astype(np.float32)
    except ImportError:
        from scipy.signal import resample
        target_samples = int(len(audio) * target_duration / actual_duration)
        stretched = resample(audio, target_samples).astype(np.float32)
        return stretched


def synthesize_segments(
    segments: List[dict],
    speaker_wav: str,
    output_dir: str,
    language: str = "hi",
    device: Optional[str] = None,
) -> List[str]:
    """
    Synthesize speech for each segment using XTTS voice cloning.
    Outputs one WAV file per segment.

    Args:
        segments: List of dicts with keys: start, end, text.
        speaker_wav: Path to reference audio for voice cloning (3–6 seconds).
        output_dir: Directory to save output WAV files.
        language: Target language code (hi for Hindi).
        device: 'cuda', 'cpu', or None for auto.

    Returns:
        List of paths to generated WAV files, in segment order.
    """
    import torch
    from scipy.io import wavfile
    from TTS.api import TTS

    speaker_path = Path(speaker_wav)
    if not speaker_path.exists():
        raise FileNotFoundError(f"Speaker reference audio not found: {speaker_wav}")

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    logger.info("Loading XTTS model on %s", device)
    tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to(device)

    output_paths = []
    try:
        for i, seg in enumerate(segments):
            text = seg.get("text", "").strip()
            if not text:
                logger.warning("Empty segment %d, skipping", i)
                continue

            out_path = out_dir / f"segment_{i:04d}.wav"
            logger.info("Synthesizing segment %d: %s...", i, text[:50])

            tts.tts_to_file(
                text=text,
                file_path=str(out_path),
                speaker_wav=str(speaker_path),
                language=language,
            )
            output_paths.append(str(out_path))
    finally:
        del tts
        if device == "cuda":
            torch.cuda.empty_cache()

    logger.info("Synthesized %d segments to %s", len(output_paths), output_dir)
    return output_paths


def synthesize_to_single_audio(
    segments: List[dict],
    speaker_wav: str,
    output_path: str,
    language: str = "hi",
    device: Optional[str] = None,
    time_stretch_segments: bool = True,
) -> str:
    """
    Synthesize all segments and concatenate into a single audio file.
    Preserves timing by inserting silence between segments.
    Optionally time-stretches each segment to match original duration for lip sync.

    Args:
        segments: List of dicts with keys: start, end, text.
        speaker_wav: Path to reference audio for voice cloning.
        output_path: Path to save concatenated WAV.
        language: Target language code (hi for Hindi).
        device: 'cuda', 'cpu', or None for auto.
        time_stretch_segments: If True, stretch each TTS segment to match (end - start).

    Returns:
        Path to the output audio file.
    """
    from scipy.io import wavfile

    out_dir = Path(output_path).parent / "_segments_temp"
    out_dir.mkdir(parents=True, exist_ok=True)

    try:
        paths = synthesize_segments(
            segments, speaker_wav, str(out_dir), language, device
        )
        if not paths:
            raise ValueError("No segments were synthesized")

        sample_rate = XTTS_SAMPLE_RATE
        combined = []
        prev_end = 0.0
        path_idx = 0

        for seg in segments:
            if not seg.get("text", "").strip():
                continue

            # Insert silence to match original timing
            gap = seg["start"] - prev_end
            if gap > 0:
                silence_samples = int(gap * sample_rate)
                combined.append(np.zeros(silence_samples, dtype=np.float32))

            if path_idx < len(paths):
                seg_path = Path(paths[path_idx])
                if seg_path.exists():
                    sr, data = wavfile.read(str(seg_path))
                    if data.dtype == np.int16:
                        data = data.astype(np.float32) / 32768.0
                    if len(data.shape) > 1:
                        data = data.mean(axis=1)

                    target_duration = seg["end"] - seg["start"]
                    if time_stretch_segments and target_duration > 0.1:
                        actual_duration = len(data) / sample_rate
                        ratio = target_duration / actual_duration
                        if ratio < STRETCH_RATIO_MIN or ratio > STRETCH_RATIO_MAX:
                            logger.warning(
                                "Segment %d stretch ratio %.2f outside [%.1f, %.1f], clamping",
                                path_idx, ratio, STRETCH_RATIO_MIN, STRETCH_RATIO_MAX,
                            )
                        data = _time_stretch_audio(data, sample_rate, target_duration)

                    combined.append(data.astype(np.float32))
                path_idx += 1
            prev_end = seg["end"]

        if not combined:
            raise ValueError("No audio data to concatenate")

        audio = np.concatenate(combined)
        out_path = Path(output_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        # Normalize and save
        if np.abs(audio).max() > 1.0:
            audio = audio / np.abs(audio).max()
        wavfile.write(
            str(out_path),
            sample_rate,
            (audio * 32767).astype(np.int16),
        )
        logger.info("Saved concatenated audio to %s", output_path)
        return str(out_path)
    finally:
        # Clean up temp segment files
        if out_dir.exists():
            for f in out_dir.glob("*.wav"):
                f.unlink()
            try:
                out_dir.rmdir()
            except OSError:
                pass


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    segments = [
        {"start": 0.0, "end": 2.0, "text": "नमस्ते, आप कैसे हैं?"},
        {"start": 2.0, "end": 4.0, "text": "मैं ठीक हूँ, धन्यवाद।"},
    ]
    speaker = "reference_voice.wav"
    synthesize_segments(segments, speaker, "output/tts_segments", language="hi")
