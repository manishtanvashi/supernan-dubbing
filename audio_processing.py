"""
Audio processing utilities for the dubbing pipeline.
Handles extraction, loading, and saving of audio files.
"""

import logging
import subprocess
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


def extract_audio(
    input_video: str,
    output_audio: str,
    sample_rate: int = 16000,
    channels: int = 1,
) -> str:
    """
    Extract audio from video using FFmpeg.

    Args:
        input_video: Path to video file.
        output_audio: Path to save audio file (WAV format).
        sample_rate: Output sample rate (default 16000 for Whisper).
        channels: Number of audio channels (1=mono, 2=stereo).

    Returns:
        Path to the extracted audio file.

    Raises:
        FileNotFoundError: If input video does not exist.
        subprocess.CalledProcessError: If FFmpeg fails.
        ValueError: If paths are invalid.
    """
    input_path = Path(input_video)
    output_path = Path(output_audio)

    if not input_path.exists():
        logger.error("Input video not found: %s", input_video)
        raise FileNotFoundError(f"Input video not found: {input_video}")

    output_path.parent.mkdir(parents=True, exist_ok=True)

    command = [
        "ffmpeg",
        "-y",
        "-i", str(input_path),
        "-vn",
        "-acodec", "pcm_s16le",
        "-ar", str(sample_rate),
        "-ac", str(channels),
        str(output_path),
    ]

    try:
        logger.info("Extracting audio from %s -> %s", input_video, output_audio)
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            check=True,
        )
        logger.info("Audio extracted successfully: %s", output_audio)
        return str(output_path)
    except subprocess.CalledProcessError as e:
        logger.error(
            "FFmpeg failed: %s", e.stderr or e.stdout or str(e)
        )
        raise


def load_audio(
    filepath: str,
    sample_rate: Optional[int] = None,
    mono: bool = True,
) -> Tuple[np.ndarray, int]:
    """
    Load audio from file.

    Args:
        filepath: Path to audio file (WAV, FLAC, etc.).
        sample_rate: Target sample rate. If provided and different from file, resamples.
            None = keep original sample rate.
        mono: If True, convert to mono.

    Returns:
        Tuple of (audio_data, sample_rate). audio_data is float32 in [-1, 1].

    Raises:
        FileNotFoundError: If file does not exist.
        ValueError: If file cannot be loaded.
    """
    import soundfile as sf

    path = Path(filepath)
    if not path.exists():
        logger.error("Audio file not found: %s", filepath)
        raise FileNotFoundError(f"Audio file not found: {filepath}")

    try:
        data, sr = sf.read(str(path), dtype="float32")
        logger.info("Loaded audio: %s (shape=%s, sr=%d)", filepath, data.shape, sr)
    except Exception as e:
        logger.error("Failed to load audio %s: %s", filepath, e)
        raise ValueError(f"Failed to load audio: {e}") from e

    if mono and len(data.shape) > 1:
        data = data.mean(axis=1)

    if sample_rate is not None and sample_rate != sr:
        from scipy.signal import resample
        num_samples = int(len(data) * sample_rate / sr)
        data = resample(data, num_samples).astype(np.float32)
        sr = sample_rate
        logger.debug("Resampled to %d Hz", sample_rate)

    return data, sr


def match_audio_to_video_duration(
    audio_path: str,
    video_path: str,
    output_path: str,
    sample_rate: int = 24000,
) -> str:
    """
    Pad or trim audio to exactly match video duration.
    Critical for lip sync: Wav2Lip requires audio and video to have same length.

    Args:
        audio_path: Path to audio file.
        video_path: Path to video file (duration is read from this).
        output_path: Path to save matched audio.
        sample_rate: Output sample rate (default 24000 for XTTS/Wav2Lip).

    Returns:
        Path to the matched audio file.
    """
    from video_processing import get_video_duration  # Avoid circular import

    video_duration = get_video_duration(video_path)
    data, sr = load_audio(audio_path, sample_rate=sample_rate, mono=True)

    target_samples = int(video_duration * sample_rate)
    current_samples = len(data)

    if current_samples == target_samples:
        save_audio(output_path, data, sample_rate)
        return output_path

    if current_samples < target_samples:
        # Pad with silence at the end
        padding = np.zeros(target_samples - current_samples, dtype=np.float32)
        matched = np.concatenate([data, padding])
        logger.info(
            "Padded audio %.2fs -> %.2fs (video duration)",
            current_samples / sample_rate, video_duration,
        )
    else:
        # Trim to video duration
        matched = data[:target_samples].copy()
        logger.info(
            "Trimmed audio %.2fs -> %.2fs (video duration)",
            current_samples / sample_rate, video_duration,
        )

    save_audio(output_path, matched, sample_rate)
    return output_path


def save_audio(
    filepath: str,
    data: np.ndarray,
    sample_rate: int,
    subtype: str = "PCM_16",
) -> str:
    """
    Save audio to file.

    Args:
        filepath: Output path (WAV, FLAC, etc. by extension).
        data: Audio data as float32 in [-1, 1] or int16.
        sample_rate: Sample rate in Hz.
        subtype: Subtype for WAV (e.g. PCM_16, PCM_24, FLOAT).

    Returns:
        Path to the saved file.

    Raises:
        ValueError: If data is invalid or save fails.
    """
    import soundfile as sf

    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)

    if data.size == 0:
        logger.error("Cannot save empty audio")
        raise ValueError("Cannot save empty audio")

    # Normalize float32 to [-1, 1] if needed
    if np.issubdtype(data.dtype, np.floating):
        if np.abs(data).max() > 1.0:
            data = data / np.abs(data).max()
            logger.warning("Normalized audio to [-1, 1]")
    elif np.issubdtype(data.dtype, np.integer):
        data = data.astype(np.float32) / 32768.0

    try:
        sf.write(str(path), data, sample_rate, subtype=subtype)
        logger.info("Saved audio: %s (%.2fs, %d Hz)", filepath, len(data) / sample_rate, sample_rate)
        return str(path)
    except Exception as e:
        logger.error("Failed to save audio to %s: %s", filepath, e)
        raise ValueError(f"Failed to save audio: {e}") from e


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    input_video = "output/clip.mp4"
    output_audio = "output/audio.wav"

    extract_audio(input_video, output_audio)