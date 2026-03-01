"""
Video processing utilities for the dubbing pipeline.
Handles clip extraction, audio-video merging, and final output.
"""

import logging
import subprocess
from pathlib import Path
from typing import Optional, Union

logger = logging.getLogger(__name__)

DEFAULT_CLIP_DURATION = 15


def get_video_duration(video_path: str) -> float:
    """
    Get video duration in seconds using FFprobe.

    Args:
        video_path: Path to video file.

    Returns:
        Duration in seconds.

    Raises:
        FileNotFoundError: If video does not exist.
        ValueError: If duration cannot be read.
    """
    path = Path(video_path)
    if not path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")

    cmd = [
        "ffprobe",
        "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        str(path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, check=True)
    duration_str = result.stdout.strip()
    if not duration_str:
        raise ValueError(f"Could not read duration from {video_path}")
    return float(duration_str)


def extract_clip(
    input_video: str,
    output_video: str,
    start_time: Union[int, float],
    duration: Optional[Union[int, float]] = None,
    end_time: Optional[Union[int, float]] = None,
) -> str:
    """
    Extract a clip from the input video using FFmpeg.

    Args:
        input_video: Path to input video file.
        output_video: Path to save the extracted clip.
        start_time: Start timestamp in seconds.
        duration: Clip duration in seconds (default 15). Ignored if end_time is set.
        end_time: End timestamp in seconds. If set, overrides duration.

    Returns:
        Path to the extracted clip.

    Raises:
        FileNotFoundError: If input video does not exist.
        subprocess.CalledProcessError: If FFmpeg fails.
        ValueError: If timestamps are invalid.
    """
    input_path = Path(input_video)
    output_path = Path(output_video)

    if not input_path.exists():
        logger.error("Input video not found: %s", input_video)
        raise FileNotFoundError(f"Input video not found: {input_video}")

    if end_time is not None:
        clip_duration = end_time - start_time
        if clip_duration <= 0:
            raise ValueError("end_time must be greater than start_time")
    else:
        clip_duration = duration if duration is not None else DEFAULT_CLIP_DURATION
        if clip_duration <= 0:
            raise ValueError("duration must be positive")

    output_path.parent.mkdir(parents=True, exist_ok=True)

    command = [
        "ffmpeg",
        "-y",
        "-ss", str(start_time),
        "-i", str(input_path),
        "-t", str(clip_duration),
        "-c", "copy",
        str(output_path),
    ]

    try:
        logger.info(
            "Extracting clip: %s -> %s (start=%.1fs, duration=%.1fs)",
            input_video, output_video, start_time, clip_duration,
        )
        subprocess.run(command, capture_output=True, text=True, check=True)
        logger.info("Clip extracted successfully: %s", output_video)
        return str(output_path)
    except subprocess.CalledProcessError as e:
        logger.error("FFmpeg failed: %s", e.stderr or e.stdout or str(e))
        raise


def merge_audio_video(
    video_path: str,
    audio_path: str,
    output_path: str,
) -> str:
    """
    Merge audio with video using FFmpeg.

    Replaces the video's audio track with the provided audio. Video stream
    is copied; audio is encoded to AAC for compatibility.

    Args:
        video_path: Path to video file (with or without audio).
        audio_path: Path to audio file (WAV, MP3, etc.).
        output_path: Path to save the merged output.

    Returns:
        Path to the merged output file.

    Raises:
        FileNotFoundError: If video or audio file does not exist.
        subprocess.CalledProcessError: If FFmpeg fails.
    """
    video_file = Path(video_path)
    audio_file = Path(audio_path)
    out_file = Path(output_path)

    if not video_file.exists():
        logger.error("Video file not found: %s", video_path)
        raise FileNotFoundError(f"Video file not found: {video_path}")
    if not audio_file.exists():
        logger.error("Audio file not found: %s", audio_path)
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    out_file.parent.mkdir(parents=True, exist_ok=True)

    # -map 0:v:0 = video from first input, -map 1:a:0 = audio from second input
    # -c:v copy = copy video stream, -c:a aac = encode audio as AAC for compatibility
    # -shortest = end when shortest stream ends (aligns audio length to video)
    command = [
        "ffmpeg",
        "-y",
        "-i", str(video_file),
        "-i", str(audio_file),
        "-map", "0:v:0",
        "-map", "1:a:0",
        "-c:v", "copy",
        "-c:a", "aac",
        "-b:a", "192k",
        "-shortest",
        str(out_file),
    ]

    try:
        logger.info("Merging audio %s with video %s -> %s", audio_path, video_path, output_path)
        subprocess.run(command, capture_output=True, text=True, check=True)
        logger.info("Audio and video merged successfully: %s", output_path)
        return str(out_file)
    except subprocess.CalledProcessError as e:
        logger.error("FFmpeg failed: %s", e.stderr or e.stdout or str(e))
        raise


def save_final_output(
    video_path: str,
    audio_path: str,
    output_path: str,
    video_codec: str = "libx264",
    audio_codec: str = "aac",
    audio_bitrate: str = "192k",
) -> str:
    """
    Save final dubbed output by merging video with new audio.

    Re-encodes video and audio for maximum compatibility (web, mobile, etc.).
    Use this for the final delivery file.

    Args:
        video_path: Path to video file (e.g. from Wav2Lip or original).
        audio_path: Path to dubbed audio file.
        output_path: Path to save the final output.
        video_codec: Video codec (default libx264 for H.264).
        audio_codec: Audio codec (default aac).
        audio_bitrate: Audio bitrate (default 192k).

    Returns:
        Path to the final output file.

    Raises:
        FileNotFoundError: If video or audio file does not exist.
        subprocess.CalledProcessError: If FFmpeg fails.
    """
    video_file = Path(video_path)
    audio_file = Path(audio_path)
    out_file = Path(output_path)

    if not video_file.exists():
        logger.error("Video file not found: %s", video_path)
        raise FileNotFoundError(f"Video file not found: {video_path}")
    if not audio_file.exists():
        logger.error("Audio file not found: %s", audio_path)
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    out_file.parent.mkdir(parents=True, exist_ok=True)

    command = [
        "ffmpeg",
        "-y",
        "-i", str(video_file),
        "-i", str(audio_file),
        "-map", "0:v:0",
        "-map", "1:a:0",
        "-c:v", video_codec,
        "-preset", "medium",
        "-crf", "23",
        "-c:a", audio_codec,
        "-b:a", audio_bitrate,
        "-shortest",
        str(out_file),
    ]

    try:
        logger.info("Saving final output: %s + %s -> %s", video_path, audio_path, output_path)
        subprocess.run(command, capture_output=True, text=True, check=True)
        logger.info("Final output saved: %s", output_path)
        return str(out_file)
    except subprocess.CalledProcessError as e:
        logger.error("FFmpeg failed: %s", e.stderr or e.stdout or str(e))
        raise


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    input_path = "input/source.mp4"
    output_path = "output/clip.mp4"

    extract_clip(input_path, output_path, start_time=15, duration=15)