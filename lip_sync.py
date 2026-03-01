"""
Lip sync module using Wav2Lip.
Syncs lip movements in video to match dubbed audio.
"""

import logging
import subprocess
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

# Default paths - user should set these or pass as arguments
DEFAULT_WAV2LIP_DIR = "Wav2Lip"
# wav2lip_gan.pth = 384px, better quality; wav2lip.pth = 288px, faster
DEFAULT_CHECKPOINT = "checkpoints/wav2lip_gan.pth"


def run_wav2lip(
    face_video: str,
    audio_path: str,
    output_path: str,
    checkpoint_path: Optional[str] = None,
    wav2lip_dir: Optional[str] = None,
    resize_factor: int = 1,
    rotate: bool = False,
    nosmooth: bool = False,
    use_384: bool = True,
) -> str:
    """
    Run Wav2Lip inference to lip-sync video to audio.

    Requires Wav2Lip repo cloned and checkpoint downloaded.
    See: https://github.com/Rudrabha/Wav2Lip

    Args:
        face_video: Path to video containing face (or image).
        audio_path: Path to audio file (WAV, MP3, or video with audio).
        output_path: Path to save lip-synced output video.
        checkpoint_path: Path to Wav2Lip checkpoint (.pth).
        wav2lip_dir: Path to Wav2Lip repository root.
        resize_factor: Reduce resolution for faster inference (1=full, 2=half).
        rotate: Rotate video 90 degrees (for vertical videos).
        nosmooth: Disable face smoothing.
        use_384: Prefer wav2lip_gan.pth (384px) over wav2lip.pth (288px) for better quality.

    Returns:
        Path to the output video file.

    Raises:
        FileNotFoundError: If inputs or Wav2Lip not found.
        subprocess.CalledProcessError: If inference fails.
    """
    face_path = Path(face_video)
    audio_file = Path(audio_path)
    out_path = Path(output_path)

    if not face_path.exists():
        raise FileNotFoundError(f"Face video not found: {face_video}")
    if not audio_file.exists():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    wav2lip_root = Path(wav2lip_dir or DEFAULT_WAV2LIP_DIR)
    if not wav2lip_root.exists():
        raise FileNotFoundError(
            f"Wav2Lip directory not found: {wav2lip_root}. "
            "Clone from https://github.com/Rudrabha/Wav2Lip"
        )

    if checkpoint_path and Path(checkpoint_path).exists():
        checkpoint = checkpoint_path
    elif use_384 and (wav2lip_root / "checkpoints" / "wav2lip_gan.pth").exists():
        checkpoint = str(wav2lip_root / "checkpoints" / "wav2lip_gan.pth")
    elif (wav2lip_root / "checkpoints" / "wav2lip.pth").exists():
        checkpoint = str(wav2lip_root / "checkpoints" / "wav2lip.pth")
    else:
        checkpoint = str(wav2lip_root / DEFAULT_CHECKPOINT)

    if not Path(checkpoint).exists():
        raise FileNotFoundError(
            f"Wav2Lip checkpoint not found: {checkpoint}. "
            "Download from https://github.com/Rudrabha/Wav2Lip#pre-trained-models"
        )

    inference_script = wav2lip_root / "inference.py"
    if not inference_script.exists():
        raise FileNotFoundError(
            f"Wav2Lip inference.py not found: {inference_script}"
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        "python",
        str(inference_script),
        "--checkpoint_path", checkpoint,
        "--face", str(face_path.resolve()),
        "--audio", str(audio_file.resolve()),
        "--outfile", str(out_path.resolve()),
        "--resize_factor", str(resize_factor),
    ]
    if rotate:
        cmd.append("--rotate")
    if nosmooth:
        cmd.append("--nosmooth")

    try:
        logger.info("Running Wav2Lip: %s + %s -> %s", face_video, audio_path, output_path)
        subprocess.run(cmd, cwd=str(wav2lip_root), check=True, capture_output=True, text=True)
        logger.info("Lip sync complete: %s", output_path)
        return str(out_path)
    except subprocess.CalledProcessError as e:
        logger.error("Wav2Lip failed: %s", e.stderr or e.stdout or str(e))
        raise


def lip_sync_video(
    video_path: str,
    audio_path: str,
    output_path: str,
    checkpoint_path: Optional[str] = None,
    wav2lip_dir: Optional[str] = None,
) -> str:
    """
    Convenience wrapper: lip-sync a video to new audio.
    Uses the video as face source and replaces its audio with the provided one.

    Args:
        video_path: Input video (face source).
        audio_path: New audio to lip-sync to.
        output_path: Output video path.
        checkpoint_path: Optional Wav2Lip checkpoint path.
        wav2lip_dir: Optional Wav2Lip repo path.

    Returns:
        Path to lip-synced output video.
    """
    return run_wav2lip(
        face_video=video_path,
        audio_path=audio_path,
        output_path=output_path,
        checkpoint_path=checkpoint_path,
        wav2lip_dir=wav2lip_dir,
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    run_wav2lip(
        face_video="output/clip.mp4",
        audio_path="output/dubbed_audio.wav",
        output_path="output/lipsync_output.mp4",
        wav2lip_dir="Wav2Lip",
    )
