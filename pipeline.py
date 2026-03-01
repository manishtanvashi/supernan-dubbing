"""
Main dubbing pipeline: transcription -> translation -> voice cloning -> lip sync.
Processes video from English to Hindi with voice cloning and lip sync.
Optimized for Colab with GPU memory management between stages.
"""

import argparse
import gc
import logging
from pathlib import Path
from typing import Optional

from audio_processing import extract_audio, match_audio_to_video_duration
from lip_sync import run_wav2lip
from transcription import transcribe
from translation import translate_segments
from video_processing import extract_clip, save_final_output
from voice_cloning import synthesize_to_single_audio

logger = logging.getLogger(__name__)


def _free_gpu_memory() -> None:
    """Release GPU memory. Call between pipeline stages for Colab stability."""
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def run_pipeline(
    input_video: str,
    output_video: str,
    reference_voice: str,
    *,
    start_time: float = 0,
    duration: float = 15,
    whisper_model: str = "base",
    wav2lip_dir: Optional[str] = None,
    wav2lip_checkpoint: Optional[str] = None,
    skip_lip_sync: bool = False,
    output_dir: Optional[str] = None,
    time_stretch_segments: bool = True,
    match_audio_to_video: bool = True,
    colab_mode: bool = False,
) -> str:
    """
    Run the full dubbing pipeline.

    Steps:
    1. Extract clip from input video
    2. Extract audio from clip
    3. Transcribe audio (Whisper)
    4. Translate to Hindi
    5. Synthesize Hindi speech (XTTS voice cloning)
    6. Lip sync (Wav2Lip) or merge audio with video
    7. Save final output

    Args:
        input_video: Path to source video.
        output_video: Path for final dubbed video.
        reference_voice: Path to 3–6 second reference audio for voice cloning.
        start_time: Start time for clip extraction (seconds).
        duration: Clip duration (seconds).
        whisper_model: Whisper model size (tiny, base, small, medium, large).
        wav2lip_dir: Path to Wav2Lip repo. If None, skips lip sync.
        wav2lip_checkpoint: Path to Wav2Lip checkpoint.
        skip_lip_sync: If True, only merge audio without lip sync.
        output_dir: Working directory for intermediates. Default: output/
        time_stretch_segments: Stretch TTS segments to match original timing.
        match_audio_to_video: Pad/trim dubbed audio to exact video length before lip sync.
        colab_mode: Aggressive GPU memory cleanup between stages.

    Returns:
        Path to final output video.
    """
    out_dir = Path(output_dir or "output")
    out_dir.mkdir(parents=True, exist_ok=True)

    clip_path = str(out_dir / "clip.mp4")
    audio_path = str(out_dir / "audio.wav")
    dubbed_audio_path = str(out_dir / "dubbed_audio.wav")
    lipsync_audio_path = str(out_dir / "dubbed_audio_matched.wav")
    lipsync_path = str(out_dir / "lipsync.mp4")

    def _free() -> None:
        _free_gpu_memory()

    # 1. Extract clip
    logger.info("Step 1/8: Extracting clip")
    extract_clip(input_video, clip_path, start_time=start_time, duration=duration)

    # 2. Extract audio
    logger.info("Step 2/8: Extracting audio")
    extract_audio(clip_path, audio_path)

    # 3. Transcribe (Whisper)
    logger.info("Step 3/8: Transcribing with Whisper")
    segments = transcribe(audio_path, model_size=whisper_model, language="en")
    _free()
    if not segments:
        raise ValueError("No speech detected in audio")

    # 4. Translate to Hindi (CPU only)
    logger.info("Step 4/8: Translating to Hindi")
    translated = translate_segments(segments, source_lang="en", target_lang="hi")

    # 5. Voice cloning (XTTS) with time-stretching
    logger.info("Step 5/8: Synthesizing Hindi speech with XTTS")
    synthesize_to_single_audio(
        translated,
        speaker_wav=reference_voice,
        output_path=dubbed_audio_path,
        language="hi",
        time_stretch_segments=time_stretch_segments,
    )
    _free()

    # 6. Match dubbed audio to video duration (critical for lip sync)
    if match_audio_to_video and Path(clip_path).exists():
        logger.info("Step 6/8: Matching dubbed audio to video duration")
        match_audio_to_video_duration(
            dubbed_audio_path,
            clip_path,
            lipsync_audio_path,
            sample_rate=24000,
        )
        audio_for_lipsync = lipsync_audio_path
    else:
        audio_for_lipsync = dubbed_audio_path

    # 7. Lip sync or merge (free GPU before Wav2Lip when on Colab)
    if colab_mode:
        _free()
    if not skip_lip_sync and wav2lip_dir and Path(wav2lip_dir).exists():
        logger.info("Step 7/8: Lip syncing with Wav2Lip")
        run_wav2lip(
            face_video=clip_path,
            audio_path=audio_for_lipsync,
            output_path=lipsync_path,
            wav2lip_dir=wav2lip_dir,
            checkpoint_path=wav2lip_checkpoint,
        )
        video_for_final = lipsync_path
        audio_for_final = audio_for_lipsync
    else:
        logger.info("Step 7/8: Merging audio (no lip sync)")
        video_for_final = clip_path
        audio_for_final = audio_for_lipsync

    # 8. Save final output
    logger.info("Step 8/8: Saving final output")
    save_final_output(
        video_path=video_for_final,
        audio_path=audio_for_final,
        output_path=output_video,
    )

    logger.info("Pipeline complete: %s", output_video)
    return output_video


def main():
    parser = argparse.ArgumentParser(
        description="Dubbing pipeline: English video -> Hindi with voice cloning and lip sync"
    )
    parser.add_argument("input_video", help="Input video path")
    parser.add_argument("-o", "--output", default="output/dubbed.mp4", help="Output video path")
    parser.add_argument("-r", "--reference-voice", required=True, help="Reference voice WAV for cloning")
    parser.add_argument("--start", type=float, default=0, help="Clip start time (seconds)")
    parser.add_argument("--duration", type=float, default=15, help="Clip duration (seconds)")
    parser.add_argument("--whisper", default="base", help="Whisper model: tiny, base, small, medium, large")
    parser.add_argument("--wav2lip-dir", default=None, help="Wav2Lip repo path (skip lip sync if not set)")
    parser.add_argument("--wav2lip-checkpoint", default=None, help="Wav2Lip checkpoint path")
    parser.add_argument("--no-lip-sync", action="store_true", help="Skip lip sync, only merge audio")
    parser.add_argument("--output-dir", default="output", help="Working directory for intermediates")
    parser.add_argument("--no-time-stretch", action="store_true", help="Disable TTS segment time-stretching")
    parser.add_argument("--no-audio-match", action="store_true", help="Disable audio/video duration matching")
    parser.add_argument("--colab", action="store_true", help="Colab mode: aggressive GPU memory cleanup")
    parser.add_argument("-v", "--verbose", action="store_true", help="Verbose logging")

    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    run_pipeline(
        input_video=args.input_video,
        output_video=args.output,
        reference_voice=args.reference_voice,
        start_time=args.start,
        duration=args.duration,
        whisper_model=args.whisper,
        wav2lip_dir=args.wav2lip_dir,
        wav2lip_checkpoint=args.wav2lip_checkpoint,
        skip_lip_sync=args.no_lip_sync,
        output_dir=args.output_dir,
        time_stretch_segments=not args.no_time_stretch,
        match_audio_to_video=not args.no_audio_match,
        colab_mode=args.colab,
    )


if __name__ == "__main__":
    main()
