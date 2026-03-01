# Pipeline Improvement Analysis

Analysis of the current dubbing pipeline with suggestions to achieve **near-perfect lip sync** and **natural Hindi voice**, optimized for Google Colab.

---

## 1. Audio Timing Alignment

### Current State
- Whisper segments use original English timing (`start`, `end`)
- XTTS synthesizes Hindi at its own pace
- Silence is inserted between segments to match original gaps
- **Problem**: Hindi speech duration rarely matches original segment duration → lip sync drifts

### Improvements

| Technique | Description | Implementation |
|-----------|-------------|----------------|
| **Per-segment time-stretching** | Stretch/compress each TTS segment to fit `end - start` | Use `librosa.effects.time_stretch()` or `scipy.signal.resample()` with ratio = `target_duration / actual_duration` |
| **XTTS speed parameter** | XTTS v2 supports `speed` in `synthesize()` | Pre-compute target duration per segment; estimate speed factor before synthesis |
| **Word-level timestamps** | Whisper `word_timestamps=True` gives finer alignment | Split long segments; synthesize per phrase for better alignment |
| **RubberBand / pyrubberband** | Higher-quality time-stretch than librosa | `pip install pyrubberband` for less artifacts on speech |

**Recommended flow:**
```
Original segment: 0.0s–2.5s (2.5s)
TTS output: 3.2s
→ time_stretch(rate=2.5/3.2) → 2.5s
```

---

## 2. Speech Duration Matching

### Current State
- No duration control; Hindi text often produces longer/shorter speech than English
- Translation can change syllable count significantly

### Improvements

| Approach | Pros | Cons |
|----------|------|------|
| **Post-hoc time-stretch** | Simple, works with any TTS | Can degrade quality if ratio > 1.3 or < 0.7 |
| **Chunk splitting** | Shorter segments = finer control | More TTS calls, slower |
| **Concise translation** | Use shorter Hindi equivalents | Requires custom MT or manual editing |
| **XTTS speed pre-estimation** | Avoids post-processing | Need heuristic: `speed ≈ orig_duration / expected_tts_duration` |

**Implementation sketch:**
```python
# In voice_cloning.py
def get_duration_stretch_ratio(original_duration: float, tts_audio: np.ndarray, sr: int) -> float:
    actual_duration = len(tts_audio) / sr
    return original_duration / actual_duration  # >1 = speed up, <1 = slow down
```

**Quality guard:** Clamp ratio to `[0.7, 1.4]` to avoid robotic artifacts. If outside range, consider re-translating with shorter/longer phrasing.

---

## 3. Voice Quality

### Current State
- Single reference WAV (3–6s)
- Default XTTS settings
- No post-processing

### Improvements

| Improvement | Action |
|-------------|--------|
| **Reference quality** | Use 5–6s clean speech, no music/noise, consistent volume |
| **Multiple references** | XTTS accepts `speaker_wav=[f1, f2, f3]` for more stable cloning |
| **Temperature** | Lower `temperature` (e.g. 0.65) for more consistent voice |
| **Fine-tuned Hindi model** | Use `Abhinay45/XTTS-Hindi-finetuned` on Hugging Face for better Hindi prosody |
| **Audio post-processing** | Light normalization, optional de-esser, match loudness to original with `pyloudnorm` |
| **Sample rate alignment** | Ensure TTS output (24kHz) is correctly handled by Wav2Lip (typically 48kHz for video) |

---

## 4. Face Restoration

### Current State
- Plain Wav2Lip only; no face enhancement
- Wav2Lip output can look blurry or low-res

### Improvements

| Option | Description | Integration |
|--------|-------------|-------------|
| **Wav2Lip + GFPGAN** | Apply GFPGAN to each frame after Wav2Lip | Use `Wav2Lip-GFPGAN` fork or two-stage: Wav2Lip → GFPGAN inference |
| **Wav2Lip + CodeFormer** | Better identity preservation | `Wav2Lip-CodeFormer` repos on GitHub |
| **Wav2Lip HQ** | Higher-res Wav2Lip variants | `wav2lip_hq` or `Wav2Lip-HQ` with 384px face model |
| **Batch processing** | Process frames in batches for GFPGAN | Reduces overhead, better GPU utilization |

**Suggested pipeline:**
```
Video → Wav2Lip (lip sync) → GFPGAN/CodeFormer (face restore) → Final
```

---

## 5. GPU Optimization for Colab

### Current State
- No explicit device management
- Models loaded without memory optimization
- Colab T4/A100 has limited VRAM (~15–40GB)

### Improvements

| Optimization | Implementation |
|--------------|----------------|
| **Unload models between stages** | After Whisper: `model.cpu(); torch.cuda.empty_cache()` |
| **Sequential loading** | Don’t keep Whisper + XTTS + Wav2Lip in VRAM at once |
| **Half precision** | `model.half()` for Whisper/XTTS where supported |
| **Batch size** | Wav2Lip: reduce `batch_size` if OOM |
| **Colab-specific** | `!nvidia-smi` to check VRAM; use Runtime → Change runtime type → GPU |
| **Gradient checkpointing** | For training only; N/A for inference |
| **Clear cache between steps** | `torch.cuda.empty_cache()` after each major step |

**Suggested Colab flow:**
```python
# 1. Transcribe (Whisper)
segments = transcribe(...)
del model; torch.cuda.empty_cache()

# 2. Translate (CPU only)
translated = translate_segments(...)

# 3. TTS (XTTS)
synthesize_to_single_audio(...)
del tts; torch.cuda.empty_cache()

# 4. Wav2Lip (subprocess or inline)
run_wav2lip(...)
```

---

## 6. Lip Sync Quality

### Current State
- Standard Wav2Lip
- `resize_factor=1`, no face restoration
- Audio must match video length; no explicit length check

### Improvements

| Improvement | Action |
|-------------|--------|
| **Audio-video length match** | Pad or trim dubbed audio to exact video duration before Wav2Lip |
| **Wav2Lip 384** | Use `wav2lip_gan.pth` (384px) for better quality than 288px |
| **Pre-process face crop** | Ensure face is centered, well-lit; Wav2Lip is sensitive to face size |
| **PAD mode** | Wav2Lip `--pads` for edge cases; some forks support `--box` for face bbox |
| **Smooth flag** | Keep `--nosmooth` off for temporal consistency |

---

## 7. Recommended Implementation Order

1. **Audio duration alignment** (time-stretch per segment) – highest impact on lip sync
2. **Model unloading / cache clearing** – essential for Colab
3. **XTTS speed parameter** – reduce need for aggressive time-stretch
4. **Face restoration** (GFPGAN) – noticeable quality gain
5. **Fine-tuned Hindi XTTS** – better naturalness
6. **Audio-video length matching** – avoid sync drift at clip boundaries

---

## 8. Summary Table

| Area | Priority | Effort | Impact |
|------|----------|--------|--------|
| Per-segment time-stretch | High | Medium | Near-perfect lip sync |
| XTTS speed parameter | High | Low | Better duration match |
| Model unload between steps | High | Low | Colab stability |
| Face restoration (GFPGAN) | Medium | Medium | Visual quality |
| Fine-tuned Hindi XTTS | Medium | Low | Voice naturalness |
| Word-level timestamps | Medium | Medium | Finer alignment |
| Multiple reference WAVs | Low | Low | Voice stability |
| Audio post-processing | Low | Low | Polish |

---

## References

- [Wav2Lip](https://github.com/Rudrabha/Wav2Lip)
- [Wav2Lip-GFPGAN](https://github.com/jecklianhuo/Wav2Lip-GFPGAN-main)
- [XTTS Hindi fine-tuned](https://huggingface.co/Abhinay45/XTTS-Hindi-finetuned)
- [librosa time_stretch](https://librosa.org/doc/latest/generated/librosa.effects.time_stretch.html)
- [pyrubberband](https://github.com/bmcfee/pyrubberband) – higher-quality time-stretch
