"""
Translation module for English to Hindi.
Translates transcribed segments while preserving timing for dubbing.
"""

import logging
from typing import List, Optional

logger = logging.getLogger(__name__)


def translate_to_hindi(
    text: str,
    source_lang: str = "en",
    target_lang: str = "hi",
) -> str:
    """
    Translate a single text string from English to Hindi.

    Args:
        text: Source text to translate.
        source_lang: Source language code (default: en).
        target_lang: Target language code (default: hi for Hindi).

    Returns:
        Translated text string.
    """
    if not text or not text.strip():
        return text

    try:
        from deep_translator import GoogleTranslator
        translator = GoogleTranslator(source=source_lang, target=target_lang)
        return translator.translate(text)
    except ImportError:
        try:
            from googletrans import Translator
            translator = Translator()
            result = translator.translate(text, src=source_lang, dest=target_lang)
            return result.text
        except ImportError:
            logger.error(
                "No translation library found. Install: pip install deep-translator"
            )
            raise ImportError(
                "Install deep-translator: pip install deep-translator"
            ) from None


def translate_segments(
    segments: List[dict],
    source_lang: str = "en",
    target_lang: str = "hi",
) -> List[dict]:
    """
    Translate a list of segments (from Whisper) to Hindi.
    Preserves start/end timestamps; only translates the text.

    Args:
        segments: List of dicts with keys: start, end, text.
        source_lang: Source language code.
        target_lang: Target language code (hi for Hindi).

    Returns:
        List of dicts with same structure, text translated to Hindi.
    """
    translated = []
    for seg in segments:
        text = seg.get("text", "")
        if text:
            trans_text = translate_to_hindi(text, source_lang, target_lang)
        else:
            trans_text = ""
        translated.append({
            "start": seg["start"],
            "end": seg["end"],
            "text": trans_text,
            "original_text": text,
        })
        logger.debug("Translated: %s -> %s", text[:50], trans_text[:50])
    logger.info("Translated %d segments to Hindi", len(translated))
    return translated


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    segments = [
        {"start": 0.0, "end": 2.5, "text": "Hello, how are you?"},
        {"start": 2.5, "end": 5.0, "text": "I am fine, thank you."},
    ]
    result = translate_segments(segments)
    for seg in result:
        print(f"[{seg['start']:.1f}s - {seg['end']:.1f}s] {seg['text']}")
