from __future__ import annotations

from typing import Dict, List, Tuple
from langdetect import detect, DetectorFactory

DetectorFactory.seed = 0

# label, code
LANGUAGES: List[Tuple[str, str]] = [
    ("English (en)", "en"),
    ("Mandarin Chinese (zh)", "zh"),
    ("Hindi (hi)", "hi"),
    ("Spanish (es)", "es"),
    ("French (fr)", "fr"),
    ("Modern Standard Arabic (ar)", "ar"),
    ("Bengali (bn)", "bn"),
    ("Portuguese (pt)", "pt"),
    ("Russian (ru)", "ru"),
    ("Urdu (ur)", "ur"),
    ("Indonesian (id)", "id"),
    ("German (de)", "de"),
    ("Japanese (ja)", "ja"),
    ("Swahili (sw)", "sw"),
    ("Marathi (mr)", "mr"),
    ("Telugu (te)", "te"),
    ("Turkish (tr)", "tr"),
    ("Tamil (ta)", "ta"),
    ("Vietnamese (vi)", "vi"),
    ("Korean (ko)", "ko"),
    ("Italian (it)", "it"),
    ("Thai (th)", "th"),
    ("Gujarati (gu)", "gu"),
    ("Kannada (kn)", "kn"),
    ("Persian (fa)", "fa"),
    ("Malay (ms)", "ms"),
    ("Punjabi (pa)", "pa"),
    ("Javanese (jv)", "jv"),
    ("Hausa (ha)", "ha"),
    ("Burmese (my)", "my"),
    ("Polish (pl)", "pl"),
    ("Ukrainian (uk)", "uk"),
    ("Dutch (nl)", "nl"),
    ("Romanian (ro)", "ro"),
    ("Greek (el)", "el"),
    ("Czech (cs)", "cs"),
    ("Hungarian (hu)", "hu"),
    ("Swedish (sv)", "sv"),
    ("Danish (da)", "da"),
    ("Norwegian (no)", "no"),
    ("Finnish (fi)", "fi"),
    ("Hebrew (he)", "he"),
    ("Tagalog (tl)", "tl"),
    ("Amharic (am)", "am"),
    ("Yoruba (yo)", "yo"),
    ("Igbo (ig)", "ig"),
    ("Zulu (zu)", "zu"),
    ("Afrikaans (af)", "af"),
    ("Malayalam (ml)", "ml"),
]

LABELTOCODE = {label: code for (label, code) in LANGUAGES}
CODETOLABEL = {code: label for (label, code) in LANGUAGES}


def normalize_lang_choice(label: str) -> str:
    return LABELTOCODE.get(label, "en")


def detectlang(text: str) -> str:
    """Best-effort language detection returning an ISO-ish code."""
    try:
        code = detect(text)
        # langdetect sometimes returns 'zh-cn' etc; keep primary
        return code.split("-")[0].lower()
    except Exception:
        return "unknown"
