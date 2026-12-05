"""Общие схемы меток для всех моделей проекта.

Две схемы, переключаются аргументом --labels:
  emotion6 — 6 эмоций CREMA-D;
  valence3 — валентность (negative / neutral / positive).

Модели лица и голоса ОБЯЗАНЫ использовать одну и ту же схему,
иначе их предсказания нельзя объединить.
"""

# Коды эмоций в именах файлов CREMA-D -> полное название
CREMA_EMOTIONS = {
    "ANG": "anger",
    "DIS": "disgust",
    "FEA": "fear",
    "HAP": "happy",
    "NEU": "neutral",
    "SAD": "sad",
}

# Сопоставление эмоций и валентности (обсуждается на первом созвоне)
EMOTION_TO_VALENCE = {
    "anger": "negative",
    "disgust": "negative",
    "fear": "negative",
    "sad": "negative",
    "neutral": "neutral",
    "happy": "positive",
}

SCHEMES = {
    "emotion6": ["anger", "disgust", "fear", "happy", "neutral", "sad"],
    "valence3": ["negative", "neutral", "positive"],
}


def classes(scheme: str) -> list[str]:
    """Упорядоченный список классов схемы (порядок = порядок колонок вероятностей)."""
    if scheme not in SCHEMES:
        raise ValueError(f"Неизвестная схема меток: {scheme}. Есть: {list(SCHEMES)}")
    return SCHEMES[scheme]


def to_scheme(emotion: str, scheme: str) -> str:
    """Перевести эмоцию (anger, happy, ...) в метку выбранной схемы."""
    if emotion not in EMOTION_TO_VALENCE:
        raise ValueError(f"Неизвестная эмоция: {emotion}")
    if scheme == "emotion6":
        return emotion
    if scheme == "valence3":
        return EMOTION_TO_VALENCE[emotion]
    raise ValueError(f"Неизвестная схема меток: {scheme}")
