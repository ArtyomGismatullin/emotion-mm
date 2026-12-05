"""Индекс датасета CREMA-D: одна строка на клип.

Имя файла CREMA-D: <актёр>_<фраза>_<эмоция>_<уровень>, например 1001_DFA_ANG_XX.
  актёр   — 1001..1091
  фраза   — 3-буквенный код одного из 12 предложений
  эмоция  — ANG / DIS / FEA / HAP / NEU / SAD
  уровень — LO / MD / HI / XX (XX = не указан)

Запуск:
  python -m src.common.crema_d --root data/raw/CREMA-D --out data/crema_d_index.csv
"""

import argparse
import re
from pathlib import Path

import pandas as pd

from src.common.labels import CREMA_EMOTIONS

FILENAME_RE = re.compile(r"^(?P<actor>\d{4})_(?P<sentence>[A-Z]{3})_(?P<emo>[A-Z]{3})_(?P<level>[A-Z]{2})$")
AUDIO_EXT = {".wav"}
VIDEO_EXT = {".flv", ".mp4"}


def parse_clip_id(clip_id: str) -> dict:
    """Разобрать имя клипа (без расширения) в поля."""
    m = FILENAME_RE.match(clip_id)
    if not m:
        raise ValueError(f"Имя не похоже на клип CREMA-D: {clip_id}")
    emo_code = m.group("emo")
    if emo_code not in CREMA_EMOTIONS:
        raise ValueError(f"Неизвестный код эмоции {emo_code} в {clip_id}")
    return {
        "clip_id": clip_id,
        "actor": int(m.group("actor")),
        "sentence": m.group("sentence"),
        "emotion": CREMA_EMOTIONS[emo_code],
        "level": m.group("level"),
    }


def build_index(root: Path) -> pd.DataFrame:
    """Найти все аудио- и видеофайлы под root и собрать таблицу клипов.

    Клип попадает в индекс, если найден хотя бы один из файлов;
    колонки audio_path / video_path пустые, если файла нет.
    """
    audio, video = {}, {}
    for p in Path(root).rglob("*"):
        if not p.is_file():
            continue
        ext = p.suffix.lower()
        if ext in AUDIO_EXT:
            audio[p.stem] = str(p)
        elif ext in VIDEO_EXT:
            video.setdefault(p.stem, str(p))  # если есть и flv, и mp4 — берём первый найденный

    rows = []
    for clip_id in sorted(set(audio) | set(video)):
        try:
            row = parse_clip_id(clip_id)
        except ValueError:
            continue  # посторонние файлы пропускаем
        row["audio_path"] = audio.get(clip_id, "")
        row["video_path"] = video.get(clip_id, "")
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, help="Папка с распакованным CREMA-D")
    ap.add_argument("--out", default="data/crema_d_index.csv")
    args = ap.parse_args()

    df = build_index(Path(args.root))
    if df.empty:
        raise SystemExit(f"В {args.root} не найдено ни одного клипа CREMA-D")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    both = ((df.audio_path != "") & (df.video_path != "")).sum()
    print(f"Клипов: {len(df)}, актёров: {df.actor.nunique()}, с аудио и видео: {both}")
    print(df.emotion.value_counts().to_string())
    print(f"Сохранено: {args.out}")


if __name__ == "__main__":
    main()
