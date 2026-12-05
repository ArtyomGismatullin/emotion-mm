"""Раннее слияние: склеиваем признаки лица и голоса в один вектор и обучаем одну модель.

  python -m src.fusion.early_fusion --labels valence3

Результат: data/features/early_concat.csv, results/preds_early_<labels>.csv
"""

import argparse
import json

import pandas as pd

from src.common.train_tabular import run


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--face", default="data/features/face_au.csv")
    ap.add_argument("--audio", default="data/features/audio_egemaps.csv")
    ap.add_argument("--labels", default="valence3", choices=["valence3", "emotion6"])
    ap.add_argument("--out-features", default="data/features/early_concat.csv")
    args = ap.parse_args()

    face = pd.read_csv(args.face).add_prefix("face_").rename(columns={"face_clip_id": "clip_id"})
    audio = pd.read_csv(args.audio).add_prefix("audio_").rename(columns={"audio_clip_id": "clip_id"})
    both = face.merge(audio, on="clip_id", how="inner")
    both.to_csv(args.out_features, index=False)
    print(f"Клипов с обеими модальностями: {len(both)}")
    print(json.dumps(run(args.out_features, "early", args.labels), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
