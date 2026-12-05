"""Модель 2 (голос), шаг 1: признаки eGeMAPS -> data/features/audio_egemaps.csv

eGeMAPS v02 (openSMILE) — 88 интерпретируемых признаков на клип:
высота тона, громкость, джиттер/шиммер, спектральные характеристики, темп.

  pip install opensmile
  python -m src.audio.extract_egemaps
  python -m src.audio.extract_egemaps --limit 20   # быстрый пробный прогон
"""

import argparse
from pathlib import Path

import pandas as pd


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--index", default="data/crema_d_index.csv")
    ap.add_argument("--out", default="data/features/audio_egemaps.csv")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    import opensmile  # ленивый импорт, чтобы остальной код работал и без него

    smile = opensmile.Smile(
        feature_set=opensmile.FeatureSet.eGeMAPSv02,
        feature_level=opensmile.FeatureLevel.Functionals,
    )

    index = pd.read_csv(args.index, keep_default_na=False)
    index = index[index.audio_path != ""]
    if args.limit:
        index = index.head(args.limit)

    rows = []
    for i, row in enumerate(index.itertuples(), 1):
        try:
            feats = smile.process_file(row.audio_path).iloc[0].to_dict()
        except Exception as e:  # пустые или битые файлы пропускаем
            print(f"[{i}] {row.clip_id}: ошибка {e}")
            continue
        rows.append({"clip_id": row.clip_id, **feats})
        if i % 200 == 0:
            print(f"[{i}/{len(index)}] готово")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.out, index=False)
    print(f"Клипов: {len(rows)}. Сохранено: {args.out}")


if __name__ == "__main__":
    main()
