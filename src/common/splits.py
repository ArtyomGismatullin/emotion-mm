"""Единое разбиение по актёрам для ВСЕХ моделей проекта.

Один актёр целиком попадает только в train, val или test,
иначе модель «узнаёт» человека, а не эмоцию, и метрики завышены.

Файл разбиения генерируется один раз и коммитится в репозиторий:
  python -m src.common.splits --index data/crema_d_index.csv --out data/splits/crema_d_split.csv

Для финальных цифр есть ещё 5 фолдов по актёрам (колонка fold, 0..4).
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
FRACTIONS = (0.70, 0.15, 0.15)  # train / val / test по числу актёров
N_FOLDS = 5


def split_actors(actors, seed: int = SEED, fractions=FRACTIONS) -> dict:
    """Вернуть {actor: 'train'|'val'|'test'}. Детерминировано при одном seed."""
    actors = np.array(sorted(set(actors)))
    rng = np.random.default_rng(seed)
    rng.shuffle(actors)
    n = len(actors)
    n_train = int(round(fractions[0] * n))
    n_val = int(round(fractions[1] * n))
    out = {}
    for i, a in enumerate(actors):
        out[int(a)] = "train" if i < n_train else ("val" if i < n_train + n_val else "test")
    return out


def fold_actors(actors, seed: int = SEED, n_folds: int = N_FOLDS) -> dict:
    """Вернуть {actor: номер фолда}. Актёры распределены по фолдам поровну."""
    actors = np.array(sorted(set(actors)))
    rng = np.random.default_rng(seed + 1)
    rng.shuffle(actors)
    return {int(a): i % n_folds for i, a in enumerate(actors)}


def make_split(index: pd.DataFrame, seed: int = SEED) -> pd.DataFrame:
    split_map = split_actors(index["actor"], seed)
    fold_map = fold_actors(index["actor"], seed)
    out = index[["clip_id", "actor"]].copy()
    out["split"] = out["actor"].map(split_map)
    out["fold"] = out["actor"].map(fold_map)
    return out


def load_split(path="data/splits/crema_d_split.csv") -> pd.DataFrame:
    df = pd.read_csv(path)
    check_no_leakage(df)
    return df


def check_no_leakage(split: pd.DataFrame) -> None:
    """Упасть, если какой-то актёр оказался в нескольких частях."""
    per_actor = split.groupby("actor")["split"].nunique()
    bad = per_actor[per_actor > 1]
    if len(bad):
        raise AssertionError(f"Утечка: актёры в нескольких частях: {list(bad.index)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--index", default="data/crema_d_index.csv")
    ap.add_argument("--out", default="data/splits/crema_d_split.csv")
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()

    index = pd.read_csv(args.index)
    split = make_split(index, args.seed)
    check_no_leakage(split)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    split.to_csv(args.out, index=False)
    print(split.groupby("split")["actor"].nunique().rename("актёров").to_string())
    print(split["split"].value_counts().rename("клипов").to_string())
    print(f"Сохранено: {args.out}")


if __name__ == "__main__":
    main()
