"""Общий тренер для табличных признаков (AU лица, eGeMAPS голоса и т.п.).

Вход:  CSV с колонкой clip_id и числовыми признаками (одна строка на клип).
Выход: results/preds_<name>_<labels>.csv — вероятности классов на val и test,
       results/metrics_<name>_<labels>.json — метрики.

Файл предсказаний — это «контракт» между ролями: объединение работает только с ним.
Колонки: clip_id, actor, split, y_true, y_pred, p_<класс> для каждого класса схемы.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.common.crema_d import parse_clip_id
from src.common.labels import classes, to_scheme
from src.common.metrics import evaluate
from src.common.splits import check_no_leakage, load_split


def make_model(C: float = 1.0):
    """Базовая модель. Меняйте на SVM / бустинг / MLP — интерфейс тот же."""
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(C=C, max_iter=2000, class_weight="balanced"),
    )


def prepare(features: pd.DataFrame, split: pd.DataFrame, scheme: str) -> pd.DataFrame:
    """Склеить признаки с разбиением и метками выбранной схемы."""
    df = features.merge(split[["clip_id", "split"]], on="clip_id", how="inner")
    meta = pd.DataFrame([parse_clip_id(c) for c in df["clip_id"]])
    df["actor"] = meta["actor"].values
    df["y"] = [to_scheme(e, scheme) for e in meta["emotion"]]
    check_no_leakage(df[["actor", "split"]])
    return df


def feature_columns(df: pd.DataFrame) -> list[str]:
    skip = {"clip_id", "split", "actor", "y"}
    return [c for c in df.columns if c not in skip and pd.api.types.is_numeric_dtype(df[c])]


def run(features_csv, name, scheme, split_csv="data/splits/crema_d_split.csv", out_dir="results", C=1.0) -> dict:
    labels = classes(scheme)
    df = prepare(pd.read_csv(features_csv), load_split(split_csv), scheme)
    cols = feature_columns(df)
    df[cols] = df[cols].replace([np.inf, -np.inf], np.nan)
    train = df[df.split == "train"]
    df[cols] = df[cols].fillna(train[cols].median())  # пропуски — медианой train
    train = df[df.split == "train"]

    model = make_model(C)
    model.fit(train[cols], train["y"])

    out = []
    metrics = {"name": name, "labels": scheme, "n_features": len(cols)}
    for part in ("val", "test"):
        d = df[df.split == part]
        if d.empty:
            continue
        proba = model.predict_proba(d[cols])
        proba_df = pd.DataFrame(proba, columns=model.classes_)[labels]  # фиксированный порядок классов
        pred = proba_df.idxmax(axis=1).values
        metrics[part] = evaluate(d["y"].values, pred, labels)
        res = pd.DataFrame({"clip_id": d["clip_id"].values, "actor": d["actor"].values,
                            "split": part, "y_true": d["y"].values, "y_pred": pred})
        for c in labels:
            res[f"p_{c}"] = proba_df[c].values
        out.append(res)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.concat(out).to_csv(out_dir / f"preds_{name}_{scheme}.csv", index=False)
    (out_dir / f"metrics_{name}_{scheme}.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False))
    return metrics


def cli(default_name: str, default_features: str):
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default=default_features)
    ap.add_argument("--name", default=default_name)
    ap.add_argument("--labels", default="valence3", choices=["valence3", "emotion6"])
    ap.add_argument("--split", default="data/splits/crema_d_split.csv")
    ap.add_argument("--out", default="results")
    ap.add_argument("--C", type=float, default=1.0)
    a = ap.parse_args()
    m = run(a.features, a.name, a.labels, a.split, a.out, a.C)
    print(json.dumps(m, indent=2, ensure_ascii=False))
