"""Общий тренер для табличных признаков (AU лица, eGeMAPS голоса и т.п.).

Вход:  CSV с колонкой clip_id и числовыми признаками (одна строка на клип).
Выход: results/preds_<name>_<labels>.csv — вероятности классов на val и test,
       results/metrics_<name>_<labels>.json — метрики,
       results/model_<name>_<labels>.joblib — обученная модель (нужна для демо).
С флагом --cv дополнительно: 5 фолдов по актёрам (колонка fold в файле разбиения) →
       results/metrics_<name>_<labels>_cv.json (среднее ± std по фолдам)
       и results/preds_<name>_<labels>_cv.csv (каждый клип предсказан моделью,
       которая не видела его актёра; split = "cv").

Файл предсказаний — это «контракт» между ролями: объединение работает только с ним.
Колонки: clip_id, actor, split, y_true, y_pred, p_<класс> для каждого класса схемы.
"""

import argparse
import json
from pathlib import Path

import joblib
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
    keep = ["clip_id", "split"] + (["fold"] if "fold" in split.columns else [])
    df = features.merge(split[keep], on="clip_id", how="inner")
    meta = pd.DataFrame([parse_clip_id(c) for c in df["clip_id"]])
    df["actor"] = meta["actor"].values
    df["y"] = [to_scheme(e, scheme) for e in meta["emotion"]]
    check_no_leakage(df[["actor", "split"]])
    return df


def feature_columns(df: pd.DataFrame) -> list[str]:
    skip = {"clip_id", "split", "fold", "actor", "y"}
    return [c for c in df.columns if c not in skip and pd.api.types.is_numeric_dtype(df[c])]


def fit_predict(train: pd.DataFrame, parts: dict, cols: list[str], labels: list[str], C: float = 1.0):
    """Обучить модель на train и предсказать для каждой части из parts.

    Пропуски заполняются медианой train (чтобы ничего не подсматривать в проверочных данных).
    Возвращает (модель, медианы, {имя части: таблица предсказаний в формате контракта}).
    """
    med = train[cols].median()
    model = make_model(C)
    model.fit(train[cols].fillna(med), train["y"])
    out = {}
    for part, d in parts.items():
        if d.empty:
            continue
        proba = model.predict_proba(d[cols].fillna(med))
        proba_df = pd.DataFrame(proba, columns=model.classes_)[labels]  # фиксированный порядок классов
        res = pd.DataFrame({"clip_id": d["clip_id"].values, "actor": d["actor"].values,
                            "split": part, "y_true": d["y"].values,
                            "y_pred": proba_df.idxmax(axis=1).values})
        for c in labels:
            res[f"p_{c}"] = proba_df[c].values
        out[part] = res
    return model, med, out


def load_data(features_csv, scheme, split_csv):
    df = prepare(pd.read_csv(features_csv), load_split(split_csv), scheme)
    cols = feature_columns(df)
    df[cols] = df[cols].replace([np.inf, -np.inf], np.nan)
    return df, cols


def run(features_csv, name, scheme, split_csv="data/splits/crema_d_split.csv", out_dir="results", C=1.0) -> dict:
    labels = classes(scheme)
    df, cols = load_data(features_csv, scheme, split_csv)
    parts = {p: df[df.split == p] for p in ("val", "test")}
    model, med, preds = fit_predict(df[df.split == "train"], parts, cols, labels, C)

    metrics = {"name": name, "labels": scheme, "n_features": len(cols)}
    for part, res in preds.items():
        metrics[part] = evaluate(res["y_true"].values, res["y_pred"].values, labels)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.concat(preds.values()).to_csv(out_dir / f"preds_{name}_{scheme}.csv", index=False)
    (out_dir / f"metrics_{name}_{scheme}.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False))
    joblib.dump({"model": model, "columns": cols, "medians": med, "labels": labels},
                out_dir / f"model_{name}_{scheme}.joblib")
    return metrics


def run_cv(features_csv, name, scheme, split_csv="data/splits/crema_d_split.csv", out_dir="results", C=1.0) -> dict:
    """Кросс-валидация по 5 фолдам актёров: каждый фолд по очереди — проверочный."""
    labels = classes(scheme)
    df, cols = load_data(features_csv, scheme, split_csv)
    if "fold" not in df.columns:
        raise SystemExit("В файле разбиения нет колонки fold")
    per_fold, oof = [], []
    for k in sorted(df["fold"].unique()):
        _, _, preds = fit_predict(df[df.fold != k], {"cv": df[df.fold == k]}, cols, labels, C)
        res = preds["cv"]
        m = evaluate(res["y_true"].values, res["y_pred"].values, labels)
        per_fold.append({"fold": int(k), **m})
        oof.append(res)

    summary = {}
    for key in ("macro_f1", "uar", "accuracy"):
        vals = np.array([f[key] for f in per_fold])
        summary[key] = {"mean": float(vals.mean()), "std": float(vals.std(ddof=1))}
    metrics = {"name": name, "labels": scheme, "n_features": len(cols), "n_folds": len(per_fold),
               "cv": summary, "folds": per_fold}

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.concat(oof).to_csv(out_dir / f"preds_{name}_{scheme}_cv.csv", index=False)
    (out_dir / f"metrics_{name}_{scheme}_cv.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False))
    return metrics


def cli(default_name: str, default_features: str):
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default=default_features)
    ap.add_argument("--name", default=default_name)
    ap.add_argument("--labels", default="valence3", choices=["valence3", "emotion6"])
    ap.add_argument("--split", default="data/splits/crema_d_split.csv")
    ap.add_argument("--out", default="results")
    ap.add_argument("--C", type=float, default=1.0)
    ap.add_argument("--cv", action="store_true", help="Дополнительно 5-фолдовая проверка по актёрам")
    a = ap.parse_args()
    m = run(a.features, a.name, a.labels, a.split, a.out, a.C)
    print(json.dumps(m, indent=2, ensure_ascii=False))
    if a.cv:
        m = run_cv(a.features, a.name, a.labels, a.split, a.out, a.C)
        print(json.dumps({"cv": m["cv"]}, indent=2, ensure_ascii=False))
