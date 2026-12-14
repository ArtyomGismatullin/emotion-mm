"""Новизна: нормализация признаков по актёру (учёт того, что все люди разные).

У каждого человека свой «обычный» вид и голос: кто-то всегда говорит громко, у кого-то
всегда приподняты брови. Модель может принять эту особенность за эмоцию. Поэтому считаем
«норму» каждого человека и смотрим не на сами признаки, а на отклонение от неё.
Идея — из Baltrušaitis et al., FG 2015 (там вычитание профиля человека улучшило детекцию AU).

Сравниваем три варианта на одних и тех же клипах:
  none    — без нормализации (как в основной части);
  actor_z — у каждого актёра вычитаем среднее и делим на разброс по всем его клипам.
            Метки эмоций не нужны: достаточно иметь несколько записей человека;
  neutral — вычитаем среднее по нескольким спокойным (нейтральным) клипам человека,
            как при «калибровке»: человека просят сначала сказать пару фраз спокойно.

Калибровочные клипы (нейтральные клипы фраз CALIB_SENTENCES) убраны из обучения
и проверки во ВСЕХ вариантах, чтобы цифры были сравнимы и ничего не подсматривалось.

  python -m src.experiments.actor_norm --labels emotion6

Результат: results/actor_norm_<labels>.json и таблица в консоли.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.common.crema_d import parse_clip_id
from src.common.labels import classes
from src.common.metrics import bootstrap_ci, evaluate, mcnemar
from src.common.train_tabular import feature_columns, fit_predict, prepare
from src.common.splits import load_split
from src.fusion.late_fusion import fuse

CALIB_SENTENCES = ("DFA", "IEO", "IOM")  # 3 из 12 фраз CREMA-D
MODES = ("none", "actor_z", "neutral")


def load_features(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    cols = [c for c in df.columns if c != "clip_id" and pd.api.types.is_numeric_dtype(df[c])]
    df[cols] = df[cols].replace([np.inf, -np.inf], np.nan)
    meta = pd.DataFrame([parse_clip_id(c) for c in df["clip_id"]])
    df["_actor"], df["_emotion"], df["_sentence"] = meta["actor"].values, meta["emotion"].values, meta["sentence"].values
    df["_calib"] = (df["_emotion"] == "neutral") & df["_sentence"].isin(CALIB_SENTENCES)
    return df, cols


def normalize(df: pd.DataFrame, cols: list[str], mode: str) -> pd.DataFrame:
    """Вернуть копию признаков с нормализацией по актёру (без калибровочных клипов)."""
    out = df.copy()
    if mode == "actor_z":
        g = df.groupby("_actor")[cols]
        mean, std = g.transform("mean"), g.transform("std").replace(0, np.nan)
        out[cols] = (df[cols] - mean) / std
    elif mode == "neutral":
        base = df[df["_calib"]].groupby("_actor")[cols].mean()
        out[cols] = df[cols] - base.loc[df["_actor"]].values
    return out[~out["_calib"]][["clip_id"] + cols]


def predictions(features: pd.DataFrame, split: pd.DataFrame, scheme: str):
    """Обучить на train, вернуть предсказания для val/test и для 5 фолдов."""
    labels = classes(scheme)
    df = prepare(features, split, scheme)
    cols = feature_columns(df)
    parts = {p: df[df.split == p] for p in ("val", "test")}
    _, _, preds = fit_predict(df[df.split == "train"], parts, cols, labels)
    cv = []
    for k in sorted(df["fold"].unique()):
        _, _, p = fit_predict(df[df.fold != k], {"cv": df[df.fold == k]}, cols, labels)
        cv.append(evaluate(p["cv"].y_true.values, p["cv"].y_pred.values, labels)["macro_f1"])
    return preds, np.array(cv)


def late(face_preds: dict, audio_preds: dict, labels: list[str]) -> pd.DataFrame:
    """Позднее слияние: вес лица подбираем на val, применяем на test."""
    grid = np.round(np.linspace(0, 1, 21), 2)
    val = {w: evaluate(*(lambda f: (f.y_true, f.y_pred))(fuse(face_preds["val"], audio_preds["val"], labels, w)),
                       labels)["macro_f1"] for w in grid}
    return fuse(face_preds["test"], audio_preds["test"], labels, max(val, key=val.get))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labels", default="emotion6", choices=["valence3", "emotion6"])
    ap.add_argument("--face", default="data/features/face_au.csv")
    ap.add_argument("--audio", default="data/features/audio_egemaps.csv")
    ap.add_argument("--split", default="data/splits/crema_d_split.csv")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    labels, split = classes(args.labels), load_split(args.split)

    face, fcols = load_features(args.face)
    audio, acols = load_features(args.audio)
    print(f"Калибровочных клипов убрано: {int(face['_calib'].sum())} (лицо), {int(audio['_calib'].sum())} (голос)")

    test_pred, summary = {}, {}
    for mode in MODES:
        f = normalize(face, fcols, mode)
        a = normalize(audio, acols, mode)
        both = f.add_prefix("face_").rename(columns={"face_clip_id": "clip_id"}).merge(
            a.add_prefix("audio_").rename(columns={"audio_clip_id": "clip_id"}), on="clip_id")
        fp, fcv = predictions(f, split, args.labels)
        ap_, acv = predictions(a, split, args.labels)
        ep, ecv = predictions(both, split, args.labels)
        lt = late(fp, ap_, labels)
        test_pred[mode] = {"face": fp["test"], "audio": ap_["test"], "early": ep["test"], "late": lt}
        summary[mode] = {
            "cv_macro_f1": {k: {"mean": float(v.mean()), "std": float(v.std(ddof=1))}
                            for k, v in (("face", fcv), ("audio", acv), ("early", ecv))},
            "test_macro_f1": {k: evaluate(d.y_true, d.y_pred, labels)["macro_f1"] for k, d in test_pred[mode].items()},
        }

    # Значимость: каждая нормализация против варианта без неё, на одних и тех же тестовых клипах.
    tests = {}
    for mode in ("actor_z", "neutral"):
        tests[mode] = {}
        for k in ("face", "audio", "early", "late"):
            base = test_pred["none"][k].set_index("clip_id")
            new = test_pred[mode][k].set_index("clip_id").loc[base.index]
            tests[mode][k] = {"mcnemar": mcnemar(base.y_true.values, new.y_pred.values, base.y_pred.values),
                              "ci95": bootstrap_ci(new.y_true.values, new.y_pred.values, labels)}

    res = {"labels": args.labels, "calib_sentences": CALIB_SENTENCES, "modes": summary, "vs_none": tests}
    Path(args.out).mkdir(parents=True, exist_ok=True)
    Path(args.out, f"actor_norm_{args.labels}.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))

    print(f"\nmacro-F1, {args.labels}. CV = 5 фолдов по актёрам (среднее ± std), test = 13 актёров")
    print(f"{'вариант':<9} {'лицо CV':>13} {'голос CV':>13} {'раннее CV':>13} | {'лицо':>5} {'голос':>5} {'раннее':>6} {'позднее':>7}")
    for mode in MODES:
        s = summary[mode]
        cv = " ".join(f"{s['cv_macro_f1'][k]['mean']:.3f}±{s['cv_macro_f1'][k]['std']:.3f}" for k in ("face", "audio", "early"))
        t = s["test_macro_f1"]
        print(f"{mode:<9} {cv} | {t['face']:.3f} {t['audio']:.3f} {t['early']:.3f}  {t['late']:.3f}")
    for mode in ("actor_z", "neutral"):
        print(f"p (Макнемар, {mode} против none): " +
              ", ".join(f"{k} {v['mcnemar']['p_value']:.3g}" for k, v in tests[mode].items()))


if __name__ == "__main__":
    main()
