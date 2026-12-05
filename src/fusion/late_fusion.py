"""Позднее слияние: взвешенное среднее вероятностей двух моделей.

Вес w (доля лица) подбирается по macro-F1 на val, итог считается на test.
Плюс статистика: бутстреп-интервалы и тест Макнемара «слияние vs каждая модель».

  python -m src.fusion.late_fusion --labels valence3
  python -m src.fusion.late_fusion --a results/preds_face_valence3.csv --b results/preds_audio_valence3.csv
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.common.labels import classes
from src.common.metrics import bootstrap_ci, evaluate, mcnemar


def fuse(a: pd.DataFrame, b: pd.DataFrame, labels: list[str], w: float) -> pd.DataFrame:
    """Склеить предсказания по clip_id и усреднить вероятности: w*a + (1-w)*b."""
    pcols = [f"p_{c}" for c in labels]
    m = a.merge(b[["clip_id"] + pcols + ["y_pred"]], on="clip_id", suffixes=("_a", "_b"))
    if len(m) < len(a) or len(m) < len(b):
        print(f"Внимание: общих клипов {len(m)} (в A {len(a)}, в B {len(b)})")
    proba = w * m[[f"{p}_a" for p in pcols]].values + (1 - w) * m[[f"{p}_b" for p in pcols]].values
    m["y_pred"] = np.array(labels)[proba.argmax(axis=1)]
    for j, p in enumerate(pcols):
        m[p] = proba[:, j]
    return m


def run(path_a, path_b, scheme, out_dir="results", name="late") -> dict:
    labels = classes(scheme)
    a, b = pd.read_csv(path_a), pd.read_csv(path_b)

    val_a, val_b = a[a.split == "val"], b[b.split == "val"]
    grid = np.round(np.linspace(0, 1, 21), 2)
    scores = {}
    for w in grid:
        f = fuse(val_a, val_b, labels, w)
        scores[w] = evaluate(f.y_true, f.y_pred, labels)["macro_f1"]
    w_best = max(scores, key=scores.get)

    te_a, te_b = a[a.split == "test"], b[b.split == "test"]
    fused = fuse(te_a, te_b, labels, w_best)
    y = fused["y_true"].values
    res = {
        "weight_a": float(w_best),
        "test": {
            "A": evaluate(y, fused["y_pred_a"], labels),
            "B": evaluate(y, fused["y_pred_b"], labels),
            "fusion": evaluate(y, fused["y_pred"], labels),
        },
        "ci95_macro_f1": {
            "A": bootstrap_ci(y, fused["y_pred_a"], labels),
            "B": bootstrap_ci(y, fused["y_pred_b"], labels),
            "fusion": bootstrap_ci(y, fused["y_pred"], labels),
        },
        "mcnemar": {
            "fusion_vs_A": mcnemar(y, fused["y_pred"], fused["y_pred_a"]),
            "fusion_vs_B": mcnemar(y, fused["y_pred"], fused["y_pred_b"]),
        },
    }
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    fused.assign(split="test")[["clip_id", "actor", "split", "y_true", "y_pred"] + [f"p_{c}" for c in labels]] \
        .to_csv(Path(out_dir) / f"preds_{name}_{scheme}.csv", index=False)
    (Path(out_dir) / f"metrics_{name}_{scheme}.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labels", default="valence3", choices=["valence3", "emotion6"])
    ap.add_argument("--a", help="Предсказания модели A (по умолчанию лицо)")
    ap.add_argument("--b", help="Предсказания модели B (по умолчанию голос)")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    a = args.a or f"results/preds_face_{args.labels}.csv"
    b = args.b or f"results/preds_audio_{args.labels}.csv"
    print(json.dumps(run(a, b, args.labels, args.out), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
