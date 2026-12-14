"""Сравнение Qwen2.5-Omni (zero-shot) с нашими моделями на одних и тех же тестовых клипах.

  python -m src.qwen.compare

Берёт results/preds_qwen_<режим>_emotion6.csv (после src.qwen.zero_shot) и наши
results/preds_<имя>_emotion6.csv, оставляет общие клипы и считает macro-F1, интервалы
и тест Макнемара. Итог — results/qwen_compare_emotion6.json и таблица в консоли.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, cross_val_predict

from src.common.labels import classes
from src.common.metrics import bootstrap_ci, evaluate, mcnemar

LABELS = classes("emotion6")
OURS = {"audio": "Наш голос (eGeMAPS)", "face": "Наше лицо (AU)", "early": "Наше слияние (раннее)"}
QWEN = {"audio": "Qwen, только звук", "video": "Qwen, только видео", "av": "Qwen, видео + звук"}


def main(res_dir="results"):
    res = Path(res_dir)
    preds = {}
    for k, name in OURS.items():
        d = pd.read_csv(res / f"preds_{k}_emotion6.csv")
        preds[name] = d[d.split == "test"].set_index("clip_id")
    for k, name in QWEN.items():
        p = res / f"preds_qwen_{k}_emotion6.csv"
        if p.exists():
            preds[name] = pd.read_csv(p).set_index("clip_id")
    # Qwen без дообучения почти всегда отвечает «neutral». Проверяем, есть ли в его вероятностях
    # информация об эмоции: простая поправка (логрегрессия по 6 вероятностям), обученная на
    # других тестовых актёрах (по одному актёру на проверку). Это проба, а не полноценное обучение.
    for k in list(QWEN):
        name = QWEN[k]
        if name not in preds:
            continue
        d = preds[name]
        X = np.log(d.filter(regex="^p_").values + 1e-9)
        cal = cross_val_predict(LogisticRegression(max_iter=2000, class_weight="balanced"), X, d["y_true"],
                                groups=d["actor"], cv=GroupKFold(d["actor"].nunique()))
        preds[name + " + поправка"] = d.assign(y_pred=cal)
    common = sorted(set.intersection(*(set(d.index) for d in preds.values())))
    preds = {n: d.loc[common] for n, d in preds.items()}
    y = preds[OURS["early"]]["y_true"].values

    out = {"n_clips": len(common), "models": {}}
    for n, d in preds.items():
        m = evaluate(y, d["y_pred"].values, LABELS)
        m["ci95_macro_f1"] = bootstrap_ci(y, d["y_pred"].values, LABELS)
        m["pred_share"] = d["y_pred"].value_counts(normalize=True).round(3).to_dict()
        out["models"][n] = m
    best_qwen = max((n for n in preds if n.startswith("Qwen")), key=lambda n: out["models"][n]["macro_f1"])
    out["mcnemar_ours_early_vs_best_qwen"] = {
        "qwen": best_qwen,
        **mcnemar(y, preds[OURS["early"]]["y_pred"].values, preds[best_qwen]["y_pred"].values)}
    (res / "qwen_compare_emotion6.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))

    print(f"Общих тестовых клипов: {len(common)}\n")
    for n, m in out["models"].items():
        ci = m["ci95_macro_f1"]
        print(f"{n:<34} macro-F1 {m['macro_f1']:.3f} [{ci['low']:.2f}–{ci['high']:.2f}]  accuracy {m['accuracy']:.3f}")
    t = out["mcnemar_ours_early_vs_best_qwen"]
    print(f"\nНаше слияние против «{t['qwen']}»: p = {t['p_value']:.3g}")
    for n in preds:
        if n.startswith("Qwen"):
            print(f"{n}: доли ответов {out['models'][n]['pred_share']}")


if __name__ == "__main__":
    main()
