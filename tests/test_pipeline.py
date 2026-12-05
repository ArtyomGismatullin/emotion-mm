"""Проверка каркаса без настоящих данных: фейковые имена файлов CREMA-D + синтетические признаки.

  python -m pytest -q
"""

import json

import numpy as np
import pandas as pd
import pytest

from src.common import crema_d, labels, splits
from src.common.metrics import mcnemar
from src.common.train_tabular import run as train_run
from src.common.train_tabular import run_cv
from src.face.extract_au import aggregate_au_frames
from src.fusion.late_fusion import run as late_run

EMO_CODES = ["ANG", "DIS", "FEA", "HAP", "NEU", "SAD"]


@pytest.fixture
def fake_crema(tmp_path):
    """30 актёров x 2 фразы x 6 эмоций, пустые файлы .wav и .flv."""
    (tmp_path / "AudioWAV").mkdir()
    (tmp_path / "VideoFlash").mkdir()
    for actor in range(1001, 1031):
        for sent in ("DFA", "IEO"):
            for emo in EMO_CODES:
                cid = f"{actor}_{sent}_{emo}_XX"
                (tmp_path / "AudioWAV" / f"{cid}.wav").touch()
                (tmp_path / "VideoFlash" / f"{cid}.flv").touch()
    (tmp_path / "AudioWAV" / "readme.txt").touch()  # посторонний файл
    return tmp_path


def test_parse_clip_id():
    r = crema_d.parse_clip_id("1001_DFA_ANG_XX")
    assert r == {"clip_id": "1001_DFA_ANG_XX", "actor": 1001, "sentence": "DFA", "emotion": "anger", "level": "XX"}
    with pytest.raises(ValueError):
        crema_d.parse_clip_id("1001_DFA_XYZ_XX")


def test_label_schemes():
    assert labels.to_scheme("happy", "valence3") == "positive"
    assert labels.to_scheme("sad", "valence3") == "negative"
    assert labels.to_scheme("neutral", "emotion6") == "neutral"
    assert set(labels.EMOTION_TO_VALENCE.values()) == set(labels.classes("valence3"))


def test_index_and_split(fake_crema):
    idx = crema_d.build_index(fake_crema)
    assert len(idx) == 30 * 2 * 6
    assert (idx.audio_path != "").all() and (idx.video_path != "").all()
    sp = splits.make_split(idx)
    splits.check_no_leakage(sp)
    per_split = sp.groupby("split").actor.nunique()
    assert per_split.sum() == 30 and set(per_split.index) == {"train", "val", "test"}
    assert sp.fold.nunique() == 5
    # детерминированность: тот же seed -> то же разбиение
    assert splits.make_split(idx).equals(sp)


def test_leakage_detected():
    bad = pd.DataFrame({"clip_id": ["a", "b"], "actor": [1, 1], "split": ["train", "test"]})
    with pytest.raises(AssertionError):
        splits.check_no_leakage(bad)


def test_aggregate_openface_columns():
    frames = pd.DataFrame({" success": [1, 1, 0], " AU12_r": [1.0, 3.0, 5.0], " AU12_c": [0, 1, 1]})
    f = aggregate_au_frames(frames)
    assert f["n_frames"] == 2 and f["AU12_mean"] == 2.0 and f["AU12_max"] == 3.0 and f["AU12_rate"] == 0.5


def _synthetic_features(idx, noise, seed, n=10):
    """Признаки, слабо связанные с эмоцией: у каждой модальности свой шум."""
    rng = np.random.default_rng(seed)
    emo = [labels.CREMA_EMOTIONS[c.split("_")[2]] for c in idx.clip_id]
    codes = np.array([labels.classes("emotion6").index(e) for e in emo])
    centers = rng.normal(size=(6, n))
    X = centers[codes] + rng.normal(scale=noise, size=(len(idx), n))
    df = pd.DataFrame(X, columns=[f"f{i}" for i in range(n)])
    df.insert(0, "clip_id", idx.clip_id.values)
    return df


@pytest.mark.parametrize("scheme", ["valence3", "emotion6"])
def test_end_to_end(fake_crema, tmp_path, scheme):
    idx = crema_d.build_index(fake_crema)
    split_csv = tmp_path / "split.csv"
    splits.make_split(idx).to_csv(split_csv, index=False)
    face_csv, audio_csv = tmp_path / "face.csv", tmp_path / "audio.csv"
    _synthetic_features(idx, 2.0, 1).to_csv(face_csv, index=False)
    _synthetic_features(idx, 2.0, 2).to_csv(audio_csv, index=False)
    out = tmp_path / "results"

    mf = train_run(face_csv, "face", scheme, split_csv, out)
    ma = train_run(audio_csv, "audio", scheme, split_csv, out)
    preds = pd.read_csv(out / f"preds_face_{scheme}.csv")
    assert list(preds.columns[5:]) == [f"p_{c}" for c in labels.classes(scheme)]
    assert np.allclose(preds.filter(regex="^p_").sum(axis=1), 1)
    assert set(preds.split) == {"val", "test"}

    res = late_run(out / f"preds_face_{scheme}.csv", out / f"preds_audio_{scheme}.csv", scheme, out)
    assert 0 <= res["weight_a"] <= 1
    # две независимые зашумлённые модальности: слияние не должно быть хуже худшей
    assert res["test"]["fusion"]["macro_f1"] >= min(mf["test"]["macro_f1"], ma["test"]["macro_f1"])
    json.loads((out / f"metrics_late_{scheme}.json").read_text())


def test_cross_validation(fake_crema, tmp_path):
    idx = crema_d.build_index(fake_crema)
    split_csv = tmp_path / "split.csv"
    splits.make_split(idx).to_csv(split_csv, index=False)
    feats = tmp_path / "f.csv"
    _synthetic_features(idx, 1.0, 3).to_csv(feats, index=False)
    out = tmp_path / "results"
    m = run_cv(feats, "audio", "emotion6", split_csv, out)
    assert m["n_folds"] == 5 and 0 <= m["cv"]["macro_f1"]["mean"] <= 1
    oof = pd.read_csv(out / "preds_audio_emotion6_cv.csv")
    assert len(oof) == len(idx) and oof.clip_id.is_unique  # каждый клип предсказан ровно один раз
    train_run(feats, "audio", "emotion6", split_csv, out)
    assert (out / "model_audio_emotion6.joblib").exists()


def test_mcnemar_identical():
    assert mcnemar([0, 1, 1], [0, 1, 0], [0, 1, 0])["p_value"] == 1.0
