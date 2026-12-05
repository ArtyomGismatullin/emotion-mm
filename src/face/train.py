"""Модель 1 (лицо), шаг 2: обучение на AU.

  python -m src.face.train --labels valence3
  python -m src.face.train --labels emotion6

Результат: results/preds_face_<labels>.csv и results/metrics_face_<labels>.json
"""

from src.common.train_tabular import cli

if __name__ == "__main__":
    cli(default_name="face", default_features="data/features/face_au.csv")
