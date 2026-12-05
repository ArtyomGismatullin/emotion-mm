"""Модель 2 (голос), шаг 2: обучение на eGeMAPS.

  python -m src.audio.train --labels valence3
  python -m src.audio.train --labels emotion6

Результат: results/preds_audio_<labels>.csv и results/metrics_audio_<labels>.json
Для wav2vec2/HuBERT: сохраните эмбеддинги в CSV (clip_id + колонки) и запустите
  python -m src.audio.train --features data/features/audio_wav2vec2.csv --name audio_w2v
"""

from src.common.train_tabular import cli

if __name__ == "__main__":
    cli(default_name="audio", default_features="data/features/audio_egemaps.csv")
