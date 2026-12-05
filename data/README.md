# Данные

В git хранится только `splits/crema_d_split.csv`. Сами датасеты и признаки — локально у каждого.

## CREMA-D

Репозиторий: https://github.com/CheyneyComputerScience/CREMA-D
Файлы лежат в Git LFS, поэтому нужен `git lfs`:

```bash
git lfs install
git clone https://github.com/CheyneyComputerScience/CREMA-D.git data/raw/CREMA-D
```

Нужны папки `AudioWAV/` (голос) и `VideoFlash/` (видео, .flv). Если качать всё долго, можно
забрать только нужное: `git lfs pull --include "AudioWAV/*"`.

Имя клипа: `1001_DFA_ANG_XX` = актёр, фраза, эмоция, уровень интенсивности.

## RAVDESS

https://zenodo.org/record/1188976 — для проверки на чужом датасете (этап слияния).
Парсер имён RAVDESS пока не написан.

## Признаки

`features/face_au.csv`, `features/audio_egemaps.csv` — одна строка на клип, колонка `clip_id` обязательна.
