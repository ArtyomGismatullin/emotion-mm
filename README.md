# Мультимодальное распознавание эмоций: FACS + голос

Модель по лицу (Action Units, FACS) + модель по голосу (eGeMAPS / wav2vec2) + их объединение.
Датасет — CREMA-D (7442 клипа, 91 актёр, 6 эмоций), проверка переносимости — RAVDESS.

## Главные правила

1. **Одно разбиение для всех.** `data/splits/crema_d_split.csv` уже лежит в репозитории
   (64 / 14 / 13 актёров в train / val / test, seed 42, плюс 5 фолдов в колонке `fold`).
   Не пересоздавайте его и не делите данные сами.
2. **Одни метки для всех.** Схема задаётся флагом `--labels`:
   `valence3` (negative / neutral / positive) или `emotion6`. Сопоставление — в `src/common/labels.py`.
3. **Общий формат предсказаний.** Каждая модель сохраняет `results/preds_<имя>_<labels>.csv`:
   `clip_id, actor, split, y_true, y_pred, p_<класс>...`. Объединение работает только с этими файлами.

## Структура

```
src/common/   метки, индекс CREMA-D, разбиение, метрики, общий тренер
src/face/     роль 1: извлечение AU (OpenFace / Py-Feat) и модель по лицу
src/audio/    роль 2: признаки eGeMAPS и модель по голосу
src/fusion/   роль 4: позднее и раннее слияние, статистика
src/demo/     роль 4: MVP на Gradio (заготовка)
tests/        проверка каркаса на синтетических данных
data/         датасеты и признаки (в git только splits/)
results/      предсказания и метрики
```

## Быстрый старт

```bash
pip install -r requirements.txt

# 1. Скачать CREMA-D (см. data/README.md) и построить индекс клипов
python -m src.common.crema_d --root data/raw/CREMA-D

# 2. Признаки
python -m src.audio.extract_egemaps                        # голос, ~10–20 мин
python -m src.face.extract_au --backend openface \
       --openface-bin C:/tools/OpenFace_2.2.0_win_x64/FeatureExtraction.exe \
       --openface-model model/main_clnf_general.txt        # лицо, ~2 с на клип (~4 ч на всё); можно прервать и продолжить

# 3. Одномодальные модели
python -m src.audio.train --labels valence3 --cv   # --cv: ещё и 5 фолдов по актёрам
python -m src.face.train  --labels valence3 --cv

# 4. Объединение
python -m src.fusion.late_fusion  --labels valence3
python -m src.fusion.early_fusion --labels valence3

# Проверка, что ничего не сломали
python -m pytest -q
```

Для пробного прогона у экстракторов есть `--limit 20`.

**Windows:** openSMILE падает (`UnicodeEncodeError: 'ascii'`), если в пути к Python-окружению
есть кириллица (например, «Рабочий стол»). Создайте окружение по латинскому пути
(`python -m venv C:\venvs\emotion-mm`) и держите датасет тоже по латинскому пути вне OneDrive;
путь к нему передаётся через `--root`.

## Метрики

Основная — macro-F1, дополнительно UAR и accuracy. Слияние сравнивается с каждой моделью
тестом Макнемара, у всех метрик есть бутстреп-интервалы 95% (`results/metrics_late_*.json`).
Для итоговых цифр — 5 фолдов по актёрам (`--cv`): среднее ± std в `results/metrics_<имя>_<labels>_cv.json`.

## Текущие результаты (голос, eGeMAPS + логистическая регрессия)

| Метки | macro-F1, 5 фолдов | macro-F1, test | Accuracy, test |
| --- | --- | --- | --- |
| valence3 | 0,550 ± 0,022 | 0,58 [0,55–0,61] | 62% |
| emotion6 | 0,509 ± 0,026 | 0,53 [0,50–0,56] | 53% |

## Как добавить свою модель

Признаки → CSV с колонкой `clip_id` и числовыми колонками → `src.common.train_tabular.run(...)`.
Чтобы заменить классификатор, поменяйте `make_model()` в `src/common/train_tabular.py`.
