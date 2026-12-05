# Обзор статей (9 из ~20)

Полная таблица с пустыми строками для остальных статей — в общем документе команды:
https://claude.ai/artifact/QhgrXjD2sWRic4TSFW4dvG

PDF статей 1–7 лежат у команды. Их можно положить в `docs/papers/` (папка в .gitignore,
в репозиторий не попадает).

| № | Статья | Год, площадка | Суть | Результат | Что берём / ограничения |
| --- | --- | --- | --- | --- | --- |
| 1 | Sagonas et al., 300 Faces in-the-Wild Challenge | 2013, ICCV Workshops | Конкурс по поиску 68 точек лица, единая разметка LFPW/HELEN/AFW, тест 600 фото | Лучшие — каскадная регрессия и CNN | Разные разметки и протоколы мешают сравнению → аргумент за единый протокол |
| 2 | Sagonas et al., 300-W: database and results | 2016, Image and Vision Computing | Полуавтоматическая разметка (AOM), два тура конкурса | Разметка 1393 из 1450 фото за 1671 мин вместо 7250 | Точки контура лица ненадёжны, внутренние 51 стабильнее |
| 3 | Baltrušaitis et al., Constrained Local Neural Fields | 2013, ICCV Workshops | Детектор точек: LNF patch expert + NU-RLMS | Лучше CLM, SDM, DRMF на in-the-wild | Ядро OpenFace; для нас — как устроен инструмент |
| 4 | Baltrušaitis, Mahmoud, Robinson, Cross-dataset learning and person-specific normalisation for AU detection | 2015, FG (FERA) | HOG + геометрия → линейные SVM/SVR; вычитание медианы признаков человека | Нормализация: средний F1 0,33 → 0,46 на части AU; обучение на нескольких датасетах обобщается лучше | Идея для новизны; не работает, если нейтральных кадров мало (BP4D) |
| 5 | Wood et al., SynthesEyes | 2015, ICCV | Синтетические изображения глаз для разметки и взгляда | Ошибка взгляда 11,12° при дообучении | Для эмоций почти не нужна |
| 6 | Baltrušaitis et al., OpenFace 2.0 | 2018, FG | Тулкит: точки (CE-CLM), поза, взгляд, 17 AU (SVR на HOG) | Корреляция AU на DISFA 0,59; 30–40 кадр/с на CPU | Наш инструмент для AU; слабее на профилях |
| 7 | Ahmed, Al Aghbari, Girija, Systematic survey on multimodal emotion recognition | 2023, Intelligent Systems with Applications | Обзор: датасеты, ML/DL-классификаторы, виды слияния | Attention-слияние названо наиболее эффективным | Каркас раздела про слияние и ограничения |
| 8 | Luna-Jiménez et al., Aural transformers and action units on RAVDESS (doi:10.3390/app12010327) | 2022, Applied Sciences | wav2vec2 + AU из OpenFace, позднее слияние | 86,7% accuracy, 8 эмоций | Ближайшая работа → базовый результат |
| 9 | Hu et al., OpenFace 3.0 (arXiv:2506.02891) | 2025, arXiv | Одна многозадачная модель на PyTorch: точки, AU, взгляд, эмоции | Точнее и быстрее OpenFace 2.0 | Альтернатива для извлечения AU (ставится через pip) |

Где искать остальные: Google Scholar, arXiv, конференции CORE A/B (ICASSP, Interspeech,
ACII, FG, ACM MM). Темы: распознавание эмоций по речи, аудио+видео на CREMA-D/RAVDESS,
способы слияния модальностей.
