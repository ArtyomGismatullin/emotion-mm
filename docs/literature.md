# Обзор статей (20 из 20)

Та же таблица с колонками «задача / данные / метод» — в общем документе команды:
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
| 10 | [Cao et al., CREMA-D](https://pmc.ncbi.nlm.nih.gov/articles/PMC4313618/) | 2014, IEEE Trans. Affective Computing | Аудиовизуальный корпус: 91 актёр, 7442 клипа, 6 эмоций, краудсорсинговая разметка | Люди угадывают эмоцию: голос 40,9%, лицо 58,2%, вместе 63,6% | Наш датасет; точность людей — ориентир. Эмоции сыграны |
| 11 | [Livingstone, Russo, RAVDESS](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0196391) | 2018, PLoS ONE | 24 актёра, 7356 файлов, 8 эмоций в речи | Люди: АВ 0,81, видео 0,75, аудио 0,60 | Проверка переносимости; мало дикторов, 2 фразы |
| 12 | [Eyben et al., GeMAPS](https://doi.org/10.1109/TAFFC.2015.2457417) | 2016, IEEE Trans. Affective Computing | Минимальный теоретически обоснованный набор признаков голоса (openSMILE) | Конкурентоспособен для своего размера (цифры не проверены) | Обоснование eGeMAPS; слабее SSL-эмбеддингов |
| 13 | [Ekman, Friesen, FACS](https://doi.org/10.1037/t27734-000) | 1978, руководство | Кодирование мимики через единицы действия (AU) | Основа AU в OpenFace | Теоретическая база признаков лица |
| 14 | [Baevski et al., wav2vec 2.0](https://proceedings.neurips.cc/paper/2020/hash/92d1e1eb1cd6f9fba3227870bb6d7f07-Abstract.html) | 2020, NeurIPS | Самообучаемые представления речи: маскирование + контрастивное обучение | WER 1,8/3,3% (LibriSpeech) | Основа второй аудиомодели; обучен для ASR |
| 15 | [Pepino et al., SER с wav2vec 2.0](https://www.isca-archive.org/interspeech_2021/pepino21_interspeech.html) | 2021, Interspeech | Слои wav2vec2 + неглубокая сеть, IEMOCAP и RAVDESS | RAVDESS: recall 84,3% против 57,0% у eGeMAPS | Ориентир для голоса; тест на 2–3 актёрах |
| 16 | [Baltrušaitis et al., Multimodal ML survey](https://doi.org/10.1109/TPAMI.2018.2798607) | 2019, IEEE TPAMI | Таксономия мультимодального ML | Классификация шире «раннее/позднее слияние» | Терминология слияний; до трансформеров |
| 17 | [Tsai et al., MulT](https://aclanthology.org/P19-1656/) | 2019, ACL | Кросс-модальное внимание для невыровненных модальностей | IEMOCAP F1: радость 81,9, грусть 74,1 | Образец attention-слияния; тяжёлый, нужен текст |
| 18 | [Goncalves, Busso, Robust AV emotion recognition](https://doi.org/10.1109/TAFFC.2022.3216993) | 2022, IEEE Trans. Affective Computing | Трансформер на VGG-Face + openSMILE, CREMA-D и MSP-IMPROV | CREMA-D macro-F1: АВ 0,772, лицо 0,615, голос 0,592 | Ориентир на CREMA-D с нашей метрикой; другое разбиение |
| 19 | [Dietterich, Statistical tests for classifiers](https://doi.org/10.1162/089976698300017197) | 1998, Neural Computation | Сравнение 5 статтестов по ошибке I рода и мощности | При однократном обучении приемлем только тест Макнемара | Обоснование теста Макнемара |
| 20 | [Wagner et al., Dawn of the transformer era in SER](https://doi.org/10.1109/TPAMI.2023.3263585) | 2023, IEEE TPAMI | Дообучение wav2vec2/HuBERT, MSP-Podcast | Валентность CCC 0,638 | Обзор современного SER; шкалы, а не категории |

Где искать новые работы: Google Scholar, arXiv, конференции CORE A/B (ICASSP, Interspeech,
ACII, FG, ACM MM). Темы: распознавание эмоций по речи, аудио+видео на CREMA-D/RAVDESS,
способы слияния модальностей.
