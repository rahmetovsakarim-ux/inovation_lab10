# QADAM AI — Historical Handwriting Recognition Platform

> **The Past, Decoded.** Өткеннің жазуын болашақ технологиясымен таны.

QADAM AI — екі бөлек тану режимі бар веб-платформа:

| Режим | Не таниды | Модель | Күйі |
|---|---|---|---|
| **MODE 01 — Handwriting** | Латын графикасындағы қолжазба есімдер, сөздер және жеке әріптер (жаңа қазақ әліпбиі, 2021, 31 әріп: Ä Ğ İ Ŋ Ö Ş Ū Ü қоса) | CRNN: 3×Conv + 2×BiLSTM + CTC (7-зертхана әдістемесі) | Kaggle + синтетикалық қазақша сөздер |
| **MODE 02 — Orkhon AI** | Суреттегі көне түркі руникалық таңбалар → Unicode → латын транслитерациясы | OpenCV сегментация + CNN классификатор (42 таңба + unknown) | **Эксперименттік**, тек синтетикамен оқытылған |

Жалған нәтиже жоқ: модель оқытылмаса — `Not trained yet`, дерек жоқ болса — `0`. Синтетикалық және нақты деректердегі нәтижелер әрдайым бөлек.

---

## Архитектура

```
qadam-ai/
  backend/
    app/                     FastAPI
      api/routes.py          REST эндпоинттер
      core/config.py         env баптаулары
      schemas/api.py         Pydantic схемалары
      services/              handwriting, orkhon, dataset, model (оқыту), images
      database/history.py    Recognition History (SQLite)
    ml/
      config.py              жолдар, 64×256, MAX_STR_LEN=24
      handwriting/           CRNN моделі, CTC, деректер, қазақша сөздер, синтетика генераторы
      orkhon/                әліпби, синтетика генераторы, сегментация, CNN, тану
      preprocessing/         handwriting preprocessing (7-зертхана)
      training/              train_handwriting.py, train_orkhon.py
      evaluation/            metrics.py (CER/WER), eval_handwriting.py, eval_orkhon.py
    datasets/                (үлкен файлдар .gitignore-да)
    trained_models/          *.keras, *_info.json, *_history.json, *_eval.json
  frontend/                  React + TS + Vite + Tailwind + Framer Motion + Recharts
    src/{components,pages,layouts,hooks,services,types,styles}
  scripts/                   make_subset.py, download_kaggle.py, make_hero.py, check_env.py
```

**Технологиялар.** Python 3.11 · TensorFlow 2.21 / Keras 3 · OpenCV · NumPy · Pandas · scikit-learn · FastAPI · Pydantic — React 18 · TypeScript · Vite 5 · Tailwind 3 · Framer Motion · Recharts.

---

## Орнату (Windows)

Талап: **Python 3.11** (TensorFlow үшін 3.11 немесе 3.12), **Node.js 18+**.

```bat
py -3.11 -m venv venv
venv\Scripts\python -m pip install -r requirements.txt
cd frontend && npm install
```

Немесе `setup.bat` (Python, кітапханалар және Noto Sans Old Turkic қаріпі).

### Kaggle токені (MODE 01 датасеті үшін)

1. https://www.kaggle.com → тіркеліңіз/кіріңіз.
2. Профиль суреті → **Settings** → **API** → **Create New Token**. `kaggle.json` жүктеледі.
3. Файлды `C:\Users\<сіздің_атыңыз>\.kaggle\kaggle.json` жолына салыңыз (папка жоқ болса, жасаңыз).
4. Датасет бетін бір рет ашып, шарттарын қабылдаңыз: https://www.kaggle.com/datasets/landlord/handwriting-recognition
5. Жүктеу + 10000/2000/2000 бөлігін алу:
   ```bat
   venv\Scripts\python scripts\download_kaggle.py
   ```
   Токенсіз нұсқа: ZIP-ті сайттан қолмен жүктеп, ашыңыз да:
   `venv\Scripts\python scripts\make_subset.py --src "C:\Downloads\archive"`

`kaggle.json` — құпия файл, ол `.gitignore`-да. Оны ешкімге жібермеңіз.

---

## Dataset құрылымы

```
backend/datasets/
  handwriting/
    train|validation|test/images/   Kaggle subset (нақты, CC0)
    labels/{train,validation,test}.csv
    synthetic_kk/{train,validation,test}/images + labels.csv   (синтетика)
    kazakh_demo_test/01.jpg…10.jpg + labels.csv               (10 нақты демо, ТЕК тест)
    fonts_candidates/*.ttf                                     (OFL қолжазба қаріптері)
  orkhon/
    raw/fonts/NotoSansOldTurkic-Regular.ttf + OFL.txt
    synthetic/glyphs/{train,validation,test}/<класс>/*.png     (64×64)
    synthetic/lines/images + lines.csv                         (тас жолдары, end-to-end тест)
    test/                                                      (НАҚТЫ суреттер; annotations.csv міндетті емес)
    metadata/orkhon_alphabet.json, lexicon.json
  sources/dataset_sources.json
```

### Синтетикалық деректерді генерациялау

```bat
venv\Scripts\python -m backend.ml.handwriting.synth --total 20000
venv\Scripts\python -m backend.ml.orkhon.synth --per-class 600 --lines 200
```

* **Қазақша сөздер:** ~600 қазақ есімі мен сөзі кириллицадан 2021 латынына автоматты аударылады (Ш→Ş, Ә→Ä, Й/И→İ, І→I …). 10 демо-есім және оларды ішінде қамтитын сөздер (мыс. ҒАЛЫМЖАН) **алынып тасталады**. Train жиынына қосымша буындық жасанды сөздер мен жеке әріптер қосылады. Val/test сөздері train сөздерімен қиылыспайды.
* Рендерлеу: 8 арнайы әріпті шынымен қамтитыны **fontTools арқылы тексерілген** 11 OFL қаріпі (Caveat, Indie Flower, Itim, Mali, Mansalva, Oregano, Pangolin, Patrick Hand, Patrick Hand SC, Sriracha, Yomogi). Augmentation: қалыңдық, shear, бұрылу, масштаб, шу, blur, JPEG, қағаз фоны.
* Нәтиже: 17 000 / 1 500 / 1 500 сурет; train-де әр арнайы әріп ≥ 3 000 рет кездеседі.
* **Орхон:** 42 Unicode «ORKHON» таңбасы + `unknown` класы (жарықшақ, дақ, латын әріптері, бос тас), әр класқа 600 сурет: перспектива, бұрылу, серпімді деформация, қашалған ойық әсері, тас текстурасы, тозу.

### Нақты Орхон тест суреттері

Суреттерді `backend/datasets/orkhon/test/` ішіне салыңыз. Дәлдікті есептеу үшін (міндетті емес) `annotations.csv` қосыңыз:

```csv
FILENAME,UNICODE
stone01.jpg,𐱅𐰇𐰼𐰜
```

Annotation болмаса, бағалау тек болжамдарды сақтайды — дәлдік **есептелмейді**.

---

## Model training

### Жеңіл режим (әдепкі — әлсіз ноутбук үшін)

TensorFlow 2 thread-пен шектеледі (`QADAM_TF_THREADS=2`, `backend/ml/tf_setup.py`).

```bat
venv\Scripts\python -m backend.ml.handwriting.synth --total 2000
venv\Scripts\python -m backend.ml.orkhon.synth --per-class 100 --lines 50
venv\Scripts\python -m backend.ml.training.train_orkhon --epochs 10
venv\Scripts\python -m backend.ml.training.train_handwriting --epochs 15 --no-kaggle
venv\Scripts\python scripts\check_3_examples.py
```

| | Handwriting (small) | Orkhon |
|---|---|---|
| Деректер | 2000 синтетикалық қазақша сөз (1700/150/150) | 43 класс × 100 (32×32) |
| Модель | 3×Conv(16/32/64) + 2×BiLSTM(64) + CTC, ~194 мың параметр | 3×Conv(16/32/64) + GAP, ~26 мың параметр |
| Epochs | 15 | 10 |

`--variant lab` — 7-зертханадағы толық өлшем (3×Conv 32/64/128 + 2×BiLSTM 256, ~2.4 млн параметр).

### Толық режим (қуатты компьютер)

```bat
venv\Scripts\python -m backend.ml.training.train_handwriting --variant lab --epochs 25 --batch 32 --max-minutes 150
```

Немесе веб-интерфейстен: **Model Laboratory → Модельді қайта оқыту** (`POST /api/model/train`).

| Параметр | 7-зертхана | QADAM AI (CPU) | Себебі |
|---|---|---|---|
| Архитектура | 3×Conv(32/64/128) + 2×BiLSTM(256) + CTC | **өзгеріссіз** | — |
| Кіріс | 64×256, ақ фон, 90° бұру, [0,1] | сол, + арақатынас сақтап кішірейту, жарықты түзету | пайдаланушы суреттері кез келген өлшемде |
| Optimizer / LR | Adam 0.0002 | Adam 0.0005 + ReduceLROnPlateau | аз epoch-та жинақталу |
| Batch | 8 | 32 | CPU жылдамдығы |
| Epochs | 300 | ≤ 25 + EarlyStopping + уақыт шегі | 300 epoch CPU-да бірнеше тәулік |
| Алфавит | `AÄBCÇDEFGĞHİIJKLMNÑOÖPQRSŞTUŪÜVWXYZ-' ` | `AÄBDEFGĞHİIJKLMNŊOÖPQRSŞTUŪÜVYZCXW -'` (2021 әліпбиі) | `kazakh_latin_alphabet.json` |

Нақты қолданылған параметрлер `trained_models/handwriting_info.json` ішіне жазылады.

### Бағалау

```bat
venv\Scripts\python -m backend.ml.evaluation.eval_handwriting
venv\Scripts\python -m backend.ml.evaluation.eval_orkhon
```

* **CER** = Левенштейн(символдар) / нақты символдар саны; **WER** = Левенштейн(сөздер) / сөздер саны.
* **Character Accuracy** = 1 − CER; **Word Accuracy** = дәл сәйкес келген жолдар үлесі.
* Handwriting: Kaggle test, синтетикалық test және 10 демо-сурет **бөлек**; арнайы әріптердің жеке recall-ы.
* Orkhon: (1) синтетикалық жеке таңбалар, (2) синтетикалық тас жолдары end-to-end, (3) нақты суреттер — **бөлек**.

Нәтижелер: `trained_models/*_eval.json` және **Model Laboratory** беті. Соңғы нәтижелер төмендегі «Нәтижелер» бөлімінде.

---

## Іске қосу

Ең оңай жолы — **`run.bat`** файлын екі рет басу: backend (8000) және frontend (5173) бөлек терезелерде ашылады, браузер өзі ашылады.

Қолмен:

```bat
:: Backend (порт 8000)
venv\Scripts\python -m uvicorn backend.app.main:app --port 8000

:: Frontend (порт 5173, /api → 8000 proxy)
cd frontend
npm run dev
```

Ашыңыз: http://localhost:5173 · API құжаты: http://localhost:8000/docs

Environment variables (міндетті емес): `QADAM_CORS_ORIGINS`, `QADAM_MAX_UPLOAD_MB`, `QADAM_DB_PATH`; frontend: `VITE_API_URL`, `VITE_BACKEND_PROXY` (`frontend/.env.example`).

---

## API

| Әдіс | Жол | Сипаттама |
|---|---|---|
| POST | `/api/handwriting/recognize` | `file` (PNG/JPG), `truth` (міндетті емес) → мәтін, сенімділік, өңделген сурет, салыстыру (CER, Char/Word Acc) |
| POST | `/api/orkhon/recognize` | `file`, `direction` (rtl/ttb/ltr), `polarity` (auto/dark/light), `min_confidence` → таңбалар, Unicode, транслитерация, overlay, ескертулер |
| GET | `/api/orkhon/alphabet` | 42 таңба, code point, транслитерация |
| GET | `/api/dataset/stats` | дискідегі нақты статистика |
| GET | `/api/dataset/samples` | `source` = kaggle / synthetic / demo / orkhon / orkhon_real |
| GET | `/api/model/info` | модельдер күйі, параметрлер, history, evaluation |
| GET / DELETE | `/api/history` | Recognition History |
| POST | `/api/model/train` | `{"model": "handwriting"|"orkhon", "epochs": N}` — фонда оқыту |
| GET | `/api/model/train/status` | оқыту күйі және лог |

Қателер: 400 (бұзылған сурет), 413 (тым үлкен), 415 (формат), 409 (оқыту жүріп жатыр), 503 (модель оқытылмаған) — бәрі түсінікті `detail` хабарымен.

---

## Нәтижелер

Төмендегі кесте `trained_models/*_eval.json` файлдарынан алынады (оқытудан кейін жаңартылады).

<!-- RESULTS:START -->
**Жеңіл режим, 2026-11-06, CPU 2 thread.** Kaggle жүктелмеген, барлық деректер синтетикалық.

| Модель | Тест жиынтығы | N | Нәтиже |
|---|---|---|---|
| Handwriting CRNN (small, 15 epoch, 11.6 мин) | Синтетикалық қазақша test (оқытуға қатыспаған сөздер) | 150 | CER 0.210 · WER 0.636 · Char Acc 79.0% · Word Acc 39.3% |
| Handwriting | Kaggle test | 0 | жүктелмеген |
| Handwriting | 10 нақты демо-сурет | 0 | суреттер әлі жоқ |
| Orkhon CNN (32×32, 10 epoch, ~1 мин) | Синтетикалық жеке таңбалар | 430 | Accuracy 50.7% |
| Orkhon сегментация + CNN | Синтетикалық тас жолдары (end-to-end) | 50 | CER 3.36 · жол дәлдігі 0% · таңба санын дәл табу 14% |
| Orkhon | Нақты суреттер | 0 | `orkhon/test/` бос |

`scripts\check_3_examples.py` (кездейсоқ 3 мысал): Handwriting 1/3 дұрыс (LÄZZAT ✓; ŞYĞYS → SYĞYS; ŞYĞYS RİZA → YĞYŞRZA), Orkhon 0/3.

**Қорытынды:** Handwriting моделі жұмыс істейді, бірақ әлі әлсіз: көлемі шағын, тек синтетикамен оқытылған. Орхон режимінің негізгі әлсіз жері — сегментация: тас текстурасының шуын таңба деп табады. Нақты деректегі дәлдік әлі өлшенбеген.
<!-- RESULTS:END -->

---

## Орхон режимінің қазіргі шектеулері

* Таңба деңгейінде белгіленген ашық нақты фото-датасет табылмады (`DATASET_REPORT.md`). Модель **бір қаріптен** (Noto Sans Old Turkic) жасалған синтетикамен оқытылған — нақты тастағы қолмен қашалған пішіндерден айырмашылығы бар.
* Сегментация классикалық CV әдісімен (connected components) жасалады: жарықшақтар, бір-біріне жабысқан немесе үзілген таңбалар қате береді. Жолдарды топтау — эвристика.
* Тек 42 Орхон нұсқасы; Енисей нұсқалары (31) және сөз бөлгіш белгілер әзірге класс емес.
* Транслитерация — Unicode атауларынан алынған анықтамалық кесте (¹ жуан / ² жіңішке). Ғылыми басылымдармен (Thomsen 1896, Tekin 1968, TurkicNLP) тексеру ұсынылады.
* Сөздік мағынасы тек `metadata/lexicon.json` ішіндегі дереккөзі көрсетілген жазбалардан алынады; файл бос басталады.
* 10 қазақша демо-сурет — өте шағын демо-тест; ол статистикалық тұрғыдан сенімді бағалау емес.

## Дереккөздер мен лицензиялар

* Kaggle — Handwriting Recognition (landlord), **CC0** — https://www.kaggle.com/datasets/landlord/handwriting-recognition
* Google Fonts қолжазба қаріптері, **SIL OFL 1.1**
* Noto Sans Old Turkic, **SIL OFL 1.1** — https://github.com/notofonts/old-turkic
* Unicode Old Turkic U+10C00–U+10C4F, Unicode License v3
* Landing фонындағы стела — `scripts/make_hero.py` арқылы процедуралық жасалған (фото емес).
* Толығырақ: `DATASET_REPORT.md`, `backend/datasets/sources/dataset_sources.json`.
