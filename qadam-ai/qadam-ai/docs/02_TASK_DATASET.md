# 11. DATASET RESEARCH AND AUTOMATIC DATASET ACQUISITION

Бұл жобаның ең маңызды міндеттерінің бірі — сапалы және заңды түрде пайдалануға болатын деректер жиынтығын табу.

Датасетті өзің ойдан шығарма. Алдымен интернеттегі ғылыми дерекқорларды, GitHub репозиторийлерін, Kaggle, Hugging Face және университеттердің ашық дереккөздерін зертте.

## 11.1. Бастапқы дереккөздер

Алдымен мына ресурстарды тексер:

1. Uppsala Database of Turkic Runiform Inscriptions:
https://www.runiform.lingfil.uu.se/wiki/Main_Page

2. Turkic Academy — Catalog of Old Turkic (Runic) Inscriptions:
https://www.turkicacademy.org/en/proekt/catalog-old-turkic-runic-inscriptions

3. Unicode Old Turkic Character Chart:
https://www.unicode.org/charts/PDF/U10C00.pdf

4. Kaggle:
https://www.kaggle.com/datasets

5. Hugging Face Datasets:
https://huggingface.co/datasets

6. GitHub:
https://github.com/

Осы дереккөздермен шектелме. Қосымша ғылыми мақалалар мен ашық дерекқорларды да ізде.

## 11.2. Dataset Discovery

Орхон AI үшін мынадай деректерді ізде:

- Old Turkic script image dataset.
- Orkhon inscription images.
- Old Turkic runiform character dataset.
- Göktürk alphabet character images.
- Turkic runic inscriptions.
- Old Turkic OCR datasets.
- Labeled Old Turkic inscription images.

Әр табылған дереккөз бойынша мыналарды анықта:

- Dataset атауы.
- Нақты URL.
- Жүктеу мүмкіндігі.
- Файл форматы.
- Суреттер саны.
- Таңбалар саны.
- Таңбалардың белгіленуі (labels).
- Транслитерацияның бар-жоғы.
- Лицензиясы.
- Деректердің ғылыми сенімділігі.

Датасеттерді үш санатқа бөл:

A. Directly usable — модельді оқытуға дайын, белгіленген суреттер.

B. Partially usable — суреттері немесе мәтіндері бар, бірақ қосымша өңдеу мен белгілеу қажет.

C. Reference only — әліпби, сөздік, транслитерация және ғылыми анықтамалықтар.

## 11.3. Automatic Download

Егер жүктеуге болатын ашық датасет табылса:

1. Оның лицензиясын тексер.
2. Рұқсат етілген болса, Python арқылы жүктеу скриптін жаса.
3. Файлдарды backend/datasets/ ішіне сақта.
4. ZIP архивтерін автоматты түрде аш.
5. CSV, JSON, XML және суреттерді өңдеу мүмкіндігін қарастыр.
6. Деректердің құрылымын тексер.
7. Бос, бұзылған және қайталанатын файлдарды анықта.
8. Суреттер мен белгілердің сәйкестігін тексер.

Дереккөздің шарттарын бұзба. Лицензиясы белгісіз немесе жүктеуге рұқсат берілмеген материалдарды автоматты түрде көшірме.

Егер интернетке немесе файл жүктеуге қолжетімділік болмаса, бұл туралы ашық хабарла және нақты жүктеу нұсқаулығын жаса.

## 11.4. Synthetic Dataset Generation

Егер дайын таңбаланған суреттер датасеті табылмаса, өзіміз синтетикалық датасет генераторын құрамыз.

Python арқылы:

- Unicode Old Turkic таңбаларын пайдалан.
- Әр таңбаға жеке суреттер генерацияла.
- Қаріптерді және таңба өлшемдерін өзгертіп көр.
- Контраст пен жарық деңгейін өзгерту.
- Шуды, бұрылуды және blur эффектілерін қосу.
- Тас бетіне ұқсас текстуралар жасау.
- Әр суретке дұрыс label тіркеу.
- Train / Validation / Test жиынтықтарына бөлу.

Деректердің нақты және синтетикалық екенін міндетті түрде ажырат.

Синтетикалық датасетте жоғары accuracy алу нақты Орхон тас жазбаларын дұрыс танитынын білдірмейді. Нақты суреттермен бөлек тест жүргіз.

## 11.5. Dataset Management

Мынадай құрылым жаса:

backend/
  datasets/
    handwriting/
      train/
      test/
      labels/
    orkhon/
      raw/
      processed/
      synthetic/
      train/
      validation/
      test/
      annotations/
      metadata/
    sources/
      dataset_sources.json

Әр дерек жиынтығының дереккөзі мен лицензиясын metadata ішінде сақта.

## 11.6. Dataset Report

Dataset Explorer бөлімінде мыналар көрсетілсін:

- Жалпы суреттер саны.
- Таңбалар саны.
- Train / Validation / Test көлемі.
- Синтетикалық және нақты деректердің үлесі.
- Дереккөздер.
- Лицензиялар.
- Dataset сапасын тексеру нәтижелері.

Егер датасет әлі жүктелмеген болса, нөлдік көрсеткіштер көрсетілсін.

Ешқашан жалған статистика немесе ойдан шығарылған датасет сілтемелерін көрсетпе.

## 11.7. Python-First Machine Learning

Барлық Machine Learning және Computer Vision міндеттері Python тілінде орындалсын.

Міндетті технологиялар:

- Python 3.11
- TensorFlow / Keras
- OpenCV
- NumPy
- Pandas
- Scikit-learn
- FastAPI

React + TypeScript тек Frontend үшін қолданылсын.

Датасет іздеу, жүктеу, өңдеу, модельді оқыту, тестілеу және prediction процестері Python модульдері арқылы орындалуы керек.

Соңында dataset_sources.json және DATASET_REPORT.md файлдарын жаса.

Ең бастысы: нақты табылған деректерді ғана пайдалан. Деректердің жоқтығын жасырып, жалған дайын модель немесе жалған тану нәтижесін жасама.