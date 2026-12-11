# QADAM AI — DATASET REPORT

**Кезең:** 11-бөлім — Dataset Research and Automatic Dataset Acquisition
**Тексерілген күні:** 2026-11-06
**Машинаға арналған толық нұсқасы:** `backend/datasets/sources/dataset_sources.json`

---

## 0. Қысқаша қорытынды

| Режим | Нақты қолдануға болатын датасет | Шешім |
|---|---|---|
| MODE 01 — Handwriting | **Бар.** Kaggle «Handwriting Recognition» (400 мың есім), CC0 | Түпнұсқаны Kaggle API арқылы жүктеу. 7-зертханалық жұмыс та дәл осы датасетті қолданған |
| MODE 02 — Orkhon AI | **Жоқ.** Таңба деңгейінде белгіленген, ашық лицензиялы нақты фото-датасет табылмады | Unicode + OFL қаріптерінен **синтетикалық** датасет генерациялау. Лицензиясы тексерілген нақты фотолардан **шағын қолмен белгіленген тест жиынтығын** жасау |

Бұл сессияда **ешбір дерек жүктелген жоқ**: sandbox-тың желісі жабық (proxy 403). Сондықтан қазіргі жергілікті статистиканың бәрі **0**. Төмендегі сандар — дереккөздердің өздері жариялаған сандар. Жүктеп болғаннан кейін оларды нақты санау арқылы қайта тексеру керек.

---

## 1. Әдістеме

1. Пайдаланушы берген 6 бастапқы дереккөз тексерілді, оған қоса ғылыми мақалалар, Hugging Face, Roboflow, GitHub және қазақстандық ресурстар қаралды.
2. Әр дереккөз бойынша мыналар анықталды: URL, жүктеу мүмкіндігі, формат, көлемі, белгілері (labels), транслитерация, лицензия, ғылыми сенімділік.
3. Санаттар: **A** (оқытуға дайын), **B** (ішінара жарамды), **C** (тек анықтамалық), **EXCLUDED** (жарамсыз), **UNVERIFIED** (мазмұны қолмен тексерілмеген).
4. **Шектеу:** зерттеу құралы `runiform.lingfil.uu.se`, `turkicacademy.org`, `kaggle.com`, `github.com/EdgeTypE/...` беттерін тікелей аша алмады (allowlist шектеуі). Олардың мазмұны іздеу жүйесінің индекстелген көшірмелері арқылы тексерілді. Бұл жерлер JSON файлында `license_verified` өрісінде белгіленді.
5. 7-зертханалық жұмыстың есебі (PDF, 1–15 зертханалар) оқылды. Ондағы 7-жұмыс `written_name_train_v2.csv` / `written_name_test_v2.csv` файлдарын, 64×256 preprocessing-ті, 3×Conv (32/64/128) + 2×BiLSTM(256) + CTC, Adam lr=0.0002, batch=8, epochs=300 параметрлерін қолданады. Демек MODE 01-дің датасеті бастапқы жұмыспен толық сәйкес келеді.

---

## 2. MODE 01 — Handwriting Recognition

### 2.1 Kaggle — Handwriting Recognition (landlord) · Санат **A**

| Өріс | Мәні |
|---|---|
| URL | https://www.kaggle.com/datasets/landlord/handwriting-recognition |
| Мазмұны | 400 000-нан астам қолжазба есім (аты/тегі) |
| Бөлінісі | 331 059 train / 41 382 validation / 41 382 test (HF айнасындағы сипаттама бойынша) |
| Формат | ZIP, ~1.35 GB; `written_name_{train,validation,test}_v2.csv` + JPG |
| Белгілер | `FILENAME`, `IDENTITY` (латын бас әріптері; `UNREADABLE` және бос жолдар бар) |
| Лицензия | **CC0: Public Domain** (Kaggle метадеректері) |
| Жүктеу | `kaggle datasets download -d landlord/handwriting-recognition` (пайдаланушының `~/.kaggle/kaggle.json` токені қажет) |
| Сенімділік | Орташа-жоғары; HTR зерттеулерінде кең қолданылады (мысалы, HANA мақаласы осы датасетті transfer learning үшін қолданған) |

**Ескертулер:**
- Hugging Face-тегі айналардың (`gymprathap/Handwriting-Recognition-Dataset`, `verbrannter/handwriting_recognition_from_kaggle`) лицензиясы көрсетілмеген. Жоба тек түпнұсқа Kaggle нұсқасын пайдалануы керек.
- Жүктегеннен кейін тексеру керек: `NaN` және `UNREADABLE` жолдар саны, CSV-де бар, бірақ дискіде жоқ суреттер, бұзылған JPG файлдар, қайталанатын файл атаулары.

### 2.2 Қарастырылып, таңдалмаған балама дереккөздер
- **IAM Handwriting Database** — тек коммерциялық емес зерттеуге рұқсат етілген, тіркелу қажет; бастапқы зертханалық жұмыстың әдістемесіне сай келмейді.
- **HANA** (Копенгаген, 3.3 млн есім) — сапалы, бірақ көлемі тым үлкен және бастапқы тапсырмадан алшақ. Келешекте transfer learning үшін қолдануға болады.

---

## 3. MODE 02 — Orkhon AI

### 3.1 Негізгі нәтиже

Ешбір ашық дереккөзде **Орхон таңбаларының нақты фотоларына жасалған, таңба деңгейінде белгіленген және жүктеуге рұқсат етілген** датасет табылмады. Табылған ғылыми жұмыстардың (JOTS 2024, EAI 2025, Springer 2024) ешқайсысы өз деректерін жарияламаған.

### 3.2 Санат A (оқытуға дайын)

**Жоқ.**

### 3.3 Санат B — ішінара жарамды (нақты суреттер/мәтін)

| Дереккөз | Не береді | Лицензия | Шектеу |
|---|---|---|---|
| **Uppsala — A Database of Turkic Runiform Inscriptions**<br>https://www.runiform.lingfil.uu.se/wiki/Main_Page | 23 жазбаның ғылыми сипаттамасы, глифтері, транслитерациясы, библиографиясы | Мазмұны **CC BY-NC-SA 4.0**; кейбір фотолар басқа ұйымдардың авторлық құқығында | Тестілік фазада; таңба деңгейіндегі bounding box жоқ; жаппай scraping жасамау — рұқсатты редактордан сұрау |
| **Wikimedia Commons** — Орхон/Енисей фотолары (мысалы, `Kultigin_Monument_of_Orkhon_Inscriptions.jpeg`, 3648×5472) | Нақты тас бетінің фотолары | **Әр файлда бөлек**: мысалы, `Kyzyl orkhon inscription.jpg` — CC BY-SA 3.0 | Белгілер жоқ, оларды қолмен жасау керек. Әр файлдың лицензиясы мен авторын metadata-ға жазу міндетті |
| **Thomsen (1896), Inscriptions de l'Orkhon déchiffrées** — Internet Archive | Ғылыми таңба кестелері, глиф вариант пішіндері | Түпнұсқа қоғамдық игілік; скан шарттарын IA бетінен тексеру керек | Баспа кестелері; таңба прототиптері үшін ғана |

### 3.4 Санат C — тек анықтамалық

| Дереккөз | Рөлі жобада | Лицензия |
|---|---|---|
| **Unicode Old Turkic, U+10C00–U+10C4F** (https://www.unicode.org/charts/PDF/U10C00.pdf) | **Класс тізімі.** 80 code point, оның 73-і тағайындалған, Unicode 5.2 (2009). Жергілікті тексеру: 42 Орхон + 31 Енисей нұсқасы | Unicode License v3 |
| **Noto Sans Old Turkic** (https://github.com/notofonts/old-turkic) | Синтетикалық суреттерді рендерлеу, сонымен қатар frontend fallback қаріпі. 78 глиф, 77 таңба | **SIL OFL 1.1** |
| **TurkicNLP** (https://github.com/turkic-nlp/turkicnlp) | Руна → латын транслитерациясы (Орхон + Енисей), кестені ойдан шығармау үшін | **Apache-2.0** |
| JOTS 8/2 (2024), Kül Tegin case study | Әдістеме: ~1 млн синтетикалық графема → 100 нақты фото-графемада **82%** нәтиже, 39 класс + null | Деректері жарияланбаған |
| EAI AIRO (2025), Taheri et al. | 38 таңбадан жасалған 760 augmented суретте 96.34% нәтиже. Нақты тас бетінде тексерілмеген | Мақаласы CC BY-NC-SA 4.0; деректері жоқ |
| Mukashev & Tukeyev (Springer, 2024) | Қазақстандық зерттеу; деректерімен бөлісуді авторлардан сұрауға тұрарлық | Жабық |
| Turkic Academy — Catalog of Old Turkic (Runic) Inscriptions (2023–2025) | ~700 жазбаның тізімдемесі (монография). Жазба метадеректері үшін | Көрсетілмеген |
| TÜRIK BITIG (bitig.kz / bitig.org) | Жазбалар, таңбалар, **сөздік**, аудармалар | **Ашық лицензия табылмады**, тек рұқсатпен |
| NII Digital Silk Road / Toyo Bunko — 1890 жылғы фин экспедициясының атласы | Көзбен салыстыру | Цифрландыру — All Rights Reserved |

### 3.5 Жарамсыз немесе тексерілмеген

- **EXCLUDED — `gaydmi/old-turkic-corpus` (HF):** атауы адастырады. Ішіндегісі руникалық мәтін емес, араб графикасындағы Осман түрікшесі.
- **EXCLUDED — `EdgeTypE/Gokturk_OCR_Test` (HF, ONNX):** 75 класс, лицензиясы жоқ, датасеті жарияланбаған, «work in progress». Біздің модель ретінде көрсетуге де, қолдануға да болмайды.
- **UNVERIFIED — Roboflow `alfabbate_runics` (MIT):** сипаттамасы жоқ, қай руна жүйесі екені белгісіз. Қолмен ашып қарамай қолданбау керек.
- Kaggle-де Гөктүрік/Орхон таңбаларының сурет-датасеті табылмады.

---

## 4. Сөздік мағынасы туралы

Тексерілген, ашық лицензиялы, машинамен оқылатын көне түркі сөздігі **табылмады**. TÜRIK BITIG-те сөздік бар, бірақ лицензиясы жоқ. Classic сөздіктер (мысалы, Clauson, 1972; Древнетюркский словарь, 1969) авторлық құқықпен қорғалған.

**Шешім:** `backend/datasets/orkhon/metadata/lexicon.json` файлын шағын, қолмен толтырылатын тізім ретінде жүргізу. Әр жазбада `source` (кітап/бет немесе URL) және `license` өрістері міндетті болады. Сәйкес сөз табылмаса, интерфейсте «Сөздікте табылмады» деп көрсетіледі. Нейрондық желі тек транслитерацияны береді, ал мағына әрқашан осы бөлек дерекқордан алынады.

---

## 5. Python арқылы жүктеуге болатын деректерді бағалау

| ID | Автоматты жүктеу | Тәсілі | Алдын ала шарт |
|---|---|---|---|
| `hw_kaggle_landlord` | ✅ Иә | `kaggle` CLI / API, ZIP-ті автоматты түрде ашу | Пайдаланушының Kaggle токені (`.env`-де емес, `~/.kaggle/kaggle.json`-да) |
| `ot_unicode_chart` | ✅ Иә | Python `unicodedata` (интернетсіз) немесе `UnicodeData.txt` | — |
| `ot_noto_font` | ✅ Иә | GitHub release немесе `apt install fonts-noto-extra` | OFL мәтінін қаріппен бірге сақтау |
| `ot_turkicnlp` | ✅ Иә | `pip install turkicnlp` | — |
| `ot_wikimedia_commons` | ⚠️ Файл бойынша | MediaWiki API → `extmetadata.LicenseShortName` тексеру → тек CC0/PD/CC BY/CC BY-SA файлдарын сақтау | Атрибуцияны `metadata/` ішінде сақтау |
| `ot_thomsen_1896_ia` | ⚠️ Тексергеннен кейін | archive.org | IA бетіндегі шарттар |
| `ot_uppsala_runiform` | ❌ Жоқ (қолмен ғана) | — | Редакторлардың рұқсаты |
| `ot_bitig_kz`, `ot_toyobunko_dsr`, `ot_turkic_academy_catalog` | ❌ Жоқ | — | Лицензия жоқ немесе All Rights Reserved |

**Бұл орта туралы:** sandbox-тан GitHub, Unicode және Kaggle-ге шығу жабық (proxy 403), сондықтан жүктеу скрипттері бұл жерде іске қосылмады. Жергілікті Python 3.13 ортасында OpenCV 5.0, Pillow 12.3, scikit-learn 1.9 бар, бірақ **TensorFlow жоқ** және Old Turkic қаріпі орнатылмаған. Жобаның өзі Python 3.11 + TensorFlow ортасын талап етеді, ол бөлек дайындалады.

---

## 6. Синтетикалық датасет жоспары (11.4)

**Класстар.** Бірінші кезеңде Unicode-тағы 42 Орхон нұсқасы. Енисей нұсқаларын (31) бөлек тәжірибе ретінде қосу. Ғылыми салыстыру үшін ескерту: JOTS жұмысында 39 класс + null қолданылған.

**Генератор (Python: Pillow + OpenCV + NumPy):**
1. Әр таңбаны OFL қаріптерімен рендерлеу. Негізгісі Noto Sans Old Turkic. Қосымша қаріптердің (Orkun, Kylych т.б.) лицензиясы тексерілгеннен кейін ғана қосылады.
2. Өлшем, қалыңдық (erosion/dilation), бұрылу ±10°, perspective, blur, Gaussian/salt-pepper шу, контраст пен жарық өзгерістері.
3. Тас текстурасы: процедуралық шу (Perlin/fractal) + emboss/қашалған жиек эффектісі (relief shading).
4. Тану кезінде белгісіз символды анықтау үшін `null` / `unknown` класы.
5. Әр суретке: `label`, `codepoint`, `font`, `augmentation_params`, `is_synthetic=true`.
6. Бөлініс: train / validation **тек синтетикадан**; **test_real** тек нақты фотолардан, оқытуға мүлде қатыспайды.

**Бағалау ережесі.** Синтетикалық validation accuracy пен нақты фото accuracy-і әрқашан **бөлек** көрсетіледі. EAI 2025 мысалы көрсеткендей, augmented деректердегі 96% нақты тасты тануды білдірмейді. JOTS 2024-те нақты фотодағы нәтиже 82% болған.

**Нақты тест жиынтығы.** Лицензиясы тексерілген 10–30 Commons фотосынан таңбаларды қолмен қиып, белгілеу (мысалы, LabelImg немесе CVAT; YOLO/COCO форматында `annotations/` ішінде). Мақсат: кемінде 100 таңба. Бұл JOTS тест жиынтығының көлеміне сәйкес келеді.

---

## 7. Dataset Explorer үшін қазіргі нақты статистика

| Көрсеткіш | Handwriting | Orkhon |
|---|---|---|
| Жүктелген суреттер | 0 | 0 |
| Train / Validation / Test | 0 / 0 / 0 | 0 / 0 / 0 |
| Синтетикалық / нақты | — | 0 / 0 |
| Аннотациялар | 0 | 0 |
| Класстар (label set) | — (символдар CSV-ден есептеледі) | 73 Unicode таңба тексерілді (42 Орхон + 31 Енисей) |
| Модель | Not trained yet | Not trained yet |

---

## 8. Келесі қадамдар (11-бөлім аясында)

1. Пайдаланушы Kaggle токенін өз машинасына орнатып, MODE 01 датасетін жүктейді, содан кейін тексеру скрипті (бос / бұзылған / қайталанатын файлдар) іске қосылады.
2. Noto Sans Old Turkic қаріпі `backend/datasets/orkhon/raw/fonts/` ішіне OFL мәтінімен бірге қойылады.
3. Синтетикалық генератор жазылып, тексеріледі.
4. Commons фотолары лицензия фильтрі арқылы жиналып, қолмен белгіленеді.
5. Uppsala DB редакторларына және Mukashev/Tukeyev авторларына деректер туралы хат жазылады.
6. Сөздік үшін `lexicon.json` файлы дереккөзімен бірге қолмен толтырылады.

---

## Дереккөздер

- [Kaggle — Handwriting Recognition (landlord)](https://www.kaggle.com/datasets/landlord/handwriting-recognition)
- [A Database of Turkic Runiform Inscriptions — Uppsala](https://www.runiform.lingfil.uu.se/)
- [Turkic Academy — Catalog of Old Turkic (Runic) Inscriptions](https://turkicacademy.org/smi/catalog-old-turkic-runic-inscriptions)
- [Unicode Old Turkic chart U10C00](https://www.unicode.org/charts/PDF/U10C00.pdf) · [Wikipedia: Old Turkic (Unicode block)](https://en.wikipedia.org/wiki/Old_Turkic_(Unicode_block))
- [Noto Sans Old Turkic — Fontsource (OFL-1.1)](https://fontsource.org/fonts/noto-sans-old-turkic/about)
- [TurkicNLP — PyPI](https://pypi.org/project/turkicnlp/0.1.3/) · [arXiv:2602.19174](https://arxiv.org/abs/2602.19174)
- [JOTS 2024 — Kül Tegin OCR data synthesis](https://dergipark.org.tr/en/download/article-file/4008252)
- [EAI AIRO 2025 — CNN OCR for Old Turkic](https://publications.eai.eu/index.php/airo/article/view/8460)
- [Mukashev & Tukeyev 2024 — Springer](https://link.springer.com/chapter/10.1007/978-3-031-70259-4_17)
- [Wikimedia Commons — Kyzyl orkhon inscription.jpg (CC BY-SA 3.0)](https://download.osmand.net/wiki/File:Kyzyl_orkhon_inscription.jpg)
- [TÜRIK BITIG — AWOL Index](https://isaw.nyu.edu/publications/awol-index/html/www.bitig.org/www-bitig-org.html)
- [NII Digital Silk Road — Inscriptions de l'Orkhon vol.1](https://dsr.nii.ac.jp/toyobunko/La-4/V-1/page/0009.html.en)
- [HF — EdgeTypE/Gokturk_OCR_Test](https://huggingface.co/EdgeTypE/Gokturk_OCR_Test) · [HF — gaydmi/old-turkic-corpus](https://huggingface.co/datasets/gaydmi/old-turkic-corpus/viewer/default/train)
- [Roboflow — alfabbate_runics](https://universe.roboflow.com/runic-alphabet/alfabbate_runics)
