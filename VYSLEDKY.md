# Výsledky všetkých behov

Táto vetva obsahuje okrem kódu z vetvy `main` aj výsledky: 29 trénovaní (15× CNN, 7× autoenkóder, 7× FCDD) a ich porovnanie. Všetko prebehlo s rovnakým kódom na jednom počítači príkazom `bash vsetky_behy.sh`:

- Intel Core Ultra 7 265K, 64 GB RAM, NVIDIA GeForce RTX 4080 SUPER (16 GB),
- Windows + WSL2 (Ubuntu 24.04), Python 3.12, TensorFlow 2.22,
- predvolené nastavenia notebookov (seed 42), v každom behu sa mení len jeden parameter.

## Čo je kde

| priečinok | obsah |
|---|---|
| [`vysledky/notebooky/`](vysledky/notebooky/) | každý beh ako vykonaný notebook so všetkými výstupmi – dá sa prezerať priamo na GitHube |
| `vysledky/cnn/<dataset>/<backbone>/` | metriky (`vysledky.json`), priebeh trénovania, kontingenčná matica, chybne zaradené snímky, Grad-CAM |
| `vysledky/autoenkoder/casting/<beh>/` | ukážka snímok a priebeh trénovania; v podpriečinku vyhodnotenia (napr. `mean_kalibracia/`) metriky, skóre na kalibračnej množine s prahom, ROC krivka, kontingenčná matica a príklady s mapou chyby |
| `vysledky/fcdd/casting/<beh>/` | to isté ako pri autoenkóderi, navyše ukážka anomálií, ktoré sieť vidí pri učení; príklady sú s mapou anomálie |
| [`vysledky/porovnanie/`](vysledky/porovnanie/) | tabuľky a grafy z notebooku `04_porovnanie` |

Natrénované modely (`model.keras`, spolu približne 2 GB) v gite nie sú, dajú sa kedykoľvek vytvoriť znova.

Skratky v tabuľkách: **FN** = prehliadnuté defekty, **FP** = falošné poplachy (OK snímka označená ako defekt), **AUROC** = ako dobre skóre oddeľuje OK snímky od defektov, nezávisle od prahu.

---

## 1. CASTING – porovnanie metód

Testovacia množina 715 snímok odliatkov (262 OK, 453 defektov). Pri každej metóde najlepší beh podľa F1 pre triedu defekt.

| metóda | beh | označené defekty pri učení | AUROC | presnosť | F1 (defekt) | FN | FP | trénovanie |
|---|---|---|---|---|---|---|---|---|
| CNN | [MobileNetV3Large](vysledky/notebooky/01_cnn__DATASET-CASTING_BACKBONE-MobileNetV3Large.ipynb) | 3 006 | – | 99,86 % | 0,9989 | 0 | 1 | 1,2 min |
| autoenkóder | [latentný priestor 32](vysledky/notebooky/02_autoenkoder__LATENT_DIM-32.ipynb) | 0 | 0,9988 | 99,72 % | 0,9978 | 0 | 2 | 0,9 min |
| FCDD | [VGG16, 150 skutočných defektov](vysledky/notebooky/03_fcdd__predvolene.ipynb) | 150 | 0,9981 | 99,44 % | 0,9956 | 3 | 1 | 0,1 min |

![F1 vs. počet označených defektov](vysledky/porovnanie/casting_defekty_vs_metrika.png)

![Chyby najlepších behov](vysledky/porovnanie/casting_chyby.png)

- Pri dobrom nastavení robia všetky tri metódy 1 až 4 chyby zo 715 snímok. CNN sa pritom učí na 3 006 označených defektoch, FCDD na 150 a autoenkóder iba na bezchybných snímkach.
- Autoenkóder a FCDD nastavujú prah na kalibračnej množine (288 OK + 752 defektov), ktorá sa na učenie siete nepoužíva. S prahom iba z OK snímok autoenkóder prehliadne 109 defektov (časť 2).
- Snímky v datasete CASTING sú podľa jeho opisu už augmentované, preto môžu byť v testovacej množine upravené verzie tých istých odliatkov ako v trénovacej. Výsledky sú skôr optimistické.
- Graf hore ukazuje, že **nastavenie rozhoduje viac ako metóda**: FCDD iba so syntetickými anomáliami (F1 0,69) a autoenkóder s prahom z percentilu (F1 0,86) sú výrazne horšie (body dole).

---

## 2. Autoenkóder – vplyv parametrov

| beh | zmena oproti predvolenému | parametre | AUROC | presnosť | F1 (defekt) | FN | FP | epoch | trénovanie |
|---|---|---|---|---|---|---|---|---|---|
| [`ae_img128_lat128_mse`](vysledky/notebooky/02_autoenkoder__predvolene.ipynb) | – (predvolené) | 5,0 mil. | 0,9990 | 99,16 % | 0,9933 | 5 | 1 | 68 | 0,9 min |
| [`ae_img128_lat32_mse`](vysledky/notebooky/02_autoenkoder__LATENT_DIM-32.ipynb) | `LATENT_DIM = 32` | 1,8 mil. | 0,9988 | 99,72 % | 0,9978 | 0 | 2 | 75 | 0,9 min |
| [`ae_img128_lat512_mse`](vysledky/notebooky/02_autoenkoder__LATENT_DIM-512.ipynb) | `LATENT_DIM = 512` | 17,6 mil. | 0,9986 | 98,74 % | 0,9900 | 8 | 1 | 65 | 1,0 min |
| [`ae_img256_lat128_mse`](vysledky/notebooky/02_autoenkoder__IMG_SIZE-256.ipynb) | `IMG_SIZE = 256` | 17,6 mil. | 0,9991 | 99,72 % | 0,9978 | 1 | 1 | 61 | 1,3 min |
| [`ae_img128_lat128_ssim`](vysledky/notebooky/02_autoenkoder__LOSS-ssim.ipynb) | `LOSS = "ssim"` | 5,0 mil. | 0,9995 | 98,88 % | 0,9911 | 7 | 1 | 100 | 0,8 min |
| [`ae_img128_lat128_mse_max`](vysledky/notebooky/02_autoenkoder__SCORE-max_RUN_TAG-max.ipynb) | `SCORE = "max"` | 5,0 mil. | 0,9983 | 99,16 % | 0,9934 | 4 | 2 | 77 | 0,6 min |
| [`ae_img128_lat128_mse_percentil`](vysledky/notebooky/02_autoenkoder__THRESHOLD-percentil_RUN_TAG-percentil.ipynb) | `THRESHOLD = "percentil"` | 5,0 mil. | 0,9989 | 84,62 % | 0,8622 | 109 | 1 | 55 | 0,5 min |

![Autoenkóder – originál, rekonštrukcia a mapa chyby](vysledky/autoenkoder/casting/ae_img128_lat32_mse/mean_kalibracia/priklady.png)

- **Veľkosť úzkeho hrdla:** menšie hrdlo pomáha – `LATENT_DIM = 32` robí 2 chyby, predvolených 128 robí 6 a 512 až 9. Väčšie hrdlo prepustí viac detailov, sieť potom zrekonštruuje aj časť defektu a ten v mape chyby menej vynikne. Menšie hrdlo je zároveň menší model.
- **Rozlíšenie:** pri `IMG_SIZE = 256` prehliadne len 1 defekt namiesto 5, model má však 3,5× viac parametrov a trénuje sa dlhšie.
- **SSIM:** najlepšie oddeľuje OK a defekty (AUROC 0,9995), ale pri nastavenom prahu prehliadne 7 defektov. Early stopping ho nezastavil, bežal všetkých 100 epoch.
- **Prah rozhoduje:** pri `THRESHOLD = "percentil"` má sieť takmer rovnaké AUROC (0,9989), ale prah z 99. percentilu skóre bezchybných snímok je príliš vysoko a prehliadne 109 zo 453 defektov. Je to jediný variant, ktorý nepotrebuje ani jeden označený defekt. Predvolený beh s prahom z kalibračnej množiny robí len 6 chýb. AUROC hovorí, ako dobre sa dajú triedy oddeliť, koľko chýb sieť urobí, určuje až prah.
- **Falošné poplachy** vznikajú na ostrých hranách a obrysoch súčiastky, ktoré rekonštrukcia mierne rozmaže (posledné dva riadky na obrázku).

---

## 3. FCDD – vplyv parametrov

| beh | zmena oproti predvolenému | defekty pri učení | AUROC | presnosť | F1 (defekt) | FN | FP | epoch |
|---|---|---|---|---|---|---|---|---|
| [`VGG16_img224_s8_skutocne5`](vysledky/notebooky/03_fcdd__predvolene.ipynb) | – (predvolené) | 150 | 0,9981 | 99,44 % | 0,9956 | 3 | 1 | 7 |
| [`VGG16_img224_s8_skutocne1`](vysledky/notebooky/03_fcdd__TRAIN_DEFECTS-0.01.ipynb) | `TRAIN_DEFECTS = 0.01` | 30 | 0,9982 | 98,74 % | 0,9901 | 5 | 4 | 8 |
| [`VGG16_img224_s8_obe5`](vysledky/notebooky/03_fcdd__ANOMALIES-obe.ipynb) | `ANOMALIES = "obe"` | 150 + syntetické | 0,9953 | 98,32 % | 0,9866 | 12 | 0 | 7 |
| [`VGG16_img224_s8_synteticke`](vysledky/notebooky/03_fcdd__ANOMALIES-synteticke.ipynb) | `ANOMALIES = "synteticke"` | 0 (iba syntetické) | 0,7507 | 67,55 % | 0,6923 | 192 | 40 | 6 |
| [`ResNet18_img224_s8_skutocne5`](vysledky/notebooky/03_fcdd__BACKBONE-ResNet18.ipynb) | `BACKBONE = "ResNet18"` | 150 | 0,9978 | 98,88 % | 0,9912 | 5 | 3 | 20 |
| [`VGG16_img224_s16_skutocne5`](vysledky/notebooky/03_fcdd__FEATURE_STRIDE-16.ipynb) | `FEATURE_STRIDE = 16` | 150 | 0,9993 | 99,16 % | 0,9934 | 4 | 2 | 11 |
| [`VGG16_img224_s8_skutocne5_max`](vysledky/notebooky/03_fcdd__SCORE-max_RUN_TAG-max.ipynb) | `SCORE = "max"` | 150 | 0,9986 | 98,18 % | 0,9855 | 12 | 1 | 7 |

![FCDD – mapy anomálie](vysledky/fcdd/casting/VGG16_img224_s8_skutocne5/mean_kalibracia/priklady.png)

- **Skutočné defekty sú nutné:** iba so syntetickými anomáliami FCDD zlyhá (AUROC 0,75, 192 prehliadnutých defektov a 40 falošných poplachov). Umelé obdĺžnikové škvrny sa nepodobajú na skutočné chyby odliatkov, napr. otrepy po obvode. Pridanie syntetických anomálií k skutočným (`"obe"`) výsledok tiež zhorší (12 chýb namiesto 4).
- **Počet defektov:** už s 30 skutočnými defektmi robí FCDD 9 chýb, so 150 defektmi 4.
- **Mapa anomálie** pri zachytených defektoch svieti na otrepoch po obvode odliatku. Prehliadnuté defekty sú na pohľad nenápadné a mapa na nich nesvieti vôbec (posledné dva riadky na obrázku).
- **Preučenie:** trénovacia chyba klesá celý čas (z 5,0 na 0,004), validačná je najnižšia po 2. epoche a potom kolíše vyššie. Early stopping preto zastaví trénovanie po 7 epochách a vráti váhy z 2. epochy. Sieť si pravdepodobne zapamätá tých 150 defektov, ktoré sa v dávkach stále opakujú (polovica každej dávky sú anomálie).
- **Skóre `max`** (najsilnejší bod mapy) je tu horšie ako priemer mapy: 12 prehliadnutých defektov namiesto 3.
- `FEATURE_STRIDE = 16` (hrubšia mapa 14×14) má najvyššie AUROC (0,9993), ale jemnejšia mapa 28×28 robí pri nastavenom prahu menej chýb (4 namiesto 6). ResNet18 je mierne horší ako VGG16 (8 chýb) a trénoval všetkých 20 epoch, validačná chyba ešte klesala.

---

## 4. CNN – backbony na troch datasetoch

| backbone | NEU – presnosť (chyby z 360) | GC10 – presnosť (chyby z 713) | GC10 – makro F1 | CASTING – presnosť (chyby z 715) | parametre |
|---|---|---|---|---|---|
| EfficientNetV2B0 | [99,72 % (1)](vysledky/notebooky/01_cnn__DATASET-NEU_BACKBONE-EfficientNetV2B0.ipynb) | [89,20 % (77)](vysledky/notebooky/01_cnn__DATASET-GC10_BACKBONE-EfficientNetV2B0.ipynb) | 0,8342 | [99,58 % (3)](vysledky/notebooky/01_cnn__DATASET-CASTING_BACKBONE-EfficientNetV2B0.ipynb) | 5,9 mil. |
| ResNet18 | [97,50 % (9)](vysledky/notebooky/01_cnn__DATASET-NEU_BACKBONE-ResNet18.ipynb) | [86,40 % (97)](vysledky/notebooky/01_cnn__DATASET-GC10_BACKBONE-ResNet18.ipynb) | 0,8028 | [99,58 % (3)](vysledky/notebooky/01_cnn__DATASET-CASTING_BACKBONE-ResNet18.ipynb) | 11,2 mil. |
| ResNet50 | [96,67 % (12)](vysledky/notebooky/01_cnn__DATASET-NEU_BACKBONE-ResNet50.ipynb) | [88,92 % (79)](vysledky/notebooky/01_cnn__DATASET-GC10_BACKBONE-ResNet50.ipynb) | 0,8244 | [99,58 % (3)](vysledky/notebooky/01_cnn__DATASET-CASTING_BACKBONE-ResNet50.ipynb) | 23,6 mil. |
| MobileNetV2 | [99,72 % (1)](vysledky/notebooky/01_cnn__DATASET-NEU_BACKBONE-MobileNetV2.ipynb) | [86,96 % (93)](vysledky/notebooky/01_cnn__DATASET-GC10_BACKBONE-MobileNetV2.ipynb) | 0,8191 | [99,72 % (2)](vysledky/notebooky/01_cnn__DATASET-CASTING_BACKBONE-MobileNetV2.ipynb) | 2,3 mil. |
| MobileNetV3Large | [99,17 % (3)](vysledky/notebooky/01_cnn__DATASET-NEU_BACKBONE-MobileNetV3Large.ipynb) | [88,50 % (82)](vysledky/notebooky/01_cnn__DATASET-GC10_BACKBONE-MobileNetV3Large.ipynb) | 0,8345 | [99,86 % (1)](vysledky/notebooky/01_cnn__DATASET-CASTING_BACKBONE-MobileNetV3Large.ipynb) | 3,0 mil. |

![CNN – presnosť backbonov](vysledky/porovnanie/cnn_backbony.png)

![Grad-CAM – NEU, EfficientNetV2B0](vysledky/cnn/neu/EfficientNetV2B0/gradcam_triedy.png)

- **NEU a CASTING sú pre CNN ľahké** – všetky siete majú nad 96 %, na CASTING-u nad 99,5 %. Väčšia sieť nie je automaticky lepšia: na NEU vychádzajú ResNety najhoršie, malé siete (EfficientNetV2B0, MobileNetV2) najlepšie.
- **GC10 je výrazne ťažší** (86–89 %, makro F1 0,80–0,83): 10 tried, niektoré majú len málo snímok, a defekty sú na celej snímke malé – preto notebook pracuje s výrezmi okolo defektov.
- **Rozdiely niekoľkých snímok sú na hranici náhody.** Ten istý beh na inom počítači alebo s inou verziou TensorFlow vychádza trochu inak (napr. ResNet50 na NEU robil na MacBooku 1 chybu, tu 12).
- Trénovanie jednej siete trvalo 0,2 až 2,7 min.
- **Grad-CAM** ukazuje, na ktorú časť snímky sa sieť pri rozhodovaní pozerala. Pri defektoch s jasným miestom (patches, inclusion, scratches) je to prevažne oblasť defektu, pri textúrnych triedach (crazing, rolled-in_scale, pitted_surface) je mapa rozliata po veľkej časti snímky – defekt tam pokrýva celý povrch.

---

## 5. Poznámky

- Behy so `SCORE = "max"` a `THRESHOLD = "percentil"` sa pri hromadnom spúšťaní trénovali znova. Trénovanie na GPU nie je úplne deterministické (aj s rovnakým seedom môže vyjsť iný počet epoch), takže rozdiel oproti predvolenému behu obsahuje aj náhodu trénovania.
- Všetky čísla sú z jedného behu. Pri rozdieloch jednej-dvoch snímok sa nedá povedať, ktorá metóda alebo sieť je lepšia.
- Časy trénovania sú orientačné – ten istý tréning FCDD trval raz 6 s a pri opakovaní 26 s. Na MacBooku Air M4 trvali rovnaké behy CNN na NEU 3 až 11× dlhšie a FCDD 6–7 min.
