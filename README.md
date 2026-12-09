# Detekcia defektov – porovnanie metód hlbokého učenia

Odborná prax na Ústave robotiky a kybernetiky FEI STU v Bratislave – materiály k predmetu Hlboké neurónové siete.
Autor: Bc. Patrik Marcinek, vedúci: Ing. Slavomír Kajan, PhD.

Notebooky ukazujú, ako klasifikovať a detegovať povrchové defekty tromi prístupmi: konvolučnou neurónovou sieťou (CNN), autoenkóderom a metódou FCDD. Každý notebook obsahuje vysvetlenie postupu a tabuľku parametrov – čo robia a v akom rozsahu má zmysel ich meniť.

| notebook | metóda | stav |
|---|---|---|
| `01_cnn.ipynb` [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/patrikm03/OP_Marcinek/blob/main/01_cnn.ipynb) | CNN s transferovým učením, 5 predtrénovaných sietí na výber, Grad-CAM | hotové |
| `02_autoenkoder.ipynb` [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/patrikm03/OP_Marcinek/blob/main/02_autoenkoder.ipynb) | konvolučný autoenkóder na datasete CASTING (učí sa iba na bezchybných vzorkách), skóre anomálie, prah, mapy chyby | hotové |
| `03_fcdd.ipynb` [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/patrikm03/OP_Marcinek/blob/main/03_fcdd.ipynb) | FCDD (Fully Convolutional Data Description) na datasete CASTING – mapa anomálie, skutočné alebo syntetické anomálie pri učení, 6 predtrénovaných sietí na výber | hotové |
| `04_porovnanie.ipynb` [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/patrikm03/OP_Marcinek/blob/main/04_porovnanie.ipynb) | porovnanie všetkých troch metód na CASTING-u (aj s výsledkami P. Palčeka) a backbonov CNN na všetkých datasetoch – nič netrénuje, iba načíta uložené výsledky | hotové |

## Datasety

Stiahnu sa automaticky z Kaggle pri prvom spustení notebooku (do priečinka `data.nosync/`), netreba nič sťahovať ručne.

| `DATASET` | obsah |
|---|---|
| `NEU` | [NEU Surface Defect Database](https://www.kaggle.com/datasets/kaustubhdikshit/neu-surface-defect-database) – 1 800 snímok, 6 typov defektov oceľového pásu |
| `GC10` | [GC10-DET](https://www.kaggle.com/datasets/alex000kim/gc10det) – 2 300 snímok oceľového plechu, 3 563 defektov z 10 tried s rámčekmi |
| `CASTING` | [Casting product images](https://www.kaggle.com/datasets/ravirajsinh45/real-life-industrial-dataset-of-casting-product) – odliatky obežných kolies, triedy `ok_front` a `def_front` |

## Spustenie

### Google Colab (bez inštalácie)
1. Klikni na tlačidlo **Open in Colab** pri notebooku v tabuľke vyššie (alebo na [colab.research.google.com](https://colab.research.google.com) v záložke **GitHub** zadaj `patrikm03/OP_Marcinek`).
2. **Runtime → Change runtime type → T4 GPU.**
3. V bunke *Nastavenia* uprav parametre (pri CNN napr. `DATASET` a `BACKBONE`), potom **Runtime → Run all.**

Chýbajúce balíky sa doinštalujú samé. Súbory v Colabe sú dočasné, preto sa výsledky na konci automaticky stiahnu ako `vysledky.zip`.

### Na vlastnom počítači
Potrebný je Python 3.11 alebo 3.12.

```bash
python3.12 -m venv ~/venvs/op            # Windows: py -3.12 -m venv %USERPROFILE%\venvs\op
source ~/venvs/op/bin/activate           # Windows: %USERPROFILE%\venvs\op\Scripts\activate
pip install -r requirements.txt
jupyter lab
```

- **Mac s Apple Silicon** – GPU cez `tensorflow-metal` (TensorFlow 2.18.1).
- **Windows s NVIDIA GPU** – TensorFlow používa GPU len vo WSL2 (`pip install "tensorflow[and-cuda]"`), priamo vo Windows beží na CPU.
- **Linux s NVIDIA GPU** – `pip install -r requirements.txt` nainštaluje TensorFlow s podporou CUDA.

Výsledky sa ukladajú do priečinka `vysledky/` – pri CNN do `vysledky/cnn/<dataset>/<backbone>/` (model, metriky, grafy, Grad-CAM), pri autoenkóderi a FCDD do `vysledky/autoenkoder/casting/<beh>/` a `vysledky/fcdd/casting/<beh>/` (model a pre každé vyhodnotenie podpriečinok s metrikami a grafmi). Posledná bunka každého notebooku porovná všetky doterajšie behy v tabuľke. Notebook `04_porovnanie.ipynb` spojí výsledky všetkých metód – výsledky z Colabu (`vysledky.zip`) stačí skopírovať vedľa notebookov, netreba ich rozbaľovať.

## Doterajšie výsledky – CNN na datasete NEU

Testovacia množina 360 snímok, rovnaké nastavenie pre všetky siete (seed 42), MacBook Air M4.

| backbone | presnosť | chybne zaradené | parametre | trénovanie |
|---|---|---|---|---|
| ResNet50 | 99,72 % | 1 | 23,6 mil. | 5,6 min |
| MobileNetV2 | 99,44 % | 2 | 2,3 mil. | 3,4 min |
| EfficientNetV2B0 | 98,89 % | 4 | 5,9 mil. | 2,7 min |
| MobileNetV3Large | 98,33 % | 6 | 3,0 mil. | 2,1 min |

Rozdiely medzi sieťami sú na NEU len niekoľko snímok, čo je porovnateľné s vplyvom náhody (iný seed). Väčšina chýb pripadá na slabo kontrastné inklúzie, ktoré zle zaraďujú viaceré siete.
