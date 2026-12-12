# Detekcia defektov – porovnanie metód hlbokého učenia

> **Vetva `vysledky`** – okrem kódu obsahuje aj výsledky všetkých behov (priečinok `vysledky/`, bez natrénovaných modelov). Prehľad s tabuľkami a obrázkami je v [VYSLEDKY.md](VYSLEDKY.md).

Odborná prax na Ústave robotiky a kybernetiky FEI STU v Bratislave – materiály k predmetu Hlboké neurónové siete.
Autor: Bc. Patrik Marcinek, vedúci: Ing. Slavomír Kajan, PhD.

Notebooky ukazujú, ako klasifikovať a detegovať povrchové defekty tromi prístupmi: konvolučnou neurónovou sieťou (CNN), autoenkóderom a metódou FCDD. Každý notebook obsahuje vysvetlenie postupu a tabuľku parametrov – čo robia a v akom rozsahu sa bežne používajú.

| notebook | metóda
|---|---|
| `01_cnn.ipynb` [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/patrikm03/OP_Marcinek/blob/main/01_cnn.ipynb) | CNN s transfer learningom, 5 predtrénovaných sietí na výber, Grad-CAM
| `02_autoenkoder.ipynb` [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/patrikm03/OP_Marcinek/blob/main/02_autoenkoder.ipynb) | konvolučný autoenkóder na datasete CASTING (učí sa iba na bezchybných vzorkách), skóre anomálie, prah, mapy chyby
| `03_fcdd.ipynb` [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/patrikm03/OP_Marcinek/blob/main/03_fcdd.ipynb) | FCDD (Fully Convolutional Data Description) na datasete CASTING – mapa anomálie, skutočné alebo syntetické anomálie pri učení, 6 predtrénovaných sietí na výber
| `04_porovnanie.ipynb` [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/patrikm03/OP_Marcinek/blob/main/04_porovnanie.ipynb) | porovnanie všetkých troch metód na CASTINGu a backbonov CNN na všetkých datasetoch – nič netrénuje, iba načíta uložené výsledky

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
2. **Runtime → Change runtime type → T4 GPU.** (mal by to byť default)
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
- **Windows s NVIDIA GPU** – TensorFlow používa GPU len vo WSL2, priamo vo Windows beží na CPU. Inštalácia je v návode [WINDOWS.md](WINDOWS.md) (skript `setup_wsl.sh`).
- **Linux s NVIDIA GPU** – `pip install -r requirements.txt` nainštaluje TensorFlow s podporou CUDA.

### Z príkazového riadka (bez úpravy notebooku)
Notebook sa dá spustiť aj s inými nastaveniami bez prepisovania bunky *Nastavenia*. Skript `spusti.py` (cez [papermill](https://papermill.readthedocs.io)) vloží zadané hodnoty hneď za ňu a ostatné nechá predvolené:

```bash
python spusti.py 03_fcdd ANOMALIES=synteticke
python spusti.py 01_cnn DATASET=GC10 BACKBONE=ResNet18
```

Vykonaný notebook aj s výstupmi sa uloží do `vysledky/notebooky/`. Všetky behy použité vo výsledkoch spustí naraz `bash vsetky_behy.sh` – skript sám aktivuje prostredie `~/venvs/op` a výpis uloží aj do `behy.log`. Na Macu najlepšie `caffeinate -i bash vsetky_behy.sh`, aby počítač počas behu nezaspal.

Výsledky sa ukladajú do priečinka `vysledky/` – pri CNN do `vysledky/cnn/<dataset>/<backbone>/` (model, metriky, grafy, Grad-CAM), pri autoenkóderi a FCDD do `vysledky/autoenkoder/casting/<beh>/` a `vysledky/fcdd/casting/<beh>/` (model a pre každé vyhodnotenie podpriečinok s metrikami a grafmi). Posledná bunka každého notebooku porovná všetky doterajšie behy v tabuľke. Notebook `04_porovnanie.ipynb` spojí výsledky všetkých metód – výsledky z Colabu (`vysledky.zip`) stačí skopírovať vedľa notebookov, netreba ich rozbaľovať.

## Postup od nuly – ako získať všetky výsledky

Na gite je iba kód. Výsledky (`vysledky/`, `*.zip`) sú v `.gitignore` a dajú sa kedykoľvek vygenerovať znova. Najrýchlejšie je spustiť všetky behy naraz príkazom `bash vsetky_behy.sh` (pozri vyššie), postup po jednom:

0. **Príprava.** Notebooky spusti v Colabe alebo si priprav prostredie podľa časti [Spustenie](#spustenie) (lokálne najprv `git clone https://github.com/patrikm03/OP_Marcinek.git`). Všetky behy rob na jednom prostredí, ideálne v Colabe – inak sa nedajú porovnávať časy trénovania a výsledky sa medzi Macom a Colabom mierne líšia.
   - V každom notebooku meníš **iba bunku *Nastavenia*** a potom dáš **Run all**. Jeden beh = jedna kombinácia nastavení.
   - V Colabe sa na konci behu stiahne `vysledky.zip` so všetkými behmi z danej relácie. Zipy si odkladaj do jedného priečinka (ak sa prehliadač spýta na viacnásobné sťahovanie, povoľ ho).
1. **`01_cnn.ipynb` – CNN (učenie s učiteľom)**
   - `NEU`: všetkých 5 backbonov – porovnanie sietí (v Colabe asi 1,5 min na beh),
   - `GC10`: aspoň 1–2 backbony – ťažší dataset, prvý beh si navyše vyreže výrezy okolo defektov,
   - `CASTING`: aspoň 1 backbone (napr. `ResNet18`, asi 4,5 min) – referencia pre porovnanie s autoenkóderom a FCDD.
2. **`02_autoenkoder.ipynb` – autoenkóder (CASTING, učenie bez defektov)**
   - predvolené nastavenie (2–4 min),
   - bez nového trénovania: `SCORE = "max"` alebo `THRESHOLD = "percentil"` – spusti bunku *Nastavenia* a potom postupne bunky v častiach 7 až 10,
   - voliteľne nový tréning: `LOSS = "ssim"`, `IMG_SIZE = 256`, iný `LATENT_DIM`.
3. **`03_fcdd.ipynb` – FCDD (CASTING)**
   - predvolené nastavenie – 150 skutočných defektov pri učení,
   - `TRAIN_DEFECTS = 0.01` – 30 defektov,
   - `ANOMALIES = "synteticke"` – žiadny skutočný defekt, iba umelé škvrny.
4. **`04_porovnanie.ipynb` – porovnanie všetkých metód**
   - lokálne: zipy z Colabu skopíruj vedľa notebookov (nerozbaľovať) a daj **Run all**; behy v priečinku `vysledky/` načíta tiež,
   - v Colabe: notebook si zipy vypýta na nahranie a na konci stiahne `porovnanie.zip`,
   - tabuľky a grafy sa uložia do `vysledky/porovnanie/`.
5. **Dokumentácia** – tabuľky a grafy zo `04_porovnanie` a obrázky z jednotlivých behov (priebehy trénovania, kontingenčné matice, Grad-CAM, mapy chyby a mapy anomálie).

## Výsledky

Všetkých 29 behov (15× CNN, 7× autoenkóder, 7× FCDD) prebehlo s rovnakým kódom na jednom počítači: NVIDIA GeForce RTX 4080 SUPER (16 GB), Windows + WSL2 (Ubuntu 24.04), TensorFlow 2.22, seed 42, príkazom `bash vsetky_behy.sh`. Podrobný opis všetkých behov, obrázky a vykonané notebooky sú vo vetve [`vysledky`](https://github.com/patrikm03/OP_Marcinek/blob/vysledky/VYSLEDKY.md).

### CASTING – porovnanie metód

Testovacia množina 715 snímok (262 OK, 453 defektov), pri každej metóde najlepší beh.

| metóda | model | označené defekty pri učení | presnosť | F1 (defekt) | AUROC | prehliadnuté defekty | falošné poplachy | trénovanie |
|---|---|---|---|---|---|---|---|---|
| CNN | MobileNetV3Large | 3 006 | 99,86 % | 0,9989 | – | 0 | 1 | 1,2 min |
| autoenkóder | latentný priestor 32 | 0 | 99,72 % | 0,9978 | 0,9988 | 0 | 2 | 0,9 min |
| FCDD | VGG16, 150 skutočných defektov | 150 | 99,44 % | 0,9956 | 0,9981 | 3 | 1 | 0,1 min |

Všetky tri metódy robia na CASTING-u len 1 až 4 chyby, hoci CNN sa učí na 3 006 označených defektoch, FCDD na 150 a autoenkóder iba na bezchybných snímkach. Autoenkóder a FCDD však nastavujú prah na kalibračnej množine, v ktorej sú aj defekty (288 OK + 752 defektov). Všetky tri vedia ukázať, kde na snímke je defekt: CNN cez Grad-CAM, autoenkóder cez mapu chyby rekonštrukcie a FCDD priamo cez mapu anomálie. Výsledok silno závisí od nastavenia – napr. FCDD iba so syntetickými anomáliami alebo autoenkóder s prahom z percentilu urobia vyše 100 chýb (pozri vetvu `vysledky`). Časy trénovania ber len orientačne – ten istý tréning FCDD trval raz 6 s a pri opakovaní 26 s.

### CNN – presnosť backbonov

| backbone | NEU (360 snímok) | GC10 (713 výrezov) | CASTING (715 snímok) | parametre |
|---|---|---|---|---|
| EfficientNetV2B0 | 99,72 % | 89,20 % | 99,58 % | 5,9 mil. |
| ResNet18 | 97,50 % | 86,40 % | 99,58 % | 11,2 mil. |
| ResNet50 | 96,67 % | 88,92 % | 99,58 % | 23,6 mil. |
| MobileNetV2 | 99,72 % | 86,96 % | 99,72 % | 2,3 mil. |
| MobileNetV3Large | 99,17 % | 88,50 % | 99,86 % | 3,0 mil. |

NEU a CASTING sú pre CNN ľahké – rozdiely medzi sieťami sú len niekoľko snímok a na inom počítači či s inou verziou TensorFlow vychádzajú trochu inak. GC10 je výrazne ťažší (10 tried, niektoré majú len málo snímok), presnosť je 86–89 %.
