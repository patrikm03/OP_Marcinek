#!/bin/sh
# Všetky behy použité vo výsledkoch. Spúšťaj z priečinka projektu s aktivovaným venv:
#     caffeinate -i sh vsetky_behy.sh        (caffeinate = Mac počas behu nezaspí)
# Každý beh uloží vykonaný notebook do vysledky/notebooky/ a výsledky do vysledky/<metóda>/...
# Ak niektorý beh zlyhá, skript pokračuje ďalším – chybu nájdeš vo vykonanom notebooku.
# SCORE a THRESHOLD sa tu skúšajú s vlastným RUN_TAG, lebo každý beh trénuje sieť znova
# (bez nového trénovania sa dajú vyskúšať len interaktívne – časti 7 až 10 v notebooku).
cd "$(dirname "$0")"

# FCDD
python spusti.py 03_fcdd
python spusti.py 03_fcdd SCORE=max RUN_TAG=max
python spusti.py 03_fcdd TRAIN_DEFECTS=0.01
python spusti.py 03_fcdd ANOMALIES=synteticke
python spusti.py 03_fcdd ANOMALIES=obe
python spusti.py 03_fcdd BACKBONE=ResNet18
python spusti.py 03_fcdd FEATURE_STRIDE=16

# autoenkóder
python spusti.py 02_autoenkoder
python spusti.py 02_autoenkoder SCORE=max RUN_TAG=max
python spusti.py 02_autoenkoder THRESHOLD=percentil RUN_TAG=percentil
python spusti.py 02_autoenkoder LOSS=ssim
python spusti.py 02_autoenkoder LATENT_DIM=32
python spusti.py 02_autoenkoder LATENT_DIM=512
python spusti.py 02_autoenkoder IMG_SIZE=256

# CNN – 5 backbonov na 3 datasetoch
for dataset in NEU GC10 CASTING; do
  for backbone in EfficientNetV2B0 ResNet18 ResNet50 MobileNetV2 MobileNetV3Large; do
    python spusti.py 01_cnn DATASET=$dataset BACKBONE=$backbone
  done
done

# porovnanie všetkých výsledkov
python spusti.py 04_porovnanie
