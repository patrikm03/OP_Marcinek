#!/usr/bin/env bash
# Všetky behy použité vo výsledkoch – stačí jeden príkaz v priečinku projektu:
#     bash vsetky_behy.sh
# Skript sám aktivuje prostredie (~/venvs/op), vypne bežiaci Jupyter (uvoľní pamäť GPU)
# a celý výpis uloží aj do behy.log. Na Macu: caffeinate -i bash vsetky_behy.sh (Mac nezaspí).
# Každý beh uloží vykonaný notebook do vysledky/notebooky/ a výsledky do vysledky/<metóda>/...
# Ak niektorý beh zlyhá, skript pokračuje ďalším – chybu nájdeš vo vykonanom notebooku.
# SCORE a THRESHOLD sa tu skúšajú s vlastným RUN_TAG, lebo každý beh trénuje sieť znova
# (bez nového trénovania sa dajú vyskúšať len interaktívne – časti 7 až 10 v notebooku).
cd "$(dirname "$0")" || exit 1

if [ -z "$VIRTUAL_ENV" ] && [ -f "$HOME/venvs/op/bin/activate" ]; then
  . "$HOME/venvs/op/bin/activate"
fi

if pgrep -f "jupyter-lab|ipykernel_launcher" > /dev/null; then
  echo "Vypínam bežiaci Jupyter, aby neblokoval pamäť GPU..."
  pkill -f "jupyter-lab|ipykernel_launcher"
  sleep 3
fi

export TF_CPP_MIN_LOG_LEVEL=1          # bez informačných hlásení TensorFlow
export TF_FORCE_GPU_ALLOW_GROWTH=true  # pamäť GPU len podľa potreby

beh() { python spusti.py "$@"; }

{
  echo "Začiatok: $(date)"

  # FCDD
  beh 03_fcdd
  beh 03_fcdd SCORE=max RUN_TAG=max
  beh 03_fcdd TRAIN_DEFECTS=0.01
  beh 03_fcdd ANOMALIES=synteticke
  beh 03_fcdd ANOMALIES=obe
  beh 03_fcdd BACKBONE=ResNet18
  beh 03_fcdd FEATURE_STRIDE=16

  # autoenkóder
  beh 02_autoenkoder
  beh 02_autoenkoder SCORE=max RUN_TAG=max
  beh 02_autoenkoder THRESHOLD=percentil RUN_TAG=percentil
  beh 02_autoenkoder LOSS=ssim
  beh 02_autoenkoder LATENT_DIM=32
  beh 02_autoenkoder LATENT_DIM=512
  beh 02_autoenkoder IMG_SIZE=256

  # CNN – 5 backbonov na 3 datasetoch
  for dataset in NEU GC10 CASTING; do
    for backbone in EfficientNetV2B0 ResNet18 ResNet50 MobileNetV2 MobileNetV3Large; do
      beh 01_cnn DATASET=$dataset BACKBONE=$backbone
    done
  done

  # porovnanie všetkých výsledkov
  beh 04_porovnanie
  echo "Koniec: $(date)"
} 2>&1 | tee behy.log

echo "Hotových behov: $(grep -c '^Hotovo' behy.log), chýb: $(grep -c '^CHYBA' behy.log) (podrobnosti v behy.log)"
