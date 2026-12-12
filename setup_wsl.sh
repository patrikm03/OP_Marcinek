# Inštalácia prostredia vo WSL2 (Ubuntu 24.04) s NVIDIA GPU
# Spustenie: bash setup_wsl.sh
set -eo pipefail

PROJ_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="$HOME/venvs/op"
export PATH="$PATH:/usr/lib/wsl/lib"

echo "== 1/4 Kontrola GPU =="
if command -v nvidia-smi >/dev/null; then
  nvidia-smi
else
  echo "GPU nie je vo WSL viditeľné. Skontroluj NVIDIA ovládač vo Windows a v PowerShelli spusti: wsl --update"
  exit 1
fi

echo "== 2/4 Systémové balíky =="
sudo apt-get update
sudo apt-get install -y python3.12 python3.12-venv

echo "== 3/4 Virtuálne prostredie a knižnice (5-10 min) =="
python3.12 -m venv "$VENV_DIR"
"$VENV_DIR/bin/pip" install --upgrade pip
"$VENV_DIR/bin/pip" install -r "$PROJ_DIR/requirements.txt"

echo "== 4/4 Test GPU v TensorFlow =="
"$VENV_DIR/bin/python" - <<'EOF'
import tensorflow as tf
gpus = tf.config.list_physical_devices("GPU")
print("\nTensorFlow", tf.__version__)
print("GPU:", gpus if gpus else "ŽIADNE - beží len na CPU")
EOF

grep -q "alias op=" ~/.bashrc || echo "alias op='source $VENV_DIR/bin/activate && cd $PROJ_DIR && jupyter lab --no-browser'" >> ~/.bashrc

echo ""
echo "HOTOVO. Zavri a znova otvor Ubuntu a napíš: op"
