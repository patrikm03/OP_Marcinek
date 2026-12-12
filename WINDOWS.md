# Spustenie na Windows s NVIDIA GPU (WSL2)

TensorFlow využije NVIDIA GPU na Windows len cez WSL2.

## 1. Windows (raz)
PowerShell ako správca:

    nvidia-smi
    wsl --install -d Ubuntu-24.04

Reštart PC, potom si v okne Ubuntu nastav meno a heslo.
Pri chybe s virtualizáciou zapni v BIOSe Intel VT-x.

## 2. Ubuntu (raz)

    git clone -b windows-test https://github.com/patrikm03/OP_Marcinek.git ~/OP_Marcinek
    bash ~/OP_Marcinek/setup_wsl.sh

## 3. Používanie
Otvor Ubuntu, napíš `op` a Ctrl+klikni na odkaz `http://localhost:8888/lab?token=...`.
Ukončenie: Ctrl+C.

Súbory vo Windows Prieskumníkovi: `\\wsl$\Ubuntu-24.04\home\<meno>\OP_Marcinek`
