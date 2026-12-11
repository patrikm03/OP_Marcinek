"""Spustí notebook s inými nastaveniami bez úpravy samotného notebooku (pomocou papermill).

    python spusti.py 03_fcdd ANOMALIES=synteticke TRAIN_DEFECTS=0.01
    python spusti.py 01_cnn DATASET=GC10 BACKBONE=ResNet18

Zadané hodnoty sa vložia hneď za bunku Nastavenia, všetko ostatné ostane predvolené.
Vykonaný notebook aj s výstupmi sa uloží do vysledky/notebooky/, výsledky behu tam, kam ich
ukladá samotný notebook. Spúšťaj z aktivovaného prostredia (venv), papermill je v requirements.txt.
"""
import ast
import re
import sys
import tempfile
import time
from pathlib import Path

import nbformat
import papermill as pm

ROOT = Path(__file__).resolve().parent


def settings_cell(nb):
    # bunka Nastavenia = prvá kódová bunka, ktorá nastavuje DATASET alebo METRIC
    for cell in nb.cells:
        if cell.cell_type == "code" and re.search(r"^(DATASET|METRIC)\s*=", cell.source, re.M):
            return cell
    sys.exit("V notebooku sa nenašla bunka Nastavenia.")


def value(text):
    # 0.01 -> číslo, True -> bool, "NEU" alebo NEU -> text
    try:
        return ast.literal_eval(text)
    except (ValueError, SyntaxError):
        return text


if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
    sys.exit(__doc__)

name = sys.argv[1].removesuffix(".ipynb")
source = ROOT / f"{name}.ipynb"
if not source.exists():
    sys.exit(f"Notebook {source.name} neexistuje.")

params = {}
for arg in sys.argv[2:]:
    key, sep, val = arg.partition("=")
    if not sep:
        sys.exit(f"Argument '{arg}' musí mať tvar PARAMETER=hodnota.")
    params[key] = value(val)

nb = nbformat.read(source, as_version=4)
cell = settings_cell(nb)
known = {t.id for node in ast.parse(cell.source).body if isinstance(node, ast.Assign)
         for t in node.targets if isinstance(t, ast.Name)}
unknown = sorted(set(params) - known)
if unknown:
    sys.exit(f"Neznáme parametre: {', '.join(unknown)}\nMožnosti: {', '.join(sorted(known))}")
cell.metadata["tags"] = ["parameters"]          # sem papermill vloží zadané hodnoty

tag = "_".join(f"{k}-{v}" for k, v in params.items()) or "predvolene"
out = ROOT / "vysledky" / "notebooky" / f"{name}__{re.sub(r'[^A-Za-z0-9._-]', '', tag)}.ipynb"
out.parent.mkdir(parents=True, exist_ok=True)

print(f"Spúšťam {source.name} {' '.join(sys.argv[2:])}".rstrip())
t0 = time.time()
with tempfile.TemporaryDirectory() as tmp:
    tagged = Path(tmp) / source.name
    nbformat.write(nb, str(tagged))
    try:
        pm.execute_notebook(str(tagged), str(out), parameters=params, cwd=str(ROOT))
    except pm.PapermillExecutionError as e:
        sys.exit(f"CHYBA v {source.name}: {e.ename}: {e.evalue}\nPozri vykonaný notebook: {out}")
print(f"Hotovo za {(time.time() - t0) / 60:.1f} min -> {out.relative_to(ROOT)}")
