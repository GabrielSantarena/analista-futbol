#!/usr/bin/env bash
# Mac / Linux: actualiza ligas, predicciones y dashboard.html
set -e
cd "$(dirname "$0")"
PY=python3
command -v $PY >/dev/null || { echo "Instalá Python 3.10+ desde https://www.python.org/downloads/"; exit 1; }
$PY -c "import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)" || { echo "Necesitás Python 3.10 o más nuevo"; exit 1; }
if [ ! -f .instalado ]; then
  echo "Instalando librerías (solo la primera vez)..."
  $PY -m pip install -r requirements-ligas.txt && touch .instalado
fi
$PY scripts/04_ligas.py
$PY scripts/05_exportar_html.py
( command -v open >/dev/null && open dashboard.html ) || ( command -v xdg-open >/dev/null && xdg-open dashboard.html ) || echo "Abrí dashboard.html"
