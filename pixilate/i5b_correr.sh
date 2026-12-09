#!/usr/bin/env bash
# I5b en WSL de Pixilate (con el muestreador del CPU corriendo en Windows: trabajo `cpu`).
# Uso: bash pixilate/i5b_correr.sh [riesgo|energia]...   (sin argumentos: los dos)
set -euo pipefail
cd /mnt/c/Users/Pixilate2/Desktop/Personal/iroFactory/31.FLOPs-Information-Criterion
P="$HOME/venvs/jic/bin/python -W ignore pixilate/i5b_llm.py"
for paso in ${@:-riesgo energia}; do $P $paso; done
