#!/usr/bin/env bash
# I6 (b) en WSL de Pixilate, con el muestreador del CPU corriendo en Windows (trabajo `cpu`).
# Uso: bash pixilate/i6b_correr.sh [esperar|gqa|d|inferencia]...   (sin argumentos: esperar gqa inferencia)
# Fase (d): bash pixilate/i6b_correr.sh esperar d inferencia
# `gqa` entrena d384 y d512 con kv ∈ {2, 1} a 75M tokens (reanudable); `inferencia` mide e_inf de
# las 5 MHA de 200M y las 4 GQA. `esperar` es el de I5b: paquete < 45 W y sin pg_dump.
set -euo pipefail
cd /mnt/c/Users/Pixilate2/Desktop/Personal/iroFactory/31.FLOPs-Information-Criterion
PY="$HOME/venvs/jic/bin/python -W ignore"
export USE_HUB_KERNELS=NO
for paso in ${@:-esperar gqa inferencia}; do
  case $paso in
    esperar) bash pixilate/i5b_correr.sh esperar ;;
    gqa) $PY pixilate/i6_llm.py barrido --plan gqa ;;
    d) $PY pixilate/i6_llm.py barrido --plan d ;;
    inferencia) $PY pixilate/i6_inferencia.py ;;
  esac
done
