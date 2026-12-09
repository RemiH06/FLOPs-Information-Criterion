#!/usr/bin/env bash
# I5b en WSL de Pixilate (con el muestreador del CPU corriendo en Windows: trabajo `cpu`).
# Uso: bash pixilate/i5b_correr.sh [esperar|riesgo|energia]...   (sin argumentos: los tres)
# `esperar`: hasta 60 min a que no haya pg_dump y el paquete del CPU marque < 45 W tres lecturas seguidas
# (tras un reinicio, Windows Update, el indexador y los respaldos de los contenedores tardan en soltarlo).
set -euo pipefail
cd /mnt/c/Users/Pixilate2/Desktop/Personal/iroFactory/31.FLOPs-Information-Criterion
PY="$HOME/venvs/jic/bin/python -W ignore"
esperar() {
  local ok=0
  for _ in $(seq 1 60); do
    w=$($PY pixilate/i5b_cpu.py leer | grep -o '= [0-9.]*' | tr -d '= ')
    if ! pgrep -x pg_dump >/dev/null && awk "BEGIN{exit !($w < 45)}"; then ok=$((ok + 1)); else ok=0; fi
    echo "$(date +%H:%M) paquete $w W, seguidas $ok"
    [ $ok -ge 3 ] && return 0
    sleep 55
  done
  echo "sigue alto tras 60 min: se corre igual (revisar P_idle en el CSV)"
}
for paso in ${@:-esperar riesgo energia}; do
  case $paso in
    esperar) esperar ;;
    *) $PY pixilate/i5b_llm.py $paso ;;
  esac
done
