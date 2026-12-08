#!/usr/bin/env bash
# I5 completo en WSL de Pixilate: ajustes LoRA (se saltan si ya existe el adaptador), r̂ y energía.
# Uso: bash pixilate/i5_correr.sh [ajustes|riesgo|energia]...   (sin argumentos: los tres)
set -euo pipefail
cd /mnt/c/Users/Pixilate2/Desktop/Personal/iroFactory/31.FLOPs-Information-Criterion
P="$HOME/venvs/jic/bin/python -W ignore pixilate/i5_llm.py"
pasos=("${@:-ajustes riesgo energia}")
for paso in ${pasos[@]}; do
  case $paso in
    ajustes)
      for m in 0.5b 1.5b; do for n in 1000 8000; do
        [ -d "$HOME/jic-i5/$m-lora$n" ] && { echo "ya existe $m-lora$n"; continue; }
        $P ajustar --modelo $m --n $n
      done; done ;;
    riesgo) $P riesgo ;;
    energia) $P energia ;;
  esac
done
