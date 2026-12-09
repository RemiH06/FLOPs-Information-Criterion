#!/usr/bin/env bash
# I6 (a) en WSL de Pixilate: espera a que termine I5b (su log de job.ps1 marca "[bakery] fin"),
# prepara TinyStories y corre el barrido hasta la hora límite. Reanudable: relanzar sigue donde iba.
# Uso: bash pixilate/i6_correr.sh [HH:MM]   (default 09:00)
set -euo pipefail
cd /mnt/c/Users/Pixilate2/Desktop/Personal/iroFactory/31.FLOPs-Information-Criterion
P="$HOME/venvs/jic/bin/python -W ignore pixilate/i6_llm.py"
LOG_I5B=/mnt/c/Users/Pixilate2/bakery-jobs/i5b.log
while [ -f "$LOG_I5B" ] && ! grep -q "\[bakery\] fin" "$LOG_I5B"; do sleep 60; done
echo "$(date +%H:%M) I5b terminó (o no hay log): arranca I6"
$P preparar
$P barrido --hasta "${1:-09:00}"
