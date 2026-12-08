# I2: mide e_inf de bert-mini con varios topes de potencia de la GPU.
# Corre en Windows como administrador (nvidia-smi -pl lo pide); la medición va en WSL.
# El tope vuelve al original al final aunque algo falle. 170 W se repite al final
# como control de deriva entre el inicio y el final de la sesión.
param([int[]]$Topes = @(170, 130, 100, 170))

$repo = '/mnt/c/Users/Pixilate2/Desktop/Personal/iroFactory/31.FLOPs-Information-Criterion'
$original = [double](nvidia-smi --query-gpu=power.limit --format=csv,noheader,nounits)
try {
    foreach ($t in $Topes) {
        nvidia-smi -pl $t | Out-Host
        wsl -d Debian -- bash -lc "cd $repo && ~/venvs/jic/bin/python -W ignore pixilate/i2_bert.py energia"
        if ($LASTEXITCODE -ne 0) { throw "energia falló con el tope $t W" }
    }
}
finally {
    nvidia-smi -pl $original | Out-Host
}
