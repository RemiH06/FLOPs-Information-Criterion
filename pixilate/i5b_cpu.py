"""
Energía del paquete del CPU (Ryzen 7 5700X de Pixilate) para I5b.

Windows no expone RAPL, pero el Zen 3 sí tiene el contador de energía del
paquete (MSR 0xC001029B, una estimación del SMU, no una medición eléctrica).
LibreHardwareMonitorLib lo lee con el driver PawnIO y entrega la potencia como
ΔE/Δt entre dos `Update()`; sumar P·Δt con los mismos Δt reproduce el contador.

Dos lados, porque la carga corre en WSL y el contador solo se lee en Windows:

    muestrear   (Windows, administrador, pythonnet) cada 50 ms escribe
                "t_unix joules_acumulados watts" en ARCHIVO, reemplazándolo.
    cpu_joules  (WSL) lee ARCHIVO y extrapola con la última potencia hasta
                ahora; falla si la última muestra tiene más de 1 s.

    python pixilate/i5b_cpu.py muestrear [--segundos N]   # en Windows
    python pixilate/i5b_cpu.py leer                       # prueba desde WSL
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

LHM = Path(r"C:\Users\Pixilate2\tools\lhm")
ARCHIVO_WIN = Path(r"C:\Users\Pixilate2\jic-cpu\paquete.txt")
ARCHIVO_WSL = Path("/mnt/c/Users/Pixilate2/jic-cpu/paquete.txt")
PERIODO = 0.05
MAX_EDAD = 1.0


def muestrear(segundos: float | None) -> None:
    import clr  # pythonnet

    sys.path.append(str(LHM))
    clr.AddReference("LibreHardwareMonitorLib")
    from LibreHardwareMonitor.Hardware import Computer, HardwareType, SensorType

    pc = Computer()
    pc.IsCpuEnabled = True
    pc.Open()
    cpu = next(h for h in pc.Hardware if h.HardwareType == HardwareType.Cpu)
    cpu.Update()
    potencias = [s for s in cpu.Sensors if s.SensorType == SensorType.Power]
    print("sensores de potencia: " + ", ".join(f"{s.Name}={s.Value}" for s in potencias), flush=True)
    paquete = next(s for s in potencias if s.Name == "Package")
    ARCHIVO_WIN.parent.mkdir(parents=True, exist_ok=True)
    tmp = ARCHIVO_WIN.with_suffix(".tmp")
    joules, t_prev = 0.0, time.time()
    fin = None if segundos is None else time.monotonic() + segundos
    n = 0
    try:
        while fin is None or time.monotonic() < fin:
            time.sleep(PERIODO)
            cpu.Update()
            t = time.time()
            w = float(paquete.Value or 0.0)
            joules += w * (t - t_prev)
            t_prev = t
            tmp.write_text(f"{t:.4f} {joules:.4f} {w:.3f}\n")
            for _ in range(20):  # WSL puede tener el archivo abierto un instante
                try:
                    os.replace(tmp, ARCHIVO_WIN)
                    break
                except PermissionError:
                    time.sleep(0.002)
            n += 1
            if n == 20 and joules == 0.0:
                raise RuntimeError("Paquete en 0 W: falta el driver PawnIO o no se corrió como administrador.")
            if n % 1200 == 0:
                print(f"{time.strftime('%H:%M:%S')}  {w:.1f} W  {joules / 1e3:.1f} kJ", flush=True)
    finally:
        pc.Close()


@dataclass(frozen=True)
class LecturaCPU:
    joules: float
    t: float
    watts: float
    edad: float  # segundos desde la última muestra


def cpu_joules(archivo: Path = ARCHIVO_WSL) -> LecturaCPU:
    """Joules acumulados del paquete ahora (extrapolados desde la última muestra)."""
    for _ in range(20):
        partes = archivo.read_text().split()
        if len(partes) == 3:
            break
        time.sleep(0.005)  # leído a medio reemplazo
    t, j, w = map(float, partes)
    ahora = time.time()
    edad = ahora - t
    if not -0.2 < edad < MAX_EDAD:
        raise RuntimeError(f"Muestra del CPU con {edad:.2f} s de edad: ¿corre el muestreador? ¿reloj de WSL?")
    return LecturaCPU(j + w * max(edad, 0.0), ahora, w, edad)


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("muestrear")
    m.add_argument("--segundos", type=float, default=None)
    sub.add_parser("leer")
    args = p.parse_args()
    if args.cmd == "muestrear":
        muestrear(args.segundos)
    else:
        a = cpu_joules()
        time.sleep(5)
        b = cpu_joules()
        print(f"edad {a.edad * 1e3:.0f} y {b.edad * 1e3:.0f} ms; {b.joules - a.joules:.1f} J en "
              f"{b.t - a.t:.2f} s = {(b.joules - a.joules) / (b.t - a.t):.1f} W")


if __name__ == "__main__":
    main()
