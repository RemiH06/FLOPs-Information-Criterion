"""
I6 (a): LLMs chicos desde cero en TinyStories para la ley r̂(N, D), con E_train medido.

Cada corrida es un `LlamaConfig` de transformers entrenado una sola época sobre trozos
contiguos de `ctx` tokens en un orden barajado fijo: ningún trozo se repite, así que la
pérdida de cada lote antes de actualizar es la longitud de código precuencial de I3
(r̂_preq). Además r̂ de validación en fracciones fijas del entrenamiento.

Subcomandos (WSL de Pixilate; `--sin-energia` y `--device cpu` para probar sin GPU):
    preparar   baja TinyStories, entrena un BPE de 8192 y escribe train.bin y val.bin (uint16)
    entrenar   una corrida, reanudable desde su checkpoint
    barrido    el plan completo en orden de cómputo creciente, hasta la hora `--hasta`

E_train: energía de GPU (contador de NVML) solo en los pasos de entrenamiento, sin la
validación ni el guardado; el paquete del CPU se suma si corre el muestreador de I5b.
Todo se reanuda: relanzar el mismo comando sigue donde iba.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))

TRABAJO = Path(os.environ.get("JIC_I6", Path.home() / "jic-i6"))
SALIDA = Path(__file__).resolve().parent / "resultados" / "i6"
VOCAB = 8192
EOS = "<|eos|>"
CTX = 256
SEMILLA = 0
TOPE_VRAM = 0.6
N_VAL = 1_000_000          # tokens de validación (los primeros de val.bin)
FRACCIONES_VAL = (0.1, 0.25, 0.5, 0.75, 1.0)
CHECKPOINT_S = 600


# ---------------------------------------------------------------------------
# Datos


def preparar(args) -> None:
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download, list_repo_files
    from tokenizers import ByteLevelBPETokenizer

    TRABAJO.mkdir(parents=True, exist_ok=True)
    if (TRABAJO / "train.bin").exists() and (TRABAJO / "val.bin").exists():
        print("ya preparado")
        return
    repo = "roneneldan/TinyStories"
    archivos = [f for f in list_repo_files(repo, repo_type="dataset") if f.startswith("data/") and f.endswith(".parquet")]
    print("archivos:", archivos, flush=True)

    def textos(corte: str):
        for f in sorted(a for a in archivos if f"/{corte}-" in a):
            ruta = hf_hub_download(repo, f, repo_type="dataset")
            for lote in pq.ParquetFile(ruta).iter_batches(batch_size=10_000, columns=["text"]):
                n = 0
                for t in lote.column(0).to_pylist():
                    if t and t.strip():
                        yield t.strip()
                        n += 1
                        if args.muestra and n >= args.muestra:
                            return

    ruta_tok = TRABAJO / "tokenizer.json"
    if not ruta_tok.exists():
        muestra = []
        for t in textos("train"):
            muestra.append(t)
            if len(muestra) >= args.n_tokenizador:
                break
        tok = ByteLevelBPETokenizer()
        tok.train_from_iterator(muestra, vocab_size=VOCAB, min_frequency=2, special_tokens=[EOS])
        tok.save(str(ruta_tok))
        print(f"tokenizador: {tok.get_vocab_size()} piezas con {len(muestra)} historias", flush=True)
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(ruta_tok))
    eos = tok.token_to_id(EOS)
    for corte, nombre in (("validation", "val"), ("train", "train")):
        tmp = TRABAJO / f"{nombre}.bin.tmp"
        n_tok, n_his, buf = 0, 0, []
        with tmp.open("wb") as fh:
            def volcar():
                nonlocal n_tok
                for e in tok.encode_batch(buf):
                    a = np.array(e.ids + [eos], dtype=np.uint16)
                    fh.write(a.tobytes())
                    n_tok += len(a)
            for t in textos(corte):
                buf.append(t)
                n_his += 1
                if len(buf) == 20_000:
                    volcar()
                    buf = []
            if buf:
                volcar()
        os.replace(tmp, TRABAJO / f"{nombre}.bin")
        print(f"{nombre}: {n_his} historias, {n_tok / 1e6:.1f}M tokens ({n_tok / n_his:.0f} por historia)", flush=True)


def tokens(nombre: str) -> np.memmap:
    return np.memmap(TRABAJO / f"{nombre}.bin", dtype=np.uint16, mode="r")


# ---------------------------------------------------------------------------
# Modelo y plan


@dataclass(frozen=True)
class Corrida:
    capas: int
    d: int
    cabezas: int
    kv: int
    tokens: int
    mlp: float = 8 / 3
    lote: int = 128          # secuencias de CTX tokens por paso
    micro: int = 64

    @property
    def nombre(self) -> str:
        kv = "" if self.kv == self.cabezas else f"-kv{self.kv}"
        return f"L{self.capas}-d{self.d}-h{self.cabezas}{kv}-D{self.tokens // 1_000_000}M"

    @property
    def intermedio(self) -> int:
        return int(round(self.mlp * self.d / 32)) * 32

    @property
    def lr(self) -> float:
        return 1.5e-3 * math.sqrt(512 / self.d)


TAMANOS = [(4, 128), (6, 192), (8, 256), (8, 384), (8, 512)]
TOKENS_PLAN = [25_000_000, 75_000_000, 200_000_000]


def plan(cual: str = "a") -> list[Corrida]:
    """
    "a": rejilla de 5 tamaños × 3 cantidades de tokens (MHA). "gqa" (fase b): d384 y d512 con
    kv ∈ {2, 1} a 75M tokens, para comparar r̂ y E_train contra sus MHA de 75M. "d": la validación
    de la fase (c) (ver `i6_eleccion.py`). En orden de cómputo.
    """
    if cual == "gqa":
        cs = [Corrida(8, d, d // 64, kv, 75_000_000) for d in (384, 512) for kv in (2, 1)]
    elif cual == "d":
        cs = [
            Corrida(4, 256, 4, 2, 100_000_000),    # elegida por (c) con B ≈ 91 kJ
            Corrida(4, 256, 4, 4, 200_000_000),    # elegida con B ≈ 186 kJ
            Corrida(6, 384, 6, 2, 100_000_000),    # su rival, otra forma, a 0.006 nats
            Corrida(8, 384, 6, 2, 200_000_000),    # GQA a 200M, a la par de las MHA
            Corrida(8, 512, 8, 1, 200_000_000),
            Corrida(12, 768, 12, 12, 200_000_000, micro=32),  # ~85M: fija α de la ley (~3 h)
        ]
    else:
        cs = [Corrida(l, d, max(2, d // 64), max(2, d // 64), t) for l, d in TAMANOS for t in TOKENS_PLAN]
    return sorted(cs, key=lambda c: flops_por_token(c) * c.tokens)


def construir(c: Corrida, ctx_max: int = CTX):
    from transformers import LlamaConfig, LlamaForCausalLM

    cfg = LlamaConfig(vocab_size=VOCAB, hidden_size=c.d, intermediate_size=c.intermedio, num_hidden_layers=c.capas,
                      num_attention_heads=c.cabezas, num_key_value_heads=c.kv, max_position_embeddings=ctx_max,
                      tie_word_embeddings=True, attn_implementation="sdpa")
    torch.manual_seed(SEMILLA)
    return LlamaForCausalLM(cfg)


def parametros(c: Corrida) -> tuple[int, int]:
    """(sin embeddings, total). Con pesos atados, la cabeza de salida es la misma matriz que la entrada."""
    m = construir(c)
    total = sum(p.numel() for p in m.parameters())
    return total - VOCAB * c.d, total


def flops_por_token(c: Corrida) -> float:
    """Kaplan et al. (2020): 6·N por token (con la proyección de salida) más la atención, 6·L·ctx·d."""
    kv = c.kv * c.d // c.cabezas
    n = c.capas * (2 * c.d * c.d + 2 * c.d * kv + 3 * c.d * c.intermedio) + VOCAB * c.d
    return 6 * n + 6 * c.capas * CTX * c.d


# ---------------------------------------------------------------------------
# Entrenamiento


def lr_en(c: Corrida, paso: int, pasos: int) -> float:
    calentar = max(50, pasos // 50)
    if paso < calentar:
        return c.lr * (paso + 1) / calentar
    x = (paso - calentar) / max(1, pasos - calentar)
    return c.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * x)))


def perdida(m, x: torch.Tensor, y: torch.Tensor, device: str) -> torch.Tensor:
    """Suma de nats del lote (no la media): para sumar exacto entre micro-lotes."""
    ctx = torch.autocast(device, dtype=torch.bfloat16) if device == "cuda" else nullcontext()
    with ctx:
        logits = m(input_ids=x).logits
    return F.cross_entropy(logits.float().view(-1, VOCAB), y.reshape(-1), reduction="sum")


@torch.no_grad()
def validar(m, val: np.ndarray, device: str, micro: int) -> float:
    m.eval()
    n = (min(len(val), N_VAL) - 1) // CTX
    total = 0.0
    for i in range(0, n, micro):
        idx = np.arange(i, min(n, i + micro))
        x, y = lote(val, idx, device)
        total += perdida(m, x, y, device).item()
    m.train()
    return total / (n * CTX)


def lote(datos: np.ndarray, idx: np.ndarray, device: str) -> tuple[torch.Tensor, torch.Tensor]:
    a = np.stack([datos[i * CTX: i * CTX + CTX + 1] for i in idx]).astype(np.int64)
    t = torch.from_numpy(a).to(device, non_blocking=True)
    return t[:, :-1], t[:, 1:]


class Medidor:
    """Acumula Joules de GPU (y del paquete del CPU si hay muestreador) por tramos."""

    def __init__(self, activo: bool) -> None:
        self.activo = activo
        self.cpu = None
        if activo:
            try:
                from i5b_cpu import cpu_joules

                cpu_joules()
                self.cpu = cpu_joules
            except Exception as e:  # sin muestreador: solo GPU
                print(f"sin paquete del CPU ({e})", flush=True)

    def tramo(self):
        if not self.activo:
            return nullcontext(None)
        from jic import measure_gpu_energy

        return measure_gpu_energy()

    def cpu_ahora(self):
        try:
            return self.cpu() if self.cpu else None
        except Exception:
            return None


def entrenar(c: Corrida, args, hasta: datetime | None = None) -> bool:
    """Devuelve True si la corrida terminó; False si se detuvo por la hora límite."""
    carpeta = TRABAJO / "corridas" / c.nombre
    hecho = carpeta / "resultado.json"
    if hecho.exists():
        print(f"{c.nombre}: ya terminada", flush=True)
        return True
    carpeta.mkdir(parents=True, exist_ok=True)
    device = args.device
    if device == "cuda":
        torch.cuda.set_per_process_memory_fraction(TOPE_VRAM)
        torch.backends.cuda.matmul.allow_tf32 = True
    train, val = tokens("train"), tokens("val")
    n_trozos = (len(train) - 1) // CTX
    pasos = c.tokens // (c.lote * CTX)
    if pasos * c.lote > n_trozos:
        raise ValueError(f"{c.nombre}: pide {pasos * c.lote} trozos y hay {n_trozos} (más de una época)")
    orden = np.random.default_rng(SEMILLA).permutation(n_trozos)[: pasos * c.lote]
    m = construir(c).to(device)
    opt = torch.optim.AdamW(m.parameters(), lr=c.lr, betas=(0.9, 0.95), weight_decay=0.1,
                            fused=device == "cuda")
    med = Medidor(not args.sin_energia)
    ck = carpeta / "ckpt.pt"
    if ck.exists():
        s = torch.load(ck, map_location=device, weights_only=False)
        m.load_state_dict(s["modelo"])
        opt.load_state_dict(s["opt"])
        estado = s["estado"]
        print(f"{c.nombre}: reanuda en el paso {estado['paso']} de {pasos}", flush=True)
    else:
        estado = {"paso": 0, "preq_nats": 0.0, "j_gpu": 0.0, "s_gpu": 0.0, "j_cpu": 0.0, "s_cpu": 0.0,
                  "curva": [], "p_idle": None, "inicio": datetime.now().isoformat(timespec="seconds")}
    if estado["p_idle"] is None and med.activo:
        from jic import idle_power

        time.sleep(10)
        estado["p_idle"] = idle_power(15).mean_watts
    sin_emb, total = parametros(c)
    print(f"{c.nombre}: N {sin_emb / 1e6:.2f}M sin embeddings ({total / 1e6:.2f}M total), {pasos} pasos, "
          f"lr {c.lr:.2e}, P_idle {estado['p_idle']}", flush=True)
    marcas = {max(1, round(f * pasos)) for f in FRACCIONES_VAL}
    m.train()
    t_ck = time.monotonic()
    while estado["paso"] < pasos:
        # Un tramo de energía: hasta el próximo checkpoint, validación o fin.
        c0 = med.cpu_ahora()
        with med.tramo() as g:
            while estado["paso"] < pasos:
                p = estado["paso"]
                for grupo in opt.param_groups:
                    grupo["lr"] = lr_en(c, p, pasos)
                idx = orden[p * c.lote: (p + 1) * c.lote]
                nats = 0.0
                for j in range(0, c.lote, c.micro):
                    x, y = lote(train, idx[j: j + c.micro], device)
                    l = perdida(m, x, y, device)
                    (l / (c.lote * CTX)).backward()
                    nats += l.detach()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                estado["paso"] = p + 1
                nats = float(nats)
                estado["preq_nats"] += nats
                if not math.isfinite(nats):
                    raise FloatingPointError(f"{c.nombre}: pérdida no finita en el paso {p}")
                if estado["paso"] % 50 == 0 or estado["paso"] in marcas:
                    estado["curva"].append({"paso": estado["paso"], "tokens": estado["paso"] * c.lote * CTX,
                                            "perdida": nats / (c.lote * CTX), "val": None})
                if estado["paso"] in marcas or time.monotonic() - t_ck > CHECKPOINT_S \
                        or (hasta and datetime.now() >= hasta):
                    break
        c1 = med.cpu_ahora()
        if g is not None:
            estado["j_gpu"] += g.result.joules
            estado["s_gpu"] += g.result.seconds
        if c0 is not None and c1 is not None:
            estado["j_cpu"] += c1.joules - c0.joules
            estado["s_cpu"] += c1.t - c0.t
        if estado["paso"] in marcas:
            v = validar(m, val, device, c.micro)
            estado["curva"].append({"paso": estado["paso"], "tokens": estado["paso"] * c.lote * CTX,
                                    "perdida": None, "val": v})
            print(f"  {c.nombre} paso {estado['paso']}/{pasos}: r̂ val {v:.4f}, preq "
                  f"{estado['preq_nats'] / (estado['paso'] * c.lote * CTX):.4f}, "
                  f"{estado['j_gpu'] / 1e3:.1f} kJ GPU en {estado['s_gpu']:.0f} s", flush=True)
        tmp = carpeta / "ckpt.pt.tmp"
        torch.save({"modelo": m.state_dict(), "opt": opt.state_dict(), "estado": estado}, tmp)
        os.replace(tmp, ck)
        t_ck = time.monotonic()
        if hasta and datetime.now() >= hasta and estado["paso"] < pasos:
            print(f"{c.nombre}: hora límite en el paso {estado['paso']}; se reanuda al relanzar", flush=True)
            return False

    d_tokens = pasos * c.lote * CTX
    vals = [r["val"] for r in estado["curva"] if r["val"] is not None]
    fila = {"corrida": c.nombre, **asdict(c), "intermedio": c.intermedio, "lr": c.lr, "ctx": CTX, "vocab": VOCAB,
            "n_sin_emb": sin_emb, "n_total": total, "tokens_vistos": d_tokens,
            "flops": flops_por_token(c) * d_tokens, "r_val": vals[-1], "r_preq": estado["preq_nats"] / d_tokens,
            "joules_gpu": estado["j_gpu"], "seconds_gpu": estado["s_gpu"], "p_idle_gpu": estado["p_idle"],
            "dynamic_gpu": (estado["j_gpu"] - estado["p_idle"] * estado["s_gpu"]) if estado["p_idle"] else None,
            "joules_cpu": estado["j_cpu"] or None, "seconds_cpu": estado["s_cpu"] or None,
            "inicio": estado["inicio"], "fin": datetime.now().isoformat(timespec="seconds"),
            "gpu": torch.cuda.get_device_name() if device == "cuda" else device}
    SALIDA.mkdir(parents=True, exist_ok=True)
    escribir_fila(SALIDA / "corridas.csv", fila)
    with (SALIDA / f"curva_{c.nombre}.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["paso", "tokens", "perdida", "val"])
        w.writeheader()
        w.writerows(estado["curva"])
    torch.save(m.state_dict(), carpeta / "modelo.pt")
    hecho.write_text(json.dumps(fila, indent=1))
    ck.unlink()
    print(f"{c.nombre}: listo. r̂ val {fila['r_val']:.4f}, preq {fila['r_preq']:.4f}, "
          f"{fila['joules_gpu'] / 1e3:.1f} kJ GPU, {fila['seconds_gpu'] / 60:.1f} min", flush=True)
    return True


def escribir_fila(ruta: Path, fila: dict) -> None:
    nuevo = not ruta.exists()
    with ruta.open("a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(fila))
        if nuevo:
            w.writeheader()
        w.writerow(fila)


def barrido(args) -> None:
    hasta = None
    if args.hasta:
        h, mi = map(int, args.hasta.split(":"))
        hasta = datetime.now().replace(hour=h, minute=mi, second=0, microsecond=0)
        if hasta <= datetime.now():
            hasta += timedelta(days=1)
    corridas = plan(args.plan)
    if args.solo:
        corridas = [c for c in corridas if c.nombre in args.solo]
    for c in corridas:
        print(f"plan: {c.nombre:22} {flops_por_token(c) * c.tokens:.2e} FLOPs", flush=True)
    for c in corridas:
        if hasta and datetime.now() >= hasta:
            print(f"hora límite {hasta:%H:%M}: se detiene el barrido", flush=True)
            return
        if not entrenar(c, args, hasta):
            return
        if args.device == "cuda":
            torch.cuda.empty_cache()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cuda")
    p.add_argument("--sin-energia", action="store_true")
    sub = p.add_subparsers(dest="cmd", required=True)
    pr = sub.add_parser("preparar")
    pr.add_argument("--n-tokenizador", type=int, default=300_000, help="historias para entrenar el BPE")
    pr.add_argument("--muestra", type=int, default=0, help="historias por archivo (0 = todas); para probar")
    e = sub.add_parser("entrenar")
    for k in ("capas", "d", "cabezas", "kv", "tokens", "lote", "micro"):
        e.add_argument(f"--{k}", type=int, required=k in ("capas", "d", "tokens"))
    b = sub.add_parser("barrido")
    b.add_argument("--hasta", default=None, help="HH:MM: no seguir después de esa hora (checkpoint y salir)")
    b.add_argument("--solo", nargs="*", default=None, help="nombres de corridas del plan")
    b.add_argument("--plan", choices=["a", "gqa", "d"], default="a")
    args = p.parse_args()
    t0 = time.perf_counter()
    if args.cmd == "preparar":
        preparar(args)
    elif args.cmd == "entrenar":
        h = args.cabezas or max(2, args.d // 64)
        extra = {k: getattr(args, k) for k in ("lote", "micro") if getattr(args, k)}
        entrenar(Corrida(args.capas, args.d, h, args.kv or h, args.tokens, **extra), args)
    else:
        barrido(args)
    print(f"Duración: {time.perf_counter() - t0:.0f} s")


if __name__ == "__main__":
    main()
