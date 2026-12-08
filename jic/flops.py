"""
Conteo de FLOPs (extra "torch").

Los FLOPs ya no entran a la fórmula de JIC: alimentan el modelo físico de
energía (e_flop·FLOPs + e_byte·bytes + P_static·t) y sirven para comparar
contra la energía medida. Se usa el contador nativo de PyTorch en vez de un
interceptor propio.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Callable, Mapping


@dataclass(frozen=True)
class FlopCount:
    total: int
    by_operator: Mapping[str, int]


def count_torch_flops(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> FlopCount:
    """
    FLOPs de `fn(*args, **kwargs)` con `torch.utils.flop_counter.FlopCounterMode`.
    Cuenta lo que se ejecuta dentro: para incluir el backward, que `fn` lo
    llame (p. ej. `lambda: loss_fn(model(x), y).backward()`). Solo ve
    operaciones con fórmula registrada (matmul, conv, atención); las
    elementales no suman.
    """
    from torch.utils.flop_counter import FlopCounterMode

    with FlopCounterMode(display=False) as counter:
        fn(*args, **kwargs)
    by_op = counter.get_flop_counts().get("Global", {})
    return FlopCount(
        total=int(counter.get_total_flops()),
        by_operator={str(op): int(n) for op, n in by_op.items()},
    )


def sparse_linear_flops(nnz: int, n_outputs: int = 1) -> int:
    """
    FLOPs de X·W con X disperso: 2 por cada no cero y salida (una
    multiplicación y una suma). `nnz` es el de un ejemplo o el de todo el lote
    (p. ej. `X_csr.nnz`). FlopCounterMode no cuenta matmuls dispersos.
    """
    if nnz < 0 or n_outputs < 0:
        raise ValueError("nnz y n_outputs deben ser >= 0.")
    return 2 * nnz * n_outputs


@dataclass(frozen=True)
class ByteCount:
    total: int
    by_operator: Mapping[str, int]
    operations: int  # operaciones que mueven datos; aproxima los lanzamientos de kernel


# Operaciones que no mueven datos aunque reciban tensores, y las que leen de su
# primera entrada solo las filas que escriben (una tabla de embeddings no se lee entera).
_SIN_TRAFICO = {"empty", "empty_like", "empty_strided", "new_empty", "new_empty_strided", "detach", "lift_fresh"}
_SOLO_ESCRIBEN = {"zeros_like", "ones_like", "full_like", "randn_like", "rand_like", "zero_", "fill_", "zeros", "ones", "full"}
_RECOLECTAN = {"embedding", "index_select", "gather"}


def _tensor_bytes(t) -> int:
    # Un tensor expandido (stride 0) ocupa su almacenamiento, no numel × tamaño;
    # una rebanada ocupa numel × tamaño, no todo el almacenamiento.
    return min(t.numel() * t.element_size(), t.untyped_storage().nbytes())


def _bytes_of(tree) -> int:
    import torch
    from torch.utils._pytree import tree_flatten

    return sum(_tensor_bytes(x) for x in tree_flatten(tree)[0] if isinstance(x, torch.Tensor))


def _alias(out, entradas) -> bool:
    """La salida es una entrada tal cual (p. ej. dropout en eval): no se movió nada."""
    import torch
    from torch.utils._pytree import tree_flatten

    ptr = lambda t: t.untyped_storage().data_ptr()
    ins = {ptr(x) for x in tree_flatten(entradas)[0] if isinstance(x, torch.Tensor)}
    outs = [x for x in tree_flatten(out)[0] if isinstance(x, torch.Tensor)]
    return bool(outs) and all(ptr(x) in ins for x in outs)


def count_torch_bytes(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> ByteCount:
    """
    Bytes que `fn` mueve si cada operación de aten lee sus entradas y escribe su
    salida en memoria global, sin reuso de caché entre operaciones. Las vistas
    no cuentan. Es el tráfico de un modelo sin fusionar: un kernel fusionado
    (p. ej. FlashAttention) cuenta solo sus entradas y salidas, y la atención
    sin fusionar cuenta cada pasada por la matriz L×L.

    No ve el tráfico interno de un kernel (relecturas por bloques) ni el reuso
    en L2 entre kernels: con tensores que caben en L2 sobrestima la DRAM. Es la
    contraparte de `count_torch_flops` para el término e_byte·bytes del modelo
    físico cuando no hay contadores de hardware (Nsight Compute).
    """
    from torch.utils._python_dispatch import TorchDispatchMode

    by_op: dict[str, int] = defaultdict(int)
    ops = [0]

    class _Contador(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            out = func(*args, **(kwargs or {}))
            nombre = func.overloadpacket.__name__
            if func.is_view or nombre in _SIN_TRAFICO or (not nombre.endswith("_") and _alias(out, args)):
                return out
            escritos = _bytes_of(out)
            if nombre in _SOLO_ESCRIBEN:
                leidos = 0
            elif nombre in _RECOLECTAN:
                leidos = escritos + _bytes_of(args[1:])
            else:
                leidos = _bytes_of((args, kwargs))
            by_op[str(func.overloadpacket)] += leidos + escritos
            ops[0] += 1
            return out

    with _Contador():
        fn(*args, **kwargs)
    return ByteCount(total=sum(by_op.values()), by_operator=dict(by_op), operations=ops[0])
