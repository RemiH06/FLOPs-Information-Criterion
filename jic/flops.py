"""
Conteo de FLOPs (extra "torch").

Los FLOPs ya no entran a la fórmula de JIC: alimentan el modelo físico de
energía (e_flop·FLOPs + e_byte·bytes + P_static·t) y sirven para comparar
contra la energía medida. Se usa el contador nativo de PyTorch en vez de un
interceptor propio.
"""

from __future__ import annotations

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
