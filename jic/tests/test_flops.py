import pytest

from jic import sparse_linear_flops


def test_sparse_linear_is_two_per_nonzero_and_output():
    assert sparse_linear_flops(nnz=150) == 300
    assert sparse_linear_flops(nnz=150, n_outputs=64) == 2 * 150 * 64


def test_torch_linear_matches_closed_form():
    torch = pytest.importorskip("torch")
    from jic import count_torch_flops

    layer = torch.nn.Linear(784, 256)
    x = torch.randn(32, 784)
    count = count_torch_flops(layer, x)
    assert count.total == 2 * 32 * 784 * 256
    assert sum(count.by_operator.values()) == count.total
