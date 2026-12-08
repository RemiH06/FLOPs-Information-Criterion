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


def test_bytes_linear_reads_inputs_and_writes_output():
    torch = pytest.importorskip("torch")
    from jic import count_torch_bytes

    layer = torch.nn.Linear(784, 256)
    x = torch.randn(32, 784)
    count = count_torch_bytes(layer, x)
    # addmm lee sesgo, entrada y pesos (la transpuesta es vista) y escribe la salida
    assert count.total == 4 * (256 + 32 * 784 + 784 * 256 + 32 * 256)
    assert count.operations == 1


def test_bytes_expanded_input_counts_its_storage_once():
    torch = pytest.importorskip("torch")
    from jic import count_torch_bytes

    v = torch.ones(3)
    count = count_torch_bytes(lambda: v.expand(1000, 3) * 2.0)
    assert count.total == 4 * 3 + 4 * 3000


def test_bytes_embedding_reads_only_gathered_rows():
    torch = pytest.importorskip("torch")
    from jic import count_torch_bytes

    emb = torch.nn.Embedding(30000, 64)
    idx = torch.arange(10)
    count = count_torch_bytes(emb, idx)
    assert count.total == 2 * 10 * 64 * 4 + 10 * 8


def test_bytes_unfused_attention_pays_for_the_score_matrix():
    torch = pytest.importorskip("torch")
    from jic import count_torch_bytes

    q, k, v = (torch.randn(1, 2, 256, 16) for _ in range(3))
    manual = count_torch_bytes(lambda: torch.softmax(q @ k.transpose(-2, -1), -1) @ v).total
    entrada = 3 * q.numel() * 4
    puntajes = 2 * 256 * 256 * 4
    # q@kᵀ escribe S, softmax lo lee y escribe P, P@v lo lee: 4 pasadas por la matriz L×L
    assert manual >= entrada + 4 * puntajes


def test_bytes_eval_dropout_moves_nothing_but_inplace_ops_do():
    torch = pytest.importorskip("torch")
    from jic import count_torch_bytes

    x = torch.randn(100)
    assert count_torch_bytes(torch.nn.Dropout(0.1).eval(), x).total == 0
    assert count_torch_bytes(lambda: x.add_(1.0)).total == 2 * 100 * 4
