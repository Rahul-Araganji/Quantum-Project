"""Qiskit tests: the built circuit really prepares the target state.
Skipped automatically if Qiskit is not installed."""

import os
import sys

import numpy as np
import pytest

qiskit = pytest.importorskip("qiskit")
from qiskit.quantum_info import Statevector  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from circuit import (cnot_count, dense_state_preparation, pivot_circuit,  # noqa: E402
                     sparse_state_preparation)
from pivoting import num_block_qubits  # noqa: E402


def random_sparse_state(n, nnz, rng):
    vec = np.zeros(2 ** n, dtype=complex)
    idx = rng.choice(2 ** n, size=nnz, replace=False)
    vec[idx] = rng.normal(size=nnz) + 1j * rng.normal(size=nnz)
    return vec / np.linalg.norm(vec)


@pytest.mark.parametrize("n,nnz", [(3, 1), (3, 2), (4, 3), (5, 4), (6, 7), (7, 8), (8, 5)])
def test_prepares_target(n, nnz):
    rng = np.random.default_rng(31 * n + nnz)
    for _ in range(5):
        target = random_sparse_state(n, nnz, rng)
        out = Statevector(sparse_state_preparation(target)).data
        assert np.allclose(out, target, atol=1e-8)   # exact, including global phase


def test_pivot_alone_packs_block():
    rng = np.random.default_rng(0)
    n, nnz = 6, 5
    target = random_sparse_state(n, nnz, rng)
    s = num_block_qubits(nnz)
    out = Statevector(target).evolve(pivot_circuit(target)).data
    assert np.allclose(out[2 ** s:], 0)              # Lemma 2: only the block is non-zero


def test_cheaper_than_dense_when_very_sparse():
    rng = np.random.default_rng(1)
    target = random_sparse_state(10, 4, rng)
    assert cnot_count(sparse_state_preparation(target)) < cnot_count(dense_state_preparation(target))
