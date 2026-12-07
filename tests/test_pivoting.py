"""Tests for the pure-Python pivoting (runs with NumPy only, no Qiskit).

Checks:
1. The paper's worked example: b|000> + a|110>  ->  |00> (x) (b|0> + a|1>).
2. On random sparse states, pivoting packs everything into the target block
   and keeps the amplitude values (Lemma 2).
3. Gate counts respect the per-round limits of Algorithm 1.
4. End to end: undo-pivot applied to (I (x) U)|0>, with U any unitary whose
   first column is |v~>, reproduces the target state (Corollary 5, Eq. (1)).
"""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from pivoting import (CX, MCX, apply_ops, num_block_qubits, packed_vector,  # noqa: E402
                      pivot, pivot_cost_terms)


def random_sparse_state(n, nnz, rng):
    vec = np.zeros(2 ** n, dtype=complex)
    idx = rng.choice(2 ** n, size=nnz, replace=False)
    vec[idx] = rng.normal(size=nnz) + 1j * rng.normal(size=nnz)
    return vec / np.linalg.norm(vec)


def to_dict(vec, tol=1e-12):
    return {i: a for i, a in enumerate(vec) if abs(a) > tol}


def unitary_with_first_column(col, rng):
    """Any unitary U with U|0> = col (stand-in for dense state prep SP_v~)."""
    d = len(col)
    m = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    m[:, 0] = col
    q, r = np.linalg.qr(m)
    q[:, 0] *= r[0, 0] / abs(r[0, 0])      # fix the phase so q[:, 0] == col
    return q


def test_s_formula():
    assert [num_block_qubits(k) for k in [1, 2, 3, 4, 5, 8, 9]] == [0, 1, 2, 2, 3, 3, 4]


def test_worked_example_110():
    # b on 000, a on 110 (Q2 Q1 Q0), i.e. indices 0 and 6.
    a, b = 0.6, 0.8
    ops, packed, s = pivot({0: b, 6: a}, n=3)
    assert s == 1
    assert packed == {0: b, 1: a}          # |00> (x) (b|0> + a|1>)
    # Exactly the 3 gates from the lesson: 2 CNOTs (step 4) + 1 CNOT-like MCX (step 5).
    assert ops == [CX(2, 1), CX(2, 0), MCX((0,), (1,), 2)]


@pytest.mark.parametrize("n,nnz", [(3, 2), (4, 3), (5, 5), (6, 8), (8, 9), (10, 16), (10, 1)])
def test_pivot_packs_block(n, nnz):
    rng = np.random.default_rng(1000 * n + nnz)
    for _ in range(20):
        vec = random_sparse_state(n, nnz, rng)
        amps = to_dict(vec)
        ops, packed, s = pivot(amps, n)
        assert all(k < 2 ** s for k in packed)                      # Lemma 2
        assert sorted(packed.values(), key=lambda z: (z.real, z.imag)) == \
            sorted(amps.values(), key=lambda z: (z.real, z.imag))   # values unchanged
        cx, mcx = pivot_cost_terms(ops)
        assert mcx <= nnz                                           # <= one MCX per round
        assert cx <= (n - 1) * mcx                                  # <= n - 1 CNOTs per round


@pytest.mark.parametrize("n,nnz", [(3, 2), (4, 3), (5, 6), (7, 8), (8, 11)])
def test_full_state_prep_numpy(n, nnz):
    rng = np.random.default_rng(7 * n + nnz)
    for _ in range(10):
        target = random_sparse_state(n, nnz, rng)
        ops, packed, s = pivot(to_dict(target), n)
        vt = np.array(packed_vector(packed, s), dtype=complex)
        # (I (x) SP_v~)|0>: rest qubits stay 0, so the state is v~ in slots 0..2^s-1.
        u = unitary_with_first_column(vt, rng)
        state = {i: a for i, a in enumerate(u[:, 0]) if abs(a) > 1e-12}
        # Undo the pivot: Piv^dagger = same gates in reverse (each is self-inverse).
        state = apply_ops(state, list(reversed(ops)))
        out = np.zeros(2 ** n, dtype=complex)
        for i, a in state.items():
            out[i] = a
        assert np.allclose(out, target)
