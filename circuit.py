"""
Sparse state preparation circuit in Qiskit (Corollary 5 of Malvetti, Iten &
Colbeck, Quantum 5, 412 (2021)).

Corollary 5 / Eq. (1):
    SSP_v = Piv_v^dagger (I_{n-s} (x) SP_{v~})

Read right to left, starting from |0...0>:
    1. SP_{v~}     : dense state preparation of the small s-qubit state |v~>
                     on the s address qubits (qubits 0 .. s-1).
                     The other n - s qubits stay |0>, so we now have
                     |0>_{n-s} (x) |v~>_s, which is exactly the pivoted state.
    2. Piv_v^dagger: undo the pivot. Each pivot gate (CNOT / multi-controlled
                     NOT) is its own inverse, so the inverse is the same gates
                     in reverse order. This moves every amplitude back to its
                     real basis state, giving |v>.

Cost: N_SSP(n, s) <= N_Piv(n, s) + N_SP(s)   (Corollary 5).
Dense prep on s qubits costs about 2^s < 2 * nnz CNOTs, instead of about 2^n.

Note on "up to a diagonal" (Corollary 5, Remark 6): the paper allows the pivot
to be implemented only up to a diagonal gate (extra relative phases), which can
save CNOTs, e.g. a Toffoli costs 3 CNOTs up to a diagonal instead of 6. This
implementation builds the pivot EXACTLY, so its counts are an honest baseline
and can be slightly higher than the paper's bounds.
"""

from __future__ import annotations

import cmath
from typing import Dict, Tuple

import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import MCXGate, StatePreparation

from pivoting import CX, MCX, Op, num_block_qubits, packed_vector, pivot


def _append_op(qc: QuantumCircuit, op: Op) -> None:
    """Turn one pivot gate description into a Qiskit gate."""
    if isinstance(op, CX):
        qc.cx(op.control, op.target)
        return
    if len(op.controls) == 0:          # s = 0: a "0-controlled NOT" is just X
        qc.x(op.target)
        return
    # ctrl_state: bit j of the integer is the required value of controls[j].
    # Controls on 0 are handled by Qiskit (X gates around that control).
    ctrl_state = sum(v << j for j, v in enumerate(op.ctrl_values))
    qc.append(MCXGate(len(op.controls), ctrl_state=ctrl_state),
              list(op.controls) + [op.target])


def _to_sparse(state, tol: float) -> Tuple[Dict[int, complex], int]:
    vec = np.asarray(state, dtype=complex).ravel()
    n = int(round(np.log2(len(vec))))
    if 2 ** n != len(vec):
        raise ValueError("state length must be a power of 2")
    norm = np.linalg.norm(vec)
    if not np.isclose(norm, 1.0):
        raise ValueError(f"state must be normalised (norm = {norm})")
    amps = {i: complex(a) for i, a in enumerate(vec) if abs(a) > tol}
    return amps, n


def pivot_circuit(state, tol: float = 1e-12) -> QuantumCircuit:
    """The pivot gate Piv_v alone (Lemma 2): maps |v> to |0>_{n-s} (x) |v~>_s."""
    amps, n = _to_sparse(state, tol)
    ops, _, _ = pivot(amps, n)
    qc = QuantumCircuit(n, name="Piv_v")
    for op in ops:
        _append_op(qc, op)
    return qc


def sparse_state_preparation(state, tol: float = 1e-12) -> QuantumCircuit:
    """Circuit SSP_v with SSP_v |0...0> = |v>  (Definition 1, Corollary 5).

    `state` is a normalised vector of length 2^n in Qiskit's ordering
    (index bit k = qubit k).
    """
    amps, n = _to_sparse(state, tol)
    ops, packed, s = pivot(amps, n)

    qc = QuantumCircuit(n, name="SSP_v")

    # Step 1: dense state preparation on the s address qubits.
    if s == 0:
        # Only one non-zero amplitude; after pivoting it sits on |0...0>.
        # Preparing it is just a global phase.
        qc.global_phase = cmath.phase(packed[0])
    else:
        vt = packed_vector(packed, s)
        qc.append(StatePreparation(vt, normalize=True), list(range(s)))

    # Step 2: undo the pivot (same gates, reverse order).
    for op in reversed(ops):
        _append_op(qc, op)
    return qc


# ---------------------------------------------------------------------------
# CNOT counting
# ---------------------------------------------------------------------------

def cnot_count(qc: QuantumCircuit, optimization_level: int = 1) -> int:
    """CNOTs after compiling to the paper's gate set {CNOT, single-qubit}."""
    tqc = transpile(qc, basis_gates=["cx", "u"], optimization_level=optimization_level)
    return tqc.count_ops().get("cx", 0)


def dense_state_preparation(state) -> QuantumCircuit:
    """Baseline: Qiskit's general (dense) state preparation on all n qubits."""
    vec = np.asarray(state, dtype=complex).ravel()
    n = int(round(np.log2(len(vec))))
    qc = QuantumCircuit(n, name="SP_v (dense)")
    qc.append(StatePreparation(vec, normalize=True), list(range(n)))
    return qc


def paper_bound(n: int, nnz: int) -> float:
    """Table 1, row 1 (no ancillas): (n + 16 s - 9) nnz + (23/24) 2^s.
    Valid upper bound from the paper for s >= 1, assuming its multi-controlled
    NOT decompositions and pivoting up to a diagonal."""
    s = num_block_qubits(nnz)
    return (n + 16 * s - 9) * nnz + 23 / 24 * 2 ** s
