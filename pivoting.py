"""
Pivoting for sparse state preparation (pure Python, no Qiskit needed).

Implements Lemma 2 / Algorithm 1 of
    E. Malvetti, R. Iten, R. Colbeck,
    "Quantum Circuits for Sparse Isometries", Quantum 5, 412 (2021).

Goal of pivoting (Lemma 2):
    Given an n-qubit state |v> with nnz non-zero amplitudes, find a permutation
    gate Piv_v (built from CNOTs and multi-controlled NOTs) such that

        Piv_v |v> = |0>_{n-s} (x) |v~>_s ,      s = ceil(log2(nnz))

    i.e. all non-zero amplitudes are packed into one "target block" where only
    the last s qubits vary. Dense state preparation is then only needed on s
    qubits (Corollary 5).

Conventions used throughout this file
-------------------------------------
* Basis states are integers. Qubit k is bit k of the integer
  (Qiskit's little-endian convention), e.g. for n = 3 the string "110"
  written as Q2 Q1 Q0 is the integer 6.
* Address qubits ("r" in the paper): qubits 0 .. s-1 (least significant).
* Rest qubits    ("t" in the paper): qubits s .. n-1 (most significant).
  This is the paper's split of "the n - s most significant qubits from the
  s remaining ones" (Remark 3).
* Target block: all basis states whose rest bits are 0, i.e. integers
  0 .. 2^s - 1. Corollary 5 says we may choose i = 0 "without loss of
  generality"; Remark 3 says any block choice works.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple, Union


# ---------------------------------------------------------------------------
# Gate descriptions. These are plain data: the Qiskit layer turns them into
# real gates, the tests apply them to basis states directly.
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CX:
    """CNOT: if bit `control` is 1, flip bit `target`. (Algorithm 1, step 4)"""
    control: int
    target: int


@dataclass(frozen=True)
class MCX:
    """Multi-controlled NOT: flip bit `target` only if every control qubit
    `controls[j]` holds the value `ctrl_values[j]` (0 or 1).
    With s controls this is the paper's "s-controlled NOT" (Algorithm 1,
    step 5). Controls on value 0 are realised in a circuit by X gates before
    and after the control (Qiskit's ctrl_state does this for us)."""
    controls: Tuple[int, ...]
    ctrl_values: Tuple[int, ...]
    target: int


Op = Union[CX, MCX]


def num_block_qubits(nnz: int) -> int:
    """s = ceil(log2(nnz)) from Lemma 2: the fewest qubits whose 2^s slots
    can hold all nnz non-zero amplitudes. (nnz - 1).bit_length() computes
    exactly ceil(log2 nnz) for nnz >= 1 without floating-point error."""
    if nnz < 1:
        raise ValueError("state has no non-zero amplitude")
    return (nnz - 1).bit_length()


def apply_op(index: int, op: Op) -> int:
    """Where does basis state `index` go under gate `op`?
    Both gate types only flip one bit, so they just relabel basis states
    (they are permutation gates, as Lemma 2 requires)."""
    if isinstance(op, CX):
        if (index >> op.control) & 1:
            return index ^ (1 << op.target)
        return index
    if all(((index >> q) & 1) == v for q, v in zip(op.controls, op.ctrl_values)):
        return index ^ (1 << op.target)
    return index


def apply_ops(amps: Dict[int, complex], ops: List[Op]) -> Dict[int, complex]:
    """Apply a list of permutation gates to a sparse state {index: amplitude}.
    Amplitude values never change; only the labels they sit under do."""
    out = dict(amps)
    for op in ops:
        out = {apply_op(i, op): a for i, a in out.items()}
    return out


def _popcount(x: int) -> int:
    return bin(x).count("1")


def pivot(amps: Dict[int, complex], n: int) -> Tuple[List[Op], Dict[int, complex], int]:
    """Algorithm 1 (pivoting).

    Parameters
    ----------
    amps : {basis index: amplitude}, containing only the non-zero entries.
    n    : number of qubits.

    Returns
    -------
    ops    : gates of Piv_v, in the order they are applied.
    packed : the state after pivoting; all keys lie in 0 .. 2^s - 1.
    s      : number of qubits that still vary (Lemma 2).
    """
    s = num_block_qubits(len(amps))
    if s == n:                      # "If s = n there is nothing to do" (proof of Lemma 2)
        return [], dict(amps), s

    block_size = 1 << s

    def in_block(x: int) -> bool:   # rest bits all 0
        return x < block_size

    ops: List[Op] = []
    cur = dict(amps)

    while True:
        # ---- Step 1: stop when every non-zero entry is in the target block.
        strays = [x for x in cur if not in_block(x)]
        if not strays:
            break

        # ---- Step 2: pick a non-zero entry outside the block (|t'>|r'>)
        # and an empty slot inside it (|t>|r>, here t = 0).
        # Remark 3: this choice is free and only affects the CNOT count.
        # We pick the pair closest in Hamming distance, which tends to need
        # fewer CNOTs in step 4.
        occupied = {x for x in cur if in_block(x)}
        empties = [r for r in range(block_size) if r not in occupied]
        stray, slot = min(
            ((x, y) for x in strays for y in empties),
            key=lambda p: (_popcount(p[0] ^ p[1]), p[0], p[1]),
        )

        # ---- Step 3: choose a rest qubit on which t' and t differ.
        # The slot's rest bits are all 0, so this is any rest qubit where the
        # stray has a 1. That qubit is 1 for the stray and 0 for EVERY state
        # in the block, so CNOTs controlled by it move the stray and can never
        # touch the block (the "condition bit").
        # Any such qubit works; we take the most significant one.
        control = next(q for q in reversed(range(s, n)) if (stray >> q) & 1)

        # ---- Step 4: with that control, use at most n - 1 CNOTs to turn the
        # stray |t'>|r'> into |t''>|r>, where t'' differs from t only on the
        # control qubit. Here t'' r = slot with the control bit set.
        goal = slot | (1 << control)
        # (These CNOTs share one control, so they commute; order is cosmetic.)
        step4 = [CX(control, q) for q in reversed(range(n))
                 if q != control and ((stray ^ goal) >> q) & 1]
        assert len(step4) <= n - 1

        # ---- Step 5: one s-controlled NOT, controlled on the address |r>,
        # targeting the control qubit. It swaps |t''>|r> <-> |t>|r>.
        # Inside the block only the empty slot has address r, so no other
        # block entry is affected.
        step5 = MCX(
            controls=tuple(range(s)),
            ctrl_values=tuple((slot >> q) & 1 for q in range(s)),
            target=control,
        )

        before = sum(1 for x in cur if in_block(x))
        cur = apply_ops(cur, step4 + [step5])
        ops.extend(step4)
        ops.append(step5)

        # Invariant from the proof of Lemma 2: the stray is now in the block,
        # and no entry already in the block has left it.
        assert slot in cur
        assert sum(1 for x in cur if in_block(x)) == before + 1

        # ---- Step 6: return to step 1 (loop).

    return ops, cur, s


def packed_vector(packed: Dict[int, complex], s: int) -> List[complex]:
    """The s-qubit state |v~> of Lemma 2, as a list of 2^s amplitudes."""
    return [packed.get(x, 0) for x in range(1 << s)]


def pivot_cost_terms(ops: List[Op]) -> Tuple[int, int]:
    """Count (CNOTs from step 4, s-controlled NOTs from step 5).
    Lemma 2 bound: CNOTs <= (n - 1) * nnz and MCXs <= nnz, so
    N_Piv <= (n - 1 + N_Cs(X)) * nnz."""
    cx = sum(isinstance(o, CX) for o in ops)
    mcx = sum(isinstance(o, MCX) for o in ops)
    return cx, mcx
