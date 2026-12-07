# Sparse State Preparation via Pivoting

Implementation of Section 2 (sparse state preparation) of

> E. Malvetti, R. Iten, R. Colbeck, **"Quantum Circuits for Sparse Isometries"**, *Quantum* 5, 412 (2021). [arXiv:2006.00016](https://arxiv.org/abs/2006.00016)

## The problem

A quantum state on `n` qubits is a list of `2^n` amplitudes. Preparing an arbitrary (dense) state from `|0...0>` needs about `2^n` CNOTs, which grows exponentially. Many useful states are **sparse**: only `nnz` of the `2^n` amplitudes are non-zero. The paper shows that such states can be prepared with `O(n · nnz)` CNOTs.

## The idea (Lemma 2 + Corollary 5)

1. **Pivot.** Use a permutation gate `Piv_v`, built only from CNOTs and multi-controlled NOTs, to move every non-zero amplitude into one small *target block*: the basis states whose first `n - s` bits are `0`, where `s = ceil(log2 nnz)`. After this step the state is `|0>_{n-s} ⊗ |ṽ>_s`.
2. **Prepare densely on s qubits.** Dense state preparation of `|ṽ>` costs about `2^s < 2·nnz` CNOTs instead of `2^n`.
3. **Undo the pivot.** Each pivot gate is its own inverse, so applying the same gates in reverse order moves every amplitude back.

```
SSP_v = Piv_v^† (I_{n-s} ⊗ SP_ṽ)          (paper, Eq. (1))
```

### Algorithm 1 (how the pivot is built)

Each round moves one non-zero entry (the *stray*) into an empty slot of the block:

| Step | What happens | Where in the code |
|---|---|---|
| 1 | Stop if every non-zero entry is in the block | `pivot()`, Step 1 |
| 2 | Pick a stray outside the block and an empty slot inside it | Step 2 (closest pair in Hamming distance, allowed by Remark 3) |
| 3 | Pick a *rest* qubit where the stray has 1 and the block has 0 (the condition bit) | Step 3 |
| 4 | CNOTs controlled by that bit reshape the stray so it differs from the slot only on that bit (≤ n − 1 CNOTs). Block entries have the bit at 0, so they are never touched | Step 4 |
| 5 | One s-controlled NOT, controlled on the slot's address, flips that bit: stray ↔ empty slot | Step 5 |
| 6 | Repeat | loop |

Each round costs at most `n − 1` CNOTs plus one s-controlled NOT, and there are at most `nnz` rounds, so

```
N_Piv(n, s) <= (n − 1 + N_Cs(X)) · nnz          (Lemma 2)
N_SSP(n, s) <= N_Piv(n, s) + N_SP(s)            (Corollary 5)
```

## Files

| File | What it does |
|---|---|
| `pivoting.py` | Algorithm 1 in pure Python (no Qiskit). Returns the list of gates and the packed state. |
| `circuit.py` | Builds the Qiskit circuit `SSP_v` (Corollary 5), the pivot alone, CNOT counting, the dense baseline and the paper's Table 1 bound. |
| `benchmark.py` | Compares CNOT counts: sparse vs dense vs paper bound; writes `results.csv`. |
| `tests/test_pivoting.py` | NumPy-only tests: worked example, block packing, per-round gate limits, end-to-end state check. |
| `tests/test_circuit.py` | Qiskit tests: the circuit's output state equals the target exactly. |

Conventions: qubit `k` is bit `k` of the basis index (Qiskit little-endian). Address qubits are `0 … s−1`, rest qubits `s … n−1`, and the target block is the rest bits all `0` (the paper's `i = 0`).

## Run it

```bash
pip install -r requirements.txt
pytest -q               # all tests
python benchmark.py     # CNOT comparison table
```

## Example

```python
import numpy as np
from circuit import sparse_state_preparation, cnot_count
from qiskit.quantum_info import Statevector

v = np.zeros(8); v[0] = 0.8; v[6] = 0.6        # 0.8|000> + 0.6|110>
qc = sparse_state_preparation(v)
print(qc)
print(np.allclose(Statevector(qc).data, v))     # True
print(cnot_count(qc))
```

For this state the pivot is exactly 3 gates: `CX(2→1)`, `CX(2→0)` (step 4) and `CX(0→2)` (step 5, an s-controlled NOT with s = 1).

## Differences from the paper (honest notes)

- **Exact pivot, not "up to a diagonal".** Corollary 5 and Remark 6 allow the pivot to be correct only up to extra relative phases, which saves CNOTs (for example, a Toffoli costs 3 CNOTs up to a diagonal instead of 6). This code builds the pivot exactly, so its counts can be somewhat above the paper's bounds.
- **Multi-controlled NOTs and dense state preparation use Qiskit's own decompositions** (`MCXGate`, `StatePreparation`), not the specific ones in the paper's Table 3, so the exact numbers differ from Table 1. The scaling with `n` and `nnz` is the point of comparison.
- **Choice heuristic.** Remark 3 leaves the stray/slot order free; we pick the closest pair by Hamming distance. Section 5.2 of the paper discusses this further.
