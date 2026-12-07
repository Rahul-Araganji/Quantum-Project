"""
Compare CNOT counts: sparse state preparation (this paper) vs dense state
preparation (Qiskit StatePreparation on all n qubits), in the spirit of the
paper's Section 6.

Run:  python benchmark.py            (writes results.csv and prints a table)
"""

import csv

import numpy as np

from circuit import cnot_count, dense_state_preparation, paper_bound, sparse_state_preparation
from pivoting import num_block_qubits

SAMPLES = 5
CASES = [(n, nnz) for n in (4, 6, 8, 10) for nnz in (2, 4, 8, 16) if nnz < 2 ** n]


def random_sparse_state(n, nnz, rng):
    vec = np.zeros(2 ** n, dtype=complex)
    idx = rng.choice(2 ** n, size=nnz, replace=False)
    vec[idx] = rng.normal(size=nnz) + 1j * rng.normal(size=nnz)
    return vec / np.linalg.norm(vec)


def main():
    rng = np.random.default_rng(2021)
    rows = []
    print(f"{'n':>3} {'nnz':>4} {'s':>2} {'sparse (avg)':>13} {'dense (avg)':>12} {'paper bound':>12}")
    for n, nnz in CASES:
        sparse, dense = [], []
        for _ in range(SAMPLES):
            v = random_sparse_state(n, nnz, rng)
            sparse.append(cnot_count(sparse_state_preparation(v)))
            dense.append(cnot_count(dense_state_preparation(v)))
        row = dict(n=n, nnz=nnz, s=num_block_qubits(nnz),
                   sparse_avg=float(np.mean(sparse)), dense_avg=float(np.mean(dense)),
                   paper_bound=paper_bound(n, nnz))
        rows.append(row)
        print(f"{n:>3} {nnz:>4} {row['s']:>2} {row['sparse_avg']:>13.1f} "
              f"{row['dense_avg']:>12.1f} {row['paper_bound']:>12.1f}")
    with open("results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
