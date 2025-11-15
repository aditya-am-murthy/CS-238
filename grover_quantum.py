# grover.py
# --------------------------------------------------------------
# Grover's search with explicit oracle (any marked set)
# --------------------------------------------------------------

import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, depolarizing_error
import time
from typing import List

# ------------------------------------------------------------------
# Oracle: phase flip on marked states
# Standard construction: prepare |11...1>, apply multi-controlled Z, uncompute
# ------------------------------------------------------------------
def _oracle(marked: List[int], n: int) -> QuantumCircuit:
    qc = QuantumCircuit(n, name="Oracle")
    for m in marked:
        # Convert state index to binary (big-endian, matches Qiskit format)
        bits = format(m, f'0{n}b')
        # Qiskit: leftmost bit in string = q[n-1], rightmost = q[0]
        # Prepare state to |11...1> by flipping qubits where bit is 0
        for i in range(n):
            # bits[i] corresponds to q[n-1-i]
            if bits[i] == '0':
                qc.x(n - 1 - i)
        # Multi-controlled Z gate: phase flip on |11...1>
        # Use qubit 0 as target (standard approach)
        if n > 1:
            qc.h(0)
            qc.mcx(list(range(1, n)), 0)
            qc.h(0)
        else:
            # For n=1, just apply Z gate
            qc.z(0)
        # Uncompute: flip back to original state
        for i in range(n):
            if bits[i] == '0':
                qc.x(n - 1 - i)
    return qc.to_gate()

# ------------------------------------------------------------------
# Diffuser
# ------------------------------------------------------------------
def _diffuser(n: int):
    qc = QuantumCircuit(n, name="Diffuser")
    qc.h(range(n))
    qc.x(range(n))
    # Multi-controlled Z on |00...0> (inverted |11...1>)
    if n > 1:
        qc.h(0)
        qc.mcx(list(range(1, n)), 0)
        qc.h(0)
    else:
        qc.z(0)
    qc.x(range(n))
    qc.h(range(n))
    return qc.to_gate()

# ------------------------------------------------------------------
# Optimal iterations: π/4 * sqrt(N/M) for M>1, π/4 * sqrt(N) for M=1
# N = 2^n is the total number of states
# Using floor for conservative iteration count to avoid over-rotation
# ------------------------------------------------------------------
def _optimal_iters(N: int, M: int) -> int:
    if M == 0: return 0
    # Original Grover: π/4 * sqrt(N) when M=1
    # General case: π/4 * sqrt(N/M) when M>1
    if M == 1:
        optimal = np.pi / 4 * np.sqrt(N)
    else:
        optimal = np.pi / 4 * np.sqrt(N / M)
    # Use floor to avoid over-rotation (especially important for small n)
    return max(1, int(np.floor(optimal)))

# ------------------------------------------------------------------
# Full Grover circuit
# ------------------------------------------------------------------
def _grover_circuit(n: int, marked: List[int]):
    N = 2**n
    M = len(marked)
    iters = _optimal_iters(N, M)
    qc = QuantumCircuit(n, n)
    qc.h(range(n))
    oracle = _oracle(marked, n)
    diffuser = _diffuser(n)
    for _ in range(iters):
        qc.append(oracle, range(n))
        qc.append(diffuser, range(n))
    qc.measure(range(n), range(n))
    return qc, iters

# ------------------------------------------------------------------
# Noise model (same as DJ)
# ------------------------------------------------------------------
def _noise_model():
    model = NoiseModel()
    error_1q = depolarizing_error(0.01, 1)
    model.add_all_qubit_quantum_error(error_1q, ['h', 'x'])
    error_2q = depolarizing_error(0.01, 2)
    model.add_all_qubit_quantum_error(error_2q, ['cx', 'mcx'])
    return model

# ------------------------------------------------------------------
# Public function
# ------------------------------------------------------------------
def run_grover(n: int, marked: List[int], noisy: bool = False):
    """
    Returns:
        dict with: success_rate, counts, iterations, time, noisy
    """
    qc, iters = _grover_circuit(n, marked)
    backend = AerSimulator()
    if noisy:
        backend = AerSimulator(noise_model=_noise_model())

    t0 = time.time()
    t_qc = transpile(qc, backend)
    job = backend.run(t_qc, shots=2048)
    result = job.result()
    t1 = time.time()

    counts = result.get_counts()
    total = sum(counts.values())
    # Qiskit returns counts in big-endian format (most significant bit first)
    # format(m, f'0{n}b') also gives big-endian, so no reversal needed
    success = sum(counts.get(format(m, f'0{n}b'), 0) for m in marked)
    success_rate = success / total

    return {
        "success_rate": success_rate,
        "counts": counts,
        "iterations": iters,
        "time": t1 - t0,
        "noisy": noisy,
        "n": n,
        "marked": marked
    }