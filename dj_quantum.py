# dj_quantum.py
# --------------------------------------------------------------
# Deutsch-Jozsa with explicit 2**n oracle construction
# --------------------------------------------------------------

import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, depolarizing_error
import time
from typing import Callable

# ------------------------------------------------------------------
# Build Uf by enumerating every input (2**n loop)
# ------------------------------------------------------------------
def _oracle_from_function(f: Callable[[int], int], n: int) -> QuantumCircuit:
    qc = QuantumCircuit(n + 1, name="Uf")
    for x in range(2**n):
        out = f(x)
        if out == 0:
            continue
        # flip output for this x
        bits = format(x, f'0{n}b')
        for q, b in enumerate(bits):
            if b == '0':
                qc.x(q)
        qc.mcx(list(range(n)), n)          # multi-controlled X
        for q, b in enumerate(bits):
            if b == '0':
                qc.x(q)
    return qc.to_gate()

# ------------------------------------------------------------------
# Full DJ circuit
# ------------------------------------------------------------------
def _dj_circuit(n: int, oracle_gate) -> QuantumCircuit:
    qc = QuantumCircuit(n + 1, n)
    qc.x(n)
    qc.h(n)
    qc.h(range(n))
    qc.append(oracle_gate, range(n + 1))
    qc.h(range(n))
    qc.measure(range(n), range(n))
    return qc

# ------------------------------------------------------------------
# Simple noise model (depolarizing – works in all Qiskit versions)
# ------------------------------------------------------------------
def _noise_model():
    model = NoiseModel()
    # Depolarize single qubits (p=0.01 per gate, like real 5-qubit device)
    error_1q = depolarizing_error(0.01, 1)
    model.add_all_qubit_quantum_error(error_1q, ['h', 'x'])
    # Depolarize 2-qubits for CX
    error_2q = depolarizing_error(0.01, 2)
    model.add_all_qubit_quantum_error(error_2q, ['cx'])
    # For multi-controlled gates, apply 2-qubit error (mcx decomposes to cx gates)
    # Note: mcx with many controls will be decomposed, so 2-qubit error is reasonable
    model.add_all_qubit_quantum_error(error_2q, ['mcx'])
    return model

# ------------------------------------------------------------------
# Decision logic (ideal + noisy)
# ------------------------------------------------------------------
def _classify(counts: dict, n: int, noisy: bool = False) -> bool:
    """
    Return True if the function looks constant (all-zeros dominates).
    For noisy runs we accept a *threshold* (default 90% of shots).
    """
    total_shots = sum(counts.values())
    zero_str = '0' * n

    # Ideal case – must be perfect
    if not noisy:
        if zero_str in counts and counts[zero_str] == total_shots and len(counts) == 1:
            return True
        return False

    # Noisy case – allow a small error margin
    if zero_str not in counts:
        return False

    # Require at least 90% of shots to land on all-zeros
    return counts[zero_str] / total_shots >= 0.90

# ------------------------------------------------------------------
# Public function used by the test suite
# ------------------------------------------------------------------
def run_dj_with_function(f: Callable[[int], int], n: int, noisy: bool = False):
    """
    Parameters
    ----------
    f      : callable that takes int x (0..2^n-1) and returns 0 or 1
    n      : number of input qubits
    noisy  : if True, add depolarizing noise (p=0.01)

    Returns
    -------
    dict with keys: is_constant, counts, time, noisy
    """
    oracle = _oracle_from_function(f, n)
    circuit = _dj_circuit(n, oracle)

    backend = AerSimulator()
    if noisy:
        backend = AerSimulator(noise_model=_noise_model())

    t0 = time.time()
    t_qc = transpile(circuit, backend)
    job = backend.run(t_qc, shots=1024)
    result = job.result()
    t1 = time.time()

    counts = result.get_counts()
    is_constant = _classify(counts, n, noisy)

    return {
        "is_constant": is_constant,
        "counts": counts,
        "time": t1 - t0,
        "noisy": noisy
    }