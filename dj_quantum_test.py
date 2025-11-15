# dj_quantum_test.py
# --------------------------------------------------------------
# Test suite for the 2**n oracle implementation of Deutsch-Jozsa
# --------------------------------------------------------------

import json
import numpy as np
from qiskit.visualization import plot_histogram
import matplotlib.pyplot as plt
import pandas as pd

# ------------------------------------------------------------------
# IMPORT YOUR REAL FILE (same folder)
# ------------------------------------------------------------------
# <-- CHANGE THIS LINE ONLY IF YOUR FUNCTION NAME IS DIFFERENT -->
from dj_quantum import run_dj_with_function   # <-- this matches your file

# ------------------------------------------------------------------
# Helper: decide if a truth-table is constant or balanced
# ------------------------------------------------------------------
def classify(truth_table: dict) -> str:
    vals = list(truth_table.values())
    if all(v == vals[0] for v in vals):
        return "constant"
    if sum(vals) == len(vals) // 2:
        return "balanced"
    raise ValueError("Function is neither constant nor balanced!")

# ------------------------------------------------------------------
# Test cases (n = 2 … 8)
# ------------------------------------------------------------------
TEST_CASES = []

# ---- n = 2 --------------------------------------------------------
n = 2
TEST_CASES += [
    {"n": n, "f": {"0":0, "1":0, "2":0, "3":0}, "expected": "constant"},
    {"n": n, "f": {"0":1, "1":1, "2":1, "3":1}, "expected": "constant"},
    {"n": n, "f": {"0":0, "1":1, "2":0, "3":1}, "expected": "balanced"},
    {"n": n, "f": {"0":0, "1":1, "2":1, "3":0}, "expected": "balanced"},
]

# ---- n = 3 --------------------------------------------------------
n = 3
mask3a = (1<<0) | (1<<1)   # x0 ⊕ x1
TEST_CASES += [
    {"n": n, "f": {str(i):0 for i in range(8)}, "expected": "constant"},
    {"n": n, "f": {str(i):1 for i in range(8)}, "expected": "constant"},
    {"n": n, "f": {str(i): bin(i).count('1') % 2 for i in range(8)}, "expected": "balanced"},
    {"n": n, "f": {str(i): ((i & mask3a).bit_count() % 2) for i in range(8)}, "expected": "balanced"},
]

# ---- n = 4 --------------------------------------------------------
n = 4
mask4a = (1<<0) | (1<<2)   # x0 ⊕ x2
mask4b = (1<<1) | (1<<3)   # x1 ⊕ x3
TEST_CASES += [
    {"n": n, "f": {str(i):0 for i in range(16)}, "expected": "constant"},
    {"n": n, "f": {str(i):1 for i in range(16)}, "expected": "constant"},
    {"n": n, "f": {str(i): bin(i).count('1') % 2 for i in range(16)}, "expected": "balanced"},
    {"n": n, "f": {str(i): ((i & mask4a).bit_count() % 2) for i in range(16)}, "expected": "balanced"},
    {"n": n, "f": {str(i): ((i & mask4b).bit_count() % 2) for i in range(16)}, "expected": "balanced"},
]

# ---- n = 5 --------------------------------------------------------
n = 5
mask5a = (1<<0) | (1<<2) | (1<<4)   # x0 ⊕ x2 ⊕ x4
mask5b = (1<<1) | (1<<3)            # x1 ⊕ x3
mask5c = (1<<0) | (1<<1) | (1<<2)   # x0 ⊕ x1 ⊕ x2
TEST_CASES += [
    {"n": n, "f": {str(i):0 for i in range(32)}, "expected": "constant"},
    {"n": n, "f": {str(i):1 for i in range(32)}, "expected": "constant"},
    {"n": n, "f": {str(i): ((i & mask5a).bit_count() % 2) for i in range(32)}, "expected": "balanced"},
    {"n": n, "f": {str(i): ((i & mask5b).bit_count() % 2) for i in range(32)}, "expected": "balanced"},
    {"n": n, "f": {str(i): ((i & mask5c).bit_count() % 2) for i in range(32)}, "expected": "balanced"},
]

# ---- n = 6 --------------------------------------------------------
n = 6
mask6a = (1<<0) | (1<<3) | (1<<5)   # x0 ⊕ x3 ⊕ x5
mask6b = (1<<1) | (1<<4)             # x1 ⊕ x4
mask6c = (1<<2) | (1<<5)             # x2 ⊕ x5
TEST_CASES += [
    {"n": n, "f": {str(i):0 for i in range(64)}, "expected": "constant"},
    {"n": n, "f": {str(i):1 for i in range(64)}, "expected": "constant"},
    {"n": n, "f": {str(i): ((i & mask6a).bit_count() % 2) for i in range(64)}, "expected": "balanced"},
    {"n": n, "f": {str(i): ((i & mask6b).bit_count() % 2) for i in range(64)}, "expected": "balanced"},
    {"n": n, "f": {str(i): ((i & mask6c).bit_count() % 2) for i in range(64)}, "expected": "balanced"},
]

# ---- n = 7 --------------------------------------------------------
n = 7
mask7a = (1<<1) | (1<<3) | (1<<6)   # x1 ⊕ x3 ⊕ x6
mask7b = (1<<0) | (1<<2) | (1<<4)   # x0 ⊕ x2 ⊕ x4
mask7c = (1<<2) | (1<<5)             # x2 ⊕ x5
TEST_CASES += [
    {"n": n, "f": {str(i):0 for i in range(128)}, "expected": "constant"},
    {"n": n, "f": {str(i):1 for i in range(128)}, "expected": "constant"},
    {"n": n, "f": {str(i): ((i & mask7a).bit_count() % 2) for i in range(128)}, "expected": "balanced"},
    {"n": n, "f": {str(i): ((i & mask7b).bit_count() % 2) for i in range(128)}, "expected": "balanced"},
    {"n": n, "f": {str(i): ((i & mask7c).bit_count() % 2) for i in range(128)}, "expected": "balanced"},
]

# ---- n = 8 --------------------------------------------------------
n = 8
mask8a = (1<<0) | (1<<2) | (1<<4) | (1<<7)   # x0 ⊕ x2 ⊕ x4 ⊕ x7
mask8b = (1<<1) | (1<<3) | (1<<5)             # x1 ⊕ x3 ⊕ x5
mask8c = (1<<0) | (1<<1) | (1<<6)             # x0 ⊕ x1 ⊕ x6
TEST_CASES += [
    {"n": n, "f": {str(i):0 for i in range(256)}, "expected": "constant"},
    {"n": n, "f": {str(i):1 for i in range(256)}, "expected": "constant"},
    {"n": n, "f": {str(i): ((i & mask8a).bit_count() % 2) for i in range(256)}, "expected": "balanced"},
    {"n": n, "f": {str(i): ((i & mask8b).bit_count() % 2) for i in range(256)}, "expected": "balanced"},
    {"n": n, "f": {str(i): ((i & mask8c).bit_count() % 2) for i in range(256)}, "expected": "balanced"},
]

# ------------------------------------------------------------------
# Run the tests
# ------------------------------------------------------------------
results = []

print("\n=== Running Deutsch-Jozsa Tests ===\n")

for idx, case in enumerate(TEST_CASES, 1):
    n = case["n"]
    truth = case["f"]
    expected = case["expected"]

    def f(x): 
        return truth.get(str(x), 0)

    # ---- ideal ----
    print(f"Test {idx:2d} (n={n}): Running ideal...", end=" ", flush=True)
    res_ideal = run_dj_with_function(f, n, noisy=False)
    answer_ideal = "constant" if res_ideal["is_constant"] else "balanced"
    ideal_ok = answer_ideal == expected
    print(f"Ideal: {answer_ideal:8s} {'✓' if ideal_ok else '✗'} (expected: {expected:8s}, time: {res_ideal['time']:.4f}s)")

    # ---- noisy ----
    print(f"Test {idx:2d} (n={n}): Running noisy... ", end=" ", flush=True)
    res_noisy = run_dj_with_function(f, n, noisy=True)
    answer_noisy = "constant" if res_noisy["is_constant"] else "balanced"
    noisy_ok = answer_noisy == expected
    print(f"Noisy: {answer_noisy:8s} {'✓' if noisy_ok else '✗'} (expected: {expected:8s}, time: {res_noisy['time']:.4f}s)")
    print()

    results.append({
        "id": idx,
        "n": n,
        "type": classify(truth),
        "ideal": answer_ideal,
        "ideal_ok": ideal_ok,
        "noisy": answer_noisy,
        "noisy_ok": noisy_ok,
        "time_ideal": res_ideal["time"],
        "time_noisy": res_noisy["time"]
    })

# ------------------------------------------------------------------
# Print summary table
# ------------------------------------------------------------------
df = pd.DataFrame(results)
print("\n=== Deutsch-Jozsa Test Summary ===")
print(df[["id","n","type","ideal","ideal_ok","noisy","noisy_ok","time_ideal","time_noisy"]].to_string(index=False))

# ------------------------------------------------------------------
# Plot histograms for n ≤ 4
# ------------------------------------------------------------------
plot_cases = [c for c in TEST_CASES if c["n"] <= 4]
fig, axes = plt.subplots(len(plot_cases), 2, figsize=(12, 3*len(plot_cases)))
if len(plot_cases) == 1:
    axes = [axes]

for ax_row, case in zip(axes, plot_cases):
    n = case["n"]
    def f(x): return case["f"].get(str(x), 0)

    res_i = run_dj_with_function(f, n, noisy=False)
    res_n = run_dj_with_function(f, n, noisy=True)

    plot_histogram(res_i["counts"], ax=ax_row[0], title=f"n={n} – ideal")
    plot_histogram(res_n["counts"], ax=ax_row[1], title=f"n={n} – noisy")

plt.tight_layout()
plt.savefig("dj_test_histograms.pdf")
print("\nHistograms saved to 'dj_test_histograms.pdf'")

# ------------------------------------------------------------------
# Final verdict with accuracy
# ------------------------------------------------------------------
ideal_correct = sum(r["ideal_ok"] for r in results)
ideal_total = len(results)
ideal_accuracy = (ideal_correct / ideal_total * 100) if ideal_total > 0 else 0.0

noisy_correct = sum(r["noisy_ok"] for r in results)
noisy_total = len(results)
noisy_accuracy = (noisy_correct / noisy_total * 100) if noisy_total > 0 else 0.0

print("\nVerdict:")
print(f"  Ideal  : {ideal_accuracy:.1f}% accuracy ({ideal_correct}/{ideal_total} tests passed)")
print(f"  Noisy  : {noisy_accuracy:.1f}% accuracy ({noisy_correct}/{noisy_total} tests passed)")