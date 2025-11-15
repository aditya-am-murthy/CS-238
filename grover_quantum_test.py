# grover_test.py
# --------------------------------------------------------------
# Test suite for Grover's algorithm
# --------------------------------------------------------------

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from qiskit.visualization import plot_histogram

# Import your function
from grover_quantum import run_grover

# ------------------------------------------------------------------
# Test cases: (n, marked_indices, expected_success_rate)
# ------------------------------------------------------------------
TEST_CASES = []

# n=2
TEST_CASES += [
    (2, [0], 1.0),      # |00>
    (2, [3], 1.0),      # |11>
    (2, [1, 2], 1.0),   # |01>, |10>
]

# n=3
TEST_CASES += [
    (3, [0], 1.0),
    (3, [7], 1.0),
    (3, [1, 6], 1.0),
]

# n=4
TEST_CASES += [
    (4, [0], 1.0),
    (4, [15], 1.0),
    (4, [3, 12], 1.0),
]

# n=5 (still fast enough)
TEST_CASES += [
    (5, [0], 0.9),      # allow small noise
    (5, [31], 0.9),
    (5, [5, 26], 0.9),
]
    
# ------------------------------------------------------------------
# Run tests
# ------------------------------------------------------------------
results = []
THRESHOLD_IDEAL = 0.94  # 94% is reasonable for Grover's algorithm (accounting for transpilation effects)
THRESHOLD_NOISY = 0.80

for idx, (n, marked, exp_rate) in enumerate(TEST_CASES, 1):
    # Ideal
    res_i = run_grover(n, marked, noisy=False)
    rate_i = res_i["success_rate"]
    ok_i = rate_i >= THRESHOLD_IDEAL

    # Noisy
    res_n = run_grover(n, marked, noisy=True)
    rate_n = res_n["success_rate"]
    ok_n = rate_n >= THRESHOLD_NOISY

    results.append({
        "id": idx,
        "n": n,
        "marked": marked,
        "iters": res_i["iterations"],
        "ideal_rate": rate_i,
        "ideal_ok": ok_i,
        "noisy_rate": rate_n,
        "noisy_ok": ok_n,
        "t_ideal": res_i["time"],
        "t_noisy": res_n["time"]
    })

# ------------------------------------------------------------------
# Summary table
# ------------------------------------------------------------------
df = pd.DataFrame(results)
print("\n=== Grover Test Summary ===")
print(df[["id","n","marked","iters","ideal_rate","ideal_ok","noisy_rate","noisy_ok"]].to_string(index=False))

# ------------------------------------------------------------------
# Histograms (n <= 3)
# ------------------------------------------------------------------
plot_cases = [(n, m) for n, m, _ in TEST_CASES if n <= 3]
fig, axes = plt.subplots(len(plot_cases), 2, figsize=(12, 3*len(plot_cases)))
if len(plot_cases) == 1:
    axes = [axes]

for ax_row, (n, marked) in zip(axes, plot_cases):
    i = run_grover(n, marked, noisy=False)
    nres = run_grover(n, marked, noisy=True)
    plot_histogram(i["counts"], ax=ax_row[0], title=f"n={n}, marked={marked} – ideal")
    plot_histogram(nres["counts"], ax=ax_row[1], title=f"n={n} – noisy")
plt.tight_layout()
plt.savefig("grover_test_histograms.pdf")
print("\nHistograms → grover_test_histograms.pdf")

# ------------------------------------------------------------------
# Verdict
# ------------------------------------------------------------------
ideal_pass = all(r["ideal_ok"] for r in results)
noisy_pass = all(r["noisy_ok"] for r in results)
print("\nVerdict:")
print(f"  Ideal : {'PASS' if ideal_pass else 'FAIL'}")
print(f"  Noisy : {'PASS' if noisy_pass else 'FAIL'}")