## 3. Instructions

### README: QAOA Max-2-SAT Solver

#### Overview

This implementation solves Max-2-SAT problems using the Quantum Approximate Optimization Algorithm (QAOA). The solver reads DIMACS CNF format files and uses quantum simulation to find approximate solutions that maximize the number of satisfied clauses.

#### Requirements

```bash
pip install qiskit qiskit-aer numpy scipy pandas matplotlib seaborn jupyter
```

#### Input Format

The program accepts DIMACS CNF format files. Each file should:

1. Start with optional comment lines (beginning with `c`)
2. Contain a header line: `p cnf <n_vars> <n_clauses>`
3. List clauses, one per line, with literals separated by spaces and ending with `0`

**Example input file (`example.cnf`):**
```
c Example Max-2-SAT instance
p cnf 3 2
1 2 0
-1 3 0
```

This represents:
- 3 variables (x1, x2, x3)
- 2 clauses: (x1 ∨ x2) and (-x1 ∨ x2)

#### Running the Program

**Basic usage:**
```bash
python3 max_2_sat_quantum.py
```

This runs the default test suite on all testcases in the `instances/` directory.

**Programmatic usage:**
```python
from max_2_sat_quantum import run_qaoa_max2sat

result = run_qaoa_max2sat(
    instance_file='instances/example.cnf',
    p=3,                    # QAOA depth/layer count
    mixer_type='X',         # Mixer type: 'X' or 'XY'
    noise=False,            # Whether to use noise model
    shots=8192              # Number of measurement shots
)

print(f"Satisfied: {result['satisfied']}/{result['total_clauses']} clauses")
print(f"Best solution: {result['best_bitstring']}")
print(f"Execution time: {result['time']:.2f} seconds")
```

#### Parameters

- **`instance_file`**: Path to DIMACS CNF file
- **`p`**: QAOA depth (default: 3). Higher p improves solution quality but increases runtime
- **`mixer_type`**: `'X'` (standard) or `'XY'` (parity-preserving)
- **`noise`**: `True` to simulate hardware noise, `False` for ideal simulation
- **`shots`**: Number of measurement shots (default: 8192). More shots improve statistics

#### Output

The program outputs:

1. **Console output**: Progress messages and a summary table showing:
   - Instance name
   - Mixer type
   - Noise setting
   - Number of satisfied clauses
   - Satisfaction ratio
   - Pass/Fail status
   - Execution time

2. **Results files** (in `results/` directory):
   - `qaoa_results.csv`: CSV file with all experimental results
   - `qaoa_results.pkl`: Pickle file for programmatic access

3. **Summary statistics**:
   - Overall pass/fail rates
   - Breakdown by mixer type
   - Breakdown by noise setting

#### Understanding the Output

**Satisfaction Ratio**: The fraction of clauses satisfied by the best solution found.
- **PASS** (>95%): Excellent solution
- **PARTIAL** (80-95%): Good solution
- **FAIL** (<80%): Poor solution

**Best Bitstring**: The binary solution found, where each bit represents a variable assignment (0=false, 1=true). The bitstring is in little-endian format (first bit = variable 0).

**Execution Time**: Time spent optimizing QAOA parameters. Does not include final sampling time.

#### Example Output

```
Running instances/trivial.cnf | mixer=X | noise=False
Instance: instances/trivial.cnf | Vars: 2 | Clauses: 1

================================================================================
QAOA RESULTS SUMMARY - PASS/FAIL ANALYSIS
================================================================================
    Instance Mixer Noise Satisfied Ratio  Status Time (s)
 trivial.cnf     X    No       1/1 1.000    PASS     0.45
```