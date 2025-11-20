# max2sat_qaoa.py - Manual QAOA Implementation
import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.quantum_info import SparsePauliOp, Statevector
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel
from scipy.optimize import minimize
import time
import os

# --------------------- DIMACS Parser ---------------------
def parse_dimacs(filename):
    clauses = []
    n_vars = 0
    with open(filename, 'r') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('c') or line.startswith('%') or line == '0':
                continue
            if line.startswith('p'):
                parts = line.split()
                if len(parts) >= 3 and parts[1].lower() == 'cnf':
                    n_vars = int(parts[2])
                continue
            parts = line.split()
            if len(parts) > 0 and parts[-1] == '0':
                literals = [int(x) for x in parts[:-1]]
                if len(literals) == 2:
                    clause = []
                    for lit in literals:
                        var = abs(lit) - 1
                        negation = (lit < 0)
                        clause.append((var, negation))
                    clauses.append(clause)
    return n_vars, clauses

# --------------------- Max-2-SAT Cost Function ---------------------
def max2sat_cost(n_vars, clauses, bitstring):
    """Classical cost function: number of satisfied clauses"""
    z = [bool(int(bit)) for bit in reversed(bitstring)]
    satisfied = 0
    for clause in clauses:
        l1_var, l1_neg = clause[0]
        l2_var, l2_neg = clause[1]
        val1 = not z[l1_var] if l1_neg else z[l1_var]
        val2 = not z[l2_var] if l2_neg else z[l2_var]
        if val1 or val2:
            satisfied += 1
    return satisfied

# --------------------- Build Cost Hamiltonian ---------------------
def build_cost_hamiltonian(n_vars, clauses):
    """
    Build SparsePauliOp representing the cost Hamiltonian.
    For Max-2-SAT: we want to MINIMIZE this Hamiltonian to MAXIMIZE satisfied clauses.
    Each clause contributes: -1 if satisfied, 0 if unsatisfied.
    So H = -sum(clause_satisfied) = -num_satisfied_clauses
    """
    if n_vars == 0:
        return SparsePauliOp.from_list([("", 0.0)], num_qubits=0)
    if len(clauses) == 0:
        return SparsePauliOp.from_list([("I" * n_vars, 0.0)], num_qubits=n_vars)
    
    pauli_list = []
    for clause in clauses:
        (v1, neg1), (v2, neg2) = clause
        sign1 = -1 if neg1 else 1
        sign2 = -1 if neg2 else 1

        # For clause (x1 OR x2), satisfied when at least one is true
        # Energy: -1 if satisfied, 0 if not
        # This translates to: -0.75*I + 0.25*sign1*Z1 + 0.25*sign2*Z2 - 0.25*sign1*sign2*Z1*Z2
        
        # Constant term (negative because we want to minimize)
        pauli_str = ['I'] * n_vars
        pauli_list.append(("".join(pauli_str), -0.75))
        
        # Z on v1
        pauli_str = ['I'] * n_vars
        pauli_str[v1] = 'Z'
        pauli_list.append(("".join(pauli_str), 0.25 * sign1))
        
        # Z on v2
        pauli_str = ['I'] * n_vars
        pauli_str[v2] = 'Z'
        pauli_list.append(("".join(pauli_str), 0.25 * sign2))
        
        # Z on both
        pauli_str = ['I'] * n_vars
        pauli_str[v1] = 'Z'
        pauli_str[v2] = 'Z'
        pauli_list.append(("".join(pauli_str), -0.25 * sign1 * sign2))
    
    return SparsePauliOp.from_list(pauli_list, num_qubits=n_vars)

# --------------------- Build QAOA Circuit ---------------------
def build_qaoa_circuit(n_vars, cost_hamiltonian, mixer_type="X", p=1, params=None):
    """
    Build QAOA circuit manually:
    1. Apply Hadamards to all qubits (|+⟩^n)
    2. For each layer p:
       - Apply exp(-i*gamma*H_cost)
       - Apply exp(-i*beta*H_mixer)
    """
    qc = QuantumCircuit(n_vars)
    
    # Initial state: |+⟩^n
    qc.h(range(n_vars))
    
    # Default parameters if not provided
    if params is None:
        params = [1.0, 0.5] * p
    
    # Apply p layers of cost and mixer unitaries
    for layer in range(p):
        gamma = params[2 * layer]
        beta = params[2 * layer + 1]
        
        # Apply cost Hamiltonian: exp(-i*gamma*H_cost)
        for pauli, coeff in zip(cost_hamiltonian.paulis, cost_hamiltonian.coeffs):
            # Build circuit for exp(-i*gamma*coeff*Pauli)
            angle = 2 * gamma * coeff.real
            if abs(angle) > 1e-10:  # Skip if effectively zero
                pauli_str = str(pauli)  # Convert Pauli object to string
                _add_pauli_evolution(qc, pauli_str, angle)
        
        # Apply mixer Hamiltonian
    if mixer_type == "X":
            # X-mixer: exp(-i*beta*sum(X_i))
            for i in range(n_vars):
                qc.rx(2 * beta, i)
    elif mixer_type == "XY":
            # XY-mixer: exp(-i*beta*sum(X_i*X_j + Y_i*Y_j))
        for i in range(n_vars):
                for j in range(i + 1, n_vars):
                    # XX term
                    qc.cx(i, j)
                    qc.rz(2 * beta, j)
                    qc.cx(i, j)
                    # YY term
                    qc.cy(i, j)
                    qc.rz(2 * beta, j)
                    qc.cy(i, j)
    
    return qc

def _add_pauli_evolution(qc, pauli, angle):
    """Add exp(-i*angle*Pauli/2) to circuit"""
    pauli_str = str(pauli)
    
    # Find qubits with non-identity Paulis
    qubits = [i for i, p in enumerate(pauli_str) if p != 'I']
    
    if len(qubits) == 0:
        return  # Identity, do nothing
    
    # For Max-2-SAT, we only have Z terms, so this is simpler
    # exp(-i*angle*Z_i*Z_j*...) = CNOT ladder + RZ + CNOT ladder
    if len(qubits) == 1:
        # Single Z: just RZ
        if pauli_str[qubits[0]] == 'Z':
            qc.rz(angle, qubits[0])
        elif pauli_str[qubits[0]] == 'X':
            qc.h(qubits[0])
            qc.rz(angle, qubits[0])
            qc.h(qubits[0])
        elif pauli_str[qubits[0]] == 'Y':
            qc.sdg(qubits[0])
            qc.h(qubits[0])
            qc.rz(angle, qubits[0])
            qc.h(qubits[0])
            qc.s(qubits[0])
    else:
        # Multiple qubits: CNOT ladder to convert to all-Z, then RZ
        # Change basis if needed
        for i, q in enumerate(qubits):
            if pauli_str[q] == 'X':
                qc.h(q)
            elif pauli_str[q] == 'Y':
                qc.sdg(q)
                qc.h(q)
        
        # CNOT ladder
        for i in range(len(qubits) - 1):
            qc.cx(qubits[i], qubits[i + 1])
        
        # Apply RZ
        qc.rz(angle, qubits[-1])
        
        # Uncompute CNOT ladder
        for i in range(len(qubits) - 2, -1, -1):
            qc.cx(qubits[i], qubits[i + 1])
        
        # Uncompute basis change
        for i, q in enumerate(qubits):
            if pauli_str[q] == 'X':
                qc.h(q)
            elif pauli_str[q] == 'Y':
                qc.h(q)
                qc.s(q)

# --------------------- Evaluate Expectation Value ---------------------
def expectation_value(circuit, hamiltonian):
    """Compute <ψ|H|ψ> using statevector simulation"""
    state = Statevector.from_instruction(circuit)
    return np.real(state.expectation_value(hamiltonian))

# --------------------- QAOA Optimization ---------------------
def optimize_qaoa(n_vars, cost_hamiltonian, mixer_type="X", p=1, maxiter=200, n_restarts=5, warm_start_params=None):
    """
    Optimize QAOA parameters - minimize expectation value
    Uses multiple random restarts and warm-start strategy
    """
    def objective(params):
        qc = build_qaoa_circuit(n_vars, cost_hamiltonian, mixer_type, p, params)
        return expectation_value(qc, cost_hamiltonian)
    
    best_result = None
    best_energy = float('inf')
    
    # Warm-start: if we have params from p-1, use them as initial guess
    if warm_start_params is not None and len(warm_start_params) == 2*(p-1):
        # Extend previous params: add new layer with interpolated values
        new_gamma = warm_start_params[-2] if len(warm_start_params) >= 2 else 0.5
        new_beta = warm_start_params[-1] if len(warm_start_params) >= 1 else 0.5
        warm_start = np.concatenate([warm_start_params, [new_gamma, new_beta]])
    else:
        warm_start = None
    
    # Try multiple initializations
    for restart in range(n_restarts):
        if restart == 0 and warm_start is not None:
            # Use warm-start first
            initial_params = warm_start.copy()
        elif restart == 0:
            # First try: QAOA-inspired initialization
            # For larger problems, use smaller initial values
            if n_vars >= 8:
                initial_params = np.array([0.3, 0.3] * p)
            else:
                initial_params = np.array([0.5, 0.5] * p)
        elif restart == 1:
            # Second try: alternate initialization
            initial_params = np.array([1.0, 0.5] * p)
        else:
            # Random initialization with better distribution
            # Gamma: favor smaller values for cost, beta: favor moderate values
            gammas = np.random.uniform(0.1, 1.5, size=p)
            betas = np.random.uniform(0.1, np.pi/2, size=p)
            initial_params = np.array([[g, b] for g, b in zip(gammas, betas)]).flatten()
        
        # Try different optimizers in order of preference
        methods = ['L-BFGS-B', 'SLSQP', 'COBYLA']
        for method in methods:
            try:
                if method in ['L-BFGS-B', 'SLSQP']:
                    # Bounded optimization: gamma in [0, 2π], beta in [0, π]
                    bounds = [(0, 2*np.pi) if i % 2 == 0 else (0, np.pi) for i in range(2*p)]
                    result = minimize(objective, initial_params, method=method, 
                                    bounds=bounds, options={'maxiter': maxiter, 'ftol': 1e-6})
                else:
                    # COBYLA doesn't support bounds
                    result = minimize(objective, initial_params, method=method,
                                    options={'maxiter': maxiter})
                
                if result.success and result.fun < best_energy:
                    best_energy = result.fun
                    best_result = result
                    # If we found a very good solution, we can stop early
                    if restart > 0 and best_energy < -len(cost_hamiltonian.coeffs) * 0.9:
                        break
            except Exception as e:
                continue
        
        # Early exit if we found a very good solution
        if best_result is not None and best_energy < -len(cost_hamiltonian.coeffs) * 0.95:
            break
    
    if best_result is None:
        # Fallback: use COBYLA with default initialization
        initial_params = np.array([0.5, 0.5] * p)
        best_result = minimize(objective, initial_params, method='COBYLA', 
                              options={'maxiter': maxiter})
    
    return best_result.x, best_result.fun

# --------------------- Main QAOA Runner ---------------------
def run_qaoa_max2sat(instance_file, p=2, mixer_type="X", noise=False, shots=8192):
    n_vars, clauses = parse_dimacs(instance_file)
    print(f"Instance: {instance_file} | Vars: {n_vars} | Clauses: {len(clauses)}")

    if n_vars == 0 or len(clauses) == 0:
        return {
            "n_vars": n_vars,
            "n_clauses": len(clauses),
            "satisfied": 0,
            "total_clauses": len(clauses),
            "ratio": 0.0,
            "time": 0.0,
            "counts": {},
            "best_bitstring": "",
            "circuit_depth": 0,
            "noise": noise,
            "mixer": mixer_type
        }
    
    cost_hamiltonian = build_cost_hamiltonian(n_vars, clauses)
    
    # Use adaptive p and optimization strategy based on problem size
    if n_vars >= 10:
        # For larger problems, use warm-start with increasing p
        # Increase p more aggressively for better results
        effective_p = min(p + 2, 6)  # Use p+2 up to 6 for 10+ vars
        maxiter = 500
        n_restarts = 10
    elif n_vars >= 6:
        effective_p = min(p + 1, 5)
        maxiter = 400
        n_restarts = 7
    else:
        effective_p = p
        maxiter = 300
        n_restarts = 5
    
    # Warm-start optimization: optimize p=1, then p=2, then p=3, etc.
    start_time = time.time()
    optimal_params = None
    optimal_energy = float('inf')
    
    for current_p in range(1, effective_p + 1):
        params, energy = optimize_qaoa(n_vars, cost_hamiltonian, mixer_type, current_p,
                                      maxiter=maxiter, n_restarts=n_restarts,
                                      warm_start_params=optimal_params)
        if energy < optimal_energy:
            optimal_params = params
            optimal_energy = energy
        # Early exit if we've reached a good solution
        if optimal_energy < -len(clauses) * 0.95:
            break
    
    opt_time = time.time() - start_time
    
    # Build final circuit with optimal parameters (use the p we actually optimized)
    actual_p = len(optimal_params) // 2
    qc = build_qaoa_circuit(n_vars, cost_hamiltonian, mixer_type, actual_p, optimal_params)
    qc.measure_all()
    
    # Run on simulator
    if noise:
        # Create a simple noise model manually
        noise_model = NoiseModel()
        from qiskit_aer.noise import depolarizing_error
        # Add depolarizing noise
        error_1q = depolarizing_error(0.01, 1)
        error_2q = depolarizing_error(0.01, 2)
        noise_model.add_all_qubit_quantum_error(error_1q, ['rx', 'rz', 'h', 'x', 'y', 'z'])
        noise_model.add_all_qubit_quantum_error(error_2q, ['cx', 'cy'])
        simulator = AerSimulator(noise_model=noise_model)
    else:
        simulator = AerSimulator()
    
    # For larger problems, run multiple sampling rounds and take the best
    if n_vars >= 10:
        n_samples = 3
        sample_shots = shots // n_samples
    else:
        n_samples = 1
        sample_shots = shots
    
    all_counts = {}
    best_bitstring = None
    best_satisfied = -1
    
    for sample_round in range(n_samples):
        transpiled = transpile(qc, simulator)
        job = simulator.run(transpiled, shots=sample_shots)
        result_data = job.result()
        round_counts = result_data.get_counts(0)
        
        # Merge counts
        for bitstring, count in round_counts.items():
            all_counts[bitstring] = all_counts.get(bitstring, 0) + count
        
        # Check if this round found a better solution
        round_best = max(round_counts, key=round_counts.get)
        round_satisfied = max2sat_cost(n_vars, clauses, round_best)
        if round_satisfied > best_satisfied:
            best_satisfied = round_satisfied
            best_bitstring = round_best
    
    # Final check: make sure we have the globally best from all counts
    counts = all_counts
    for bitstring in counts:
        satisfied_check = max2sat_cost(n_vars, clauses, bitstring)
        if satisfied_check > best_satisfied:
            best_satisfied = satisfied_check
            best_bitstring = bitstring
    
    satisfied = best_satisfied

    return {
        "n_vars": n_vars,
        "n_clauses": len(clauses),
        "satisfied": satisfied,
        "total_clauses": len(clauses),
        "ratio": satisfied / len(clauses) if len(clauses) > 0 else 0.0,
        "time": opt_time,
        "counts": counts,
        "best_bitstring": best_bitstring,
        "circuit_depth": qc.depth(),
        "noise": noise,
        "mixer": mixer_type
    }

# --------------------- Experiment Suite ---------------------
if __name__ == "__main__":
    script_dir = os.path.dirname(os.path.abspath(__file__))
    
    instances = [
        os.path.join(script_dir, "instances", "trivial.cnf"),
        os.path.join(script_dir, "instances", "easy4.cnf"),
        os.path.join(script_dir, "instances", "conflict.cnf"),
        os.path.join(script_dir, "instances", "medium10.cnf"),
        os.path.join(script_dir, "instances", "unsat.cnf"),
]

    results = []
    for inst in instances:
        for mixer in ["X", "XY"]:
            for noise in [False, True]:
                if not os.path.exists(inst):
                    print(f"Skipping missing {inst}")
                    continue
                print(f"Running {inst} | mixer={mixer} | noise={noise}")
                res = run_qaoa_max2sat(inst, p=3, mixer_type=mixer, noise=noise)
                res["instance"] = os.path.basename(inst)
                results.append(res)

    # Create results directory if it doesn't exist
    results_dir = os.path.join(script_dir, "results")
    os.makedirs(results_dir, exist_ok=True)

    # Save results
    import pandas as pd
    df = pd.DataFrame(results)
    df.to_csv(os.path.join(results_dir, "qaoa_results.csv"))
    df.to_pickle(os.path.join(results_dir, "qaoa_results.pkl"))
    print("All experiments completed.")
    
    # Create pass/fail summary table
    print("\n" + "="*80)
    print("QAOA RESULTS SUMMARY - PASS/FAIL ANALYSIS")
    print("="*80)
    
    summary_data = []
    for res in results:
        # Determine pass/fail: pass if ratio >= 0.95 (95% or more clauses satisfied)
        # For instances with 0 clauses, mark as N/A
        if res["total_clauses"] == 0:
            status = "N/A"
        elif res["ratio"] >= 0.95:
            status = "PASS"
        elif res["ratio"] >= 0.8:
            status = "PARTIAL"
        else:
            status = "FAIL"
        
        summary_data.append({
            "Instance": res["instance"],
            "Mixer": res["mixer"],
            "Noise": "Yes" if res["noise"] else "No",
            "Satisfied": f"{res['satisfied']}/{res['total_clauses']}",
            "Ratio": f"{res['ratio']:.3f}",
            "Status": status,
            "Time (s)": f"{res['time']:.2f}"
        })
    
    summary_df = pd.DataFrame(summary_data)
    print("\n" + summary_df.to_string(index=False))
    
    # Calculate statistics
    print("\n" + "-"*80)
    print("STATISTICS:")
    print("-"*80)
    
    if len(summary_data) > 0:
        total = len(summary_data)
        passed = sum(1 for s in summary_data if s["Status"] == "PASS")
        partial = sum(1 for s in summary_data if s["Status"] == "PARTIAL")
        failed = sum(1 for s in summary_data if s["Status"] == "FAIL")
        na = sum(1 for s in summary_data if s["Status"] == "N/A")
        
        print(f"Total experiments: {total}")
        print(f"  PASS (≥95%):     {passed:3d} ({100*passed/total:.1f}%)")
        print(f"  PARTIAL (≥80%):  {partial:3d} ({100*partial/total:.1f}%)")
        print(f"  FAIL (<80%):     {failed:3d} ({100*failed/total:.1f}%)")
        if na > 0:
            print(f"  N/A (0 clauses): {na:3d} ({100*na/total:.1f}%)")
        
        # By mixer type
        print("\nBy Mixer Type:")
        for mixer in ["X", "XY"]:
            mixer_results = [s for s in summary_data if s["Mixer"] == mixer]
            if mixer_results:
                mixer_passed = sum(1 for s in mixer_results if s["Status"] == "PASS")
                print(f"  {mixer}-mixer: {mixer_passed}/{len(mixer_results)} passed ({100*mixer_passed/len(mixer_results):.1f}%)")
        
        # By noise
        print("\nBy Noise Setting:")
        for noise_setting in ["No", "Yes"]:
            noise_results = [s for s in summary_data if s["Noise"] == noise_setting]
            if noise_results:
                noise_passed = sum(1 for s in noise_results if s["Status"] == "PASS")
                print(f"  {noise_setting} noise: {noise_passed}/{len(noise_results)} passed ({100*noise_passed/len(noise_results):.1f}%)")
    
    print("\n" + "="*80)
