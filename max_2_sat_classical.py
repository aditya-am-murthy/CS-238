import itertools

def max2sat_decision(t, dimacs_str):
    lines = dimacs_str.strip().split('\n')
    num_vars = 0
    for line in lines:
        if line.startswith('p cnf'):
            parts = line.split()
            num_vars = int(parts[2])
            break
    clauses = []
    for line in lines:
        if not line.startswith('p') and line.strip():
            parts = list(map(int, line.split()[:-1]))
            if len(parts) == 2:
                clauses.append(parts)

    for assign_tuple in itertools.product([False, True], repeat=num_vars):
        assign = [False] + list(assign_tuple)
        satisfied = 0
        for clause in clauses:
            lit1, lit2 = clause
            val1 = assign[abs(lit1)] if (lit1 > 0 ) else not assign[abs(lit1)]
            val2 = assign[abs(lit2)] if (lit2 > 0 ) else not assign[abs(lit2)]
            if val1 or val2:
                satisfied += 1
        if satisfied >= t:
            return 1
    return 0

example_1 = """p cnf 7 9
2 3 0
3 -6 0
-4 -5 0
3 -7 0
-4 -6 0
4 -5 0
-5 6 0
4 -1 0
5 1 0"""
print("Max2SAT decision for t=8:", max2sat_decision(8, example_1))

example_2 = """p cnf 3 2
1 2 0
-1 3 0"""
print("Max2SAT decision for t=2:", max2sat_decision(2, example_2))
print("Max2SAT decision for t=3:", max2sat_decision(3, example_2))