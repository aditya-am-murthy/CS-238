#grover_classical.py
#classical solution to the Grover problem

def grover_brute_force(n, f):
    for x in range(1<<n):
        if(f(x)==1):
            return 1
    return 0