#simon_classical.py
#classical solution to the Simon problem

from collections import defaultdict

def simon_brute_force(n, f):
    val_x = defaultdict(list)
    for x in range(1 << n):
        val_x[f(x)].append(x)
    
    s_choices = set()
    for x in val_x.values():
        if len(x) > 2:
            raise ValueError("2+ inputs map to output")
        if len(x) == 2:
            cand = x[0] ^ x[1]
            s_choices.add(cand)
    
    if len(s_choices) > 1:
        raise ValueError("multiple s's found")
    elif len(s_choices) == 0:
        return '0' * n
    else:
        s = next(iter(s_choices))
        return bin(s)[2:].zfill(n)