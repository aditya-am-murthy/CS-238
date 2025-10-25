def integer_factorization(N):
    if N < 2:
        return "Invalid input: N must be >= 2"
    factors = []
    count = 0
    while N % 2 == 0:
        count += 1
        N //= 2
    if count > 0:
        factors.append(f"2^{count}" if count > 1 else "2")

    i = 3
    while i * i <= N:
        count = 0
        while N % i == 0:
            count += 1
            N //= i
        if count > 0:
            factors.append(f"{i}^{count}" if count > 1 else str(i))
        i += 2

    if N > 1:
        factors.append(str(N))
    return " x ".join(factors)

print("Factorization of 315:", integer_factorization(315))
print("Factorization of 17:", integer_factorization(17))
print("Factorization of 1024:", integer_factorization(1024))