#deutsch_jozsa_classical.py
#classical solution to the Deutsch-Jozsa problem

def deutsch_jozsa_classical(f, n):
    if n==0:
        return 0 

    quer=(1<<(n-1))+1
    f_0=f(0)
    
    for x in range(1, quer):
        if f(x)!=f_0:
            return 1
    
    return 0