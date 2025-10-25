#bernstein_vazirani_classical.py
#classical solution to the Bernstein-Vazirani problem

def bernstein_vazirani_classical(f, n):
    a=[0]*n
    b=f(0)

    for i in range(n):
        x=1<<i
        f_x=f(x)
        a[i]=f_x^b
    
    return a,b