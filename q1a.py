import numpy as np
from math import factorial, log

ns = [2, 5, 10, 20, 50, 100, 500]

print("n\t\texact\t\t\tsterling\t\t% error")
print("-" * 70)

for n in ns:
    exact = log(factorial(n))
    sterling = n * log(n) - n
    err = abs(exact - sterling) / exact * 100
    print(f"{n}\t\t{exact:.4f}\t\t\t{sterling:.4f}\t\t\t{err:.2f}%")
