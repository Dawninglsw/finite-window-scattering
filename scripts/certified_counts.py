"""A rational finite-window certificate. Python 3 standard library only."""
from fractions import Fraction as F
from math import comb, factorial, isqrt, prod


# Candidates only. Every spectral inequality below is checked using integers.
LEVELS = {
    8: [99999984, 99999982, 99999863, 99996740, 99940992, 99250434,
        93665208, 69883546, 29937486, 6424188, 819438, 75958, 5613, 331],
    16: [99999984]*8 + [99999975, 99999839, 99998077, 99978841, 99803270,
         98504061, 91395699, 67986114, 31926881, 8633725, 1534910,
         211209, 24476, 2463, 207],
}
LEVEL_SCALE = 10**8
MATRIX_SCALE = 10**16
PI_APPROX = F(314159265359, 10**11)


def arctan_enclosure(inverse, terms):
    value = sum(F((-1)**k, (2*k+1)*inverse**(2*k+1)) for k in range(terms))
    next_value = value + F((-1)**terms, (2*terms+1)*inverse**(2*terms+1))
    return min(value, next_value), max(value, next_value)


def check_pi():
    a, b = arctan_enclosure(5, 16)
    c, d = arctan_enclosure(239, 4)
    # Machin's identity: pi = 16 atan(1/5) - 4 atan(1/239).
    assert PI_APPROX-F(1, 10**11) < 16*a-4*d <= 16*b-4*c < PI_APPROX+F(1, 10**11)


def moment(n, k):
    # Integral of x^k P_n(x) dx/2 on [-1,1], by Rodrigues' formula.
    if k < n or (k-n)%2:
        return F(0)
    return F(factorial(k), prod(range(k-n, 0, -2))*prod(range(k+n+1, 0, -2)))


def spectral_blocks(length):
    degree = {8: 26, 16: 40}[length]
    terms = 136
    c = length*PI_APPROX / 2
    cutoff = 26**(terms+1) * F(1, factorial(terms+1))
    eps = (4*(8*F(1,10**11) + cutoff + F(terms+1, 2*10**30)) +
           F(4*(degree+1)*(2*degree+1), 2*MATRIX_SCALE))
    assert eps < F(1,10**9)
    coeff = [F(round(10**30 * (-1)**(k//2) * c**k / factorial(k)), 10**30)
             for k in range(terms+1)]
    moments = [[moment(n,k) for k in range(terms+1)] for n in range(degree+1)]
    blocks = []
    for parity in (0,1):
        indices = list(range(parity, degree+1, 2))
        r = [[round(MATRIX_SCALE * sum(coeff[k]*moments[i][k]*moments[j][k]
                         for k in range(max(i,j), terms+1, 2))) for j in indices]
             for i in indices]
        # Congruence-scaled Gram matrix of the rounded compression, times MATRIX_SCALE^2.
        gram = [[length*(2*i+1)*(2*j+1)*sum(
            r[a][s]*(2*k+1)*r[b][s] for s,k in enumerate(indices))
                 for b,j in enumerate(indices)] for a,i in enumerate(indices)]
        blocks.append((indices, gram))
    return blocks


def positive_inertia(indices, gram, threshold):
    a = [row[:] for row in gram]
    assert MATRIX_SCALE**2 % LEVEL_SCALE == 0
    for j,n in enumerate(indices):
        a[j][j] -= threshold*(MATRIX_SCALE**2//LEVEL_SCALE)*(2*n+1)
    # Fraction-free symmetric elimination. The LDL pivot is the ratio
    # of consecutive leading principal determinants (the Bareiss diagonals).
    pos, previous = 0, 1
    for i in range(len(a)):
        pivot = a[i][i]
        assert pivot != 0
        pos += int((pivot>0) == (previous>0))
        for j in range(i+1, len(a)):
            for k in range(j, len(a)):
                entry, rem = divmod(a[j][k]*pivot-a[j][i]*a[i][k], previous)
                assert rem == 0
                a[j][k] = a[k][j] = entry
        previous = pivot
    return pos


def spectral_lower(length):
    blocks = spectral_blocks(length)
    for threshold in set(LEVELS[length]):
        needed = sum(v>=threshold for v in LEVELS[length])
        assert sum(positive_inertia(indices, gram, threshold)
                   for indices, gram in blocks) >= needed
    # sigma(full) >= sqrt(threshold) - 1e-9, hence lambda(full) > threshold-1e-8.
    return [F(v-1, LEVEL_SCALE) for v in LEVELS[length]]


def bernoulli_sum(probs):
    law = [F(1)]
    for p in probs:
        a = [v*(1-p) for v in law] + [F(0)]
        for j,v in enumerate(law):
            a[j+1] += p*v
        law = a
    return law


def lattice_count(length, p):
    law = [F(0)]*(length+2)
    for n,weight in [(length-1,F(1,6)), (length,F(2,3)), (length+1,F(1,6))]:
        for k in range(n+1):
            law[k] += weight * comb(n,k)*p**k*(1-p)**(n-k)
    assert sum(law)==1
    return law


def sqrt_floor(value, scale=10**18):
    return F(isqrt(value.numerator*scale**2//value.denominator), scale)


def main():
    check_pi()
    p, alpha, images = F(4,5), F(1,20), 128
    half = spectral_lower(8)
    tail = sum(bernoulli_sum([p*x for x in half])[10:])
    # Negative association for disjoint half-windows and independence between images.
    # Report a rounded-down tail before exponentiating to keep integer sizes modest.
    tail = F((10**14*tail).__floor__(),10**14)
    split_power = 1 - (1-alpha)*(1-tail)**(2*images)
    assert tail >= F(157589827626, 10**14)
    assert split_power > F(36557834, 10**8)
    assert 1 - (1-tail)**(2*images) > F(332187, 10**6)
    print("Half-window tail lower, randomized split-test power lower:",
          float(tail), float(split_power))

    lower = spectral_lower(16)
    alt = bernoulli_sum([p*x for x in lower])
    null = lattice_count(16,p)
    affinity = sum(sqrt_floor(a*b) for a,b in zip(alt,null))**images
    # Test data processing for affinity. At beta>=b>alpha, the largest
    # binary affinity with null size<=alpha occurs at (alpha,b).
    b = F(3375,10000)
    binary_upper = sqrt_floor(alpha*b) + sqrt_floor((1-alpha)*(1-b)) + F(2,10**18)
    assert affinity > binary_upper
    # Monotone coupling of the Bernoulli spectra of the truncated and true
    # sine counts. The exact trace of the unthinned finite-interval kernel is 16.
    tv = images*p*(16-sum(lower))
    assert 16 - sum(lower) == F(404, 10**8)
    assert tv == F(413696, 10**9)
    assert b+tv == F(337913696, 10**9)
    print("Full-window trace deficit, product TV bound, all-total-tests power upper:",
          float(16-sum(lower)), float(tv), float(b+tv))


if __name__ == "__main__":
    main()
