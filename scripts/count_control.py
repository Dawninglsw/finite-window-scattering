"""Count-only control for two unit-density processes in independent windows."""

from math import comb, fsum, sqrt
import numpy as np
from numpy.polynomial.legendre import leggauss


def binomial(n, p):
    p = min(1.0, max(0.0, float(p)))
    return np.array([comb(n, k) * p**k * (1-p)**(n-k) for k in range(n+1)])


def sine_eigenvalues(length, per_cell):
    nodes, weights = leggauss(per_cell)
    x = (np.arange(length)[:, None] + (1+nodes)/2).ravel()
    w = np.tile(np.sqrt(weights/2), length)
    kernel = (w[:, None] * np.sinc(x[:, None] - x[None, :])) * w[None, :]
    eig = np.linalg.eigvalsh(kernel)
    assert eig.min() > -1e-11 and eig.max() < 1+1e-11
    assert abs(eig.sum()-length) < 1e-10
    return np.clip(eig, 0, 1)


def sine_counts(eig, p):
    probs = np.array([1.0])
    for prob in p*eig:
        probs = np.convolve(probs, [1-prob, prob])
    return probs


def sine_variance_from_pairs(length):
    """Independent second-moment check from the triangular overlap integral."""
    nodes, weights = leggauss(16)
    offsets = np.arange(length)[:, None] + (nodes+1)/2
    overlap = (length-offsets)*np.sinc(offsets)**2
    return length-float(np.sum(overlap*weights))


def jitter_counts(length, p):
    probs = np.zeros(length+2)
    for n, weight in [(length-1, 1/6), (length, 2/3), (length+1, 1/6)]:
        probs[:n+1] += weight * binomial(n, p)
    return probs


def upper_tail_rule(m, q0, q1, alpha=.05):
    """Reject above k, randomize at k. Returns power, k and tie probability."""
    h0, h1 = binomial(m, q0), binomial(m, q1)
    accum = 0.0
    for k in range(m, -1, -1):
        if accum+h0[k] >= alpha:
            gamma = (alpha-accum)/h0[k]
            assert abs(fsum(h0[k+1:])+gamma*h0[k]-alpha) < 1e-12
            return fsum(h1[k+1:])+gamma*h1[k], k, gamma
        accum += h0[k]
    raise ArithmeticError("failed to locate binomial critical value")


def compare(length, pct, eigenvalues, budget=2048):
    p, m = pct/100, budget//length
    h0, h1 = jitter_counts(length, p), sine_counts(eigenvalues, p)
    n0, n1 = np.arange(len(h0)), np.arange(len(h1))
    for probs, n in ((h0, n0), (h1, n1)):
        assert abs(fsum(probs)-1) < 2e-12 and abs(probs @ n-length*p) < 1e-10
    assert abs(h0 @ (n0-length*p)**2 - (p*(1-p)*length+p*p/3)) < 1e-10
    # Certified for the continuum h0; numerical approximation of h1 only.
    # Include the first available level with zero size under the null.
    d0, d1 = abs(100*n0-pct*length), abs(100*n1-pct*length)
    radii = sorted(set(d1[d1 <= max(d0[h0>0])+100]) - {0})
    best = (0.0,)
    for radius in radii:
        q0, q1 = fsum(h0[d0>=radius]), fsum(h1[d1>=radius])
        if q1 <= q0:
            continue
        power, k, gamma = upper_tail_rule(m, q0, q1)
        if power > best[0]:
            best = power, radius/100, k, gamma, q0, q1

    # Upper bound for ANY count-only test at alpha=.05 via Hellinger affinity.
    single_affinity = fsum(np.sqrt(h0 * h1[:len(h0)]))
    affinity = min(1.0, single_affinity)**m
    upper = 1.0
    if affinity > sqrt(.05):
        upper = (sqrt(.05)*affinity + sqrt(.95)*sqrt(1-affinity**2))**2
    assert best[0] <= upper+1e-10
    return (*best, upper)


def main():
    print("L,p,power,radius,k,tie,q0,q1,all_count_power_upper")
    for length in [8, 16, 32, 64]:
        grids = [sine_eigenvalues(length, order) for order in (8, 10)]
        variance = sine_variance_from_pairs(length)
        assert all(abs(np.sum(eig*(1-eig))-variance)<1e-8 for eig in grids)
        for pct in [100, 95, 80]:
            rows = [compare(length, pct, eig) for eig in grids]
            assert np.max(abs(np.subtract(*rows))) < 2e-8
            print(f"{length},{pct}," + ",".join(f"{x:.10g}" for x in rows[-1]))
        h1 = sine_counts(grids[-1], 1.)
        q = fsum(h1[abs(np.arange(len(h1))-length)>=2])
        print(f"zero false positives: L={length} power={-np.expm1((2048//length)*np.log1p(-q)):.9f}")


if __name__ == "__main__":
    main()
