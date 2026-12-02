"""Finite-window moments of matched complex power. Requires Python 3 and NumPy."""
from itertools import combinations
from math import ceil, sqrt
import sys
import numpy as np

from first_mode_power import TOTAL_LENGTH, single_images, windows


def directions(b):
    x, y = b.real, b.imag
    return (x, y, (x + y) / sqrt(2), (x - y) / sqrt(2))


def gauss_unit(nodes):
    x, w = np.polynomial.legendre.leggauss(nodes)
    return (1 + x) / 2, w / 2


def trace_product(a, b):
    return np.einsum('ij,ji->', a, b)


def sine_cumulants(kernel, f):
    a = f[:, None] * kernel
    b = f[:, None] * a
    square = a @ a
    second = np.trace(b) - np.trace(square)
    fourth = (np.dot(f**4, np.diag(kernel))
              - 4 * trace_product(f[:, None] * b, a)
              - 3 * trace_product(b, b)
              + 12 * trace_product(b, square)
              - 6 * trace_product(square, square))
    return second, fourth


def power_raw(projection_cumulants, length):
    """Projections are centered. Return raw first and second moments of I."""
    variance, k4 = np.array(projection_cumulants).T
    mean = sum(variance[:2]) / length
    second = (2 / 3) * sum(k4 + 3 * variance**2) / length**2
    return np.array([mean, second])


def sine_raw(length, efficiency, nodes):
    u, w = gauss_unit(nodes)
    x = length * u
    weight = np.sqrt(length * w)
    kernel = efficiency * np.outer(weight, weight) * np.sinc(x[:, None] - x)
    _, b = windows(u)
    return power_raw([sine_cumulants(kernel, f) for f in directions(b)], length)


def jitter_raw(length, efficiency, nodes):
    unit, w = gauss_unit(nodes)
    moments = np.zeros(2)
    for shift, shift_weight in zip(unit, w):
        cells = np.arange(-1, length) + shift
        lo = np.maximum(0, cells)
        width = np.minimum(length, cells + 1) - lo
        x = lo[:, None] + width[:, None] * unit
        _, b = windows(x / length)
        cumulants = []
        for f in directions(b):
            m1, m2, m3, m4 = (efficiency * width * ((f**k) @ w)
                              for k in (1, 2, 3, 4))
            assert abs(sum(m1)) < 2e-11
            second = m2 - m1**2
            fourth = m4 - 4*m1*m3 - 3*m2**2 + 12*m1**2*m2 - 6*m1**4
            cumulants.append((sum(second), sum(fourth)))
        moments += shift_weight * power_raw(cumulants, length)
    return moments


def check_enumeration():
    kernel = np.array([[.4, .12, -.03], [.12, .55, .10], [-.03, .10, .33]])
    f = np.array([1+.4j, .5-1.3j, -.8+.2j])
    ensemble = kernel @ np.linalg.inv(np.eye(3) - kernel)
    mass_empty = np.linalg.det(np.eye(3) - kernel)
    expected = np.zeros(2)
    for size in range(4):
        for subset in combinations(range(3), size):
            ids = list(subset)
            probability = mass_empty * np.linalg.det(ensemble[np.ix_(ids, ids)])
            centered = sum(f[ids]) - np.dot(f, np.diag(kernel))
            expected += probability * np.array([abs(centered)**2, abs(centered)**4])
    formula = power_raw([sine_cumulants(kernel, t) for t in directions(f)], 1)
    np.testing.assert_allclose(expected, formula, rtol=1e-13)


def cantelli(length, null, alternative):
    copies = TOTAL_LENGTH // length
    mean0, mean1 = null[0], alternative[0]
    var0, var1 = null[1] - mean0**2, alternative[1] - mean1**2
    threshold = mean0 + sqrt(19 * var0 / copies)
    gap = max(0, mean1 - threshold)
    power = gap**2 / (gap**2 + var1 / copies)
    return mean0, var0, mean1, var1, threshold, power


def check_jitter_sampling():
    rng = np.random.default_rng(20261202)
    for p in (1., .8):
        expected = jitter_raw(16, p, 24)
        power = np.concatenate([single_images(rng, 16, p, 2000, False)[:, 1]
                                for _ in range(60)])
        observed = np.column_stack([power, power**2])
        se = observed.std(axis=0, ddof=1) / sqrt(len(power))
        z = (observed.mean(axis=0) - expected) / se
        print('jitter simulation standardized discrepancies of E[I], E[I^2]', p, z)


if __name__ == '__main__':
    check_enumeration()
    if '--mc' in sys.argv:
        check_jitter_sampling()
    print('p L | jitter mean variance | sine mean variance | threshold lower_power M80')
    for efficiency in (1., .8):
        for length in (16, 32, 64):
            rows = []
            for level in (2, 3):
                jitter = jitter_raw(length, efficiency, 8 * level)
                sine = sine_raw(length, efficiency, length * level + 32)
                rows.append(cantelli(length, jitter, sine))
            np.testing.assert_allclose(rows[0], rows[1], rtol=1e-8, atol=1e-12)
            mu0, v0, mu1, v1, _, _ = rows[1]
            required = ceil(((sqrt(19*v0) + 2*sqrt(v1)) / (mu1-mu0))**2)
            print(efficiency, length, *(f'{a:.10g}' for a in rows[1]), required)
