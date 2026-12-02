"""Characteristic functions for two unit-density processes on the infinite line."""
import math
from functools import lru_cache

import numpy as np


@lru_cache(None)
def unit_rule(order):
    nodes, weights = np.polynomial.legendre.leggauss(order)
    return (1 + nodes) / 2, weights / 2


def response(u, projection=0.):
    angle = 2 * np.pi * u
    real = 2 * (np.cos(angle) - np.cos(2 * angle))
    imag = -4 * np.sin(angle) + 2 * np.sin(2 * angle)
    return (np.cos(projection) * real + np.sin(projection) * imag) / np.sqrt(14)


def sine_cf(length, p, order, t=1.0, projection=0.):
    """Characteristic function of sum Re b; sinc uses the pi normalization."""
    u, w = unit_rule(order)
    x = length * u
    sqrt_w = np.sqrt(length * w)
    kernel = np.sinc(x[:, None] - x) * sqrt_w[:, None] * sqrt_w
    increment = p * np.expm1(1j * t * response(u, projection))
    return np.linalg.det(np.eye(order) + increment[:, None] * kernel)


def jitter_cf(length, p, order, t=1.0, projection=0.):
    """Condition on the common shift; integrate over each intersected unit cell."""
    u, w = unit_rule(order)
    starts = np.arange(-1, length)
    total = 0j
    for shift, weight in zip(u, w):
        left = np.maximum(starts + shift, 0)
        width = np.minimum(starts + shift + 1, length) - left
        x = left[:, None] + width[:, None] * u
        increments = np.expm1(1j * t * response(x / length, projection)) @ w
        total += weight * np.prod(1 + p * width * increments)
    return total


def binomial_pmf(n, q):
    return np.array([math.comb(n, i) * q**i * (1-q)**(n-i) for i in range(n+1)])


def lower_tail_test(n, null_q, alt_q, alpha=0.05):
    null, alt = (binomial_pmf(n, q) for q in (null_q, alt_q))
    return lower_tail(null, alt, alpha)


def lower_tail(null, alt, alpha=.05):
    assert abs(null.sum()-1) < 1e-12 and abs(alt.sum()-1) < 1e-12
    boundary = np.searchsorted(np.cumsum(null), alpha)
    tie = (alpha - null[:boundary].sum()) / null[boundary]
    assert 0 <= tie <= 1
    return boundary, tie, alt[:boundary].sum() + tie * alt[boundary]


def two_coin_total(q, q_double, images):
    # Within a frame the two flips share their random projection angle.
    # E[w^2] = (3 + 4 E cos(tR) + E cos(2tR))/8.
    second = (4*q + q_double - 1) / 4
    single = [1-2*q+second, 2*(q-second), second]
    assert min(single) >= 0
    distribution = np.ones(1)
    for _ in range(images):
        distribution = np.convolve(distribution, single)
    return distribution


def bit_probability(cf):
    return (1 + cf.real) / 2


def radial_bits(length, p, angles, jitter_order, sine_order, t):
    # Uniform projection turns cos(t * projection) into J0(t * abs(F)).
    # The real part of the characteristic function has period pi in angle.
    result = np.zeros(2)
    for angle in np.arange(angles) * (np.pi / angles):
        result += [bit_probability(jitter_cf(length, p, jitter_order, t, angle)),
                   bit_probability(sine_cf(length, p, sine_order, t, angle))]
    return result / angles


def matched_efficiency(length, target):
    """Bracket a jitter efficiency giving the same bit law as a full sine image."""
    low, high = 0.8, 1.
    def gap(p):
        return bit_probability(jitter_cf(length, p, 20)) - target
    if gap(low) * gap(high) > 0:
        return None
    for _ in range(44):
        mid = (high + low) / 2
        if gap(mid) * gap(low) <= 0:
            high = mid
        else:
            low = mid
    return (low + high) / 2


def main():
    # Fourier weight is the real part of the existing complex matched window.
    from first_mode_power import windows
    u, w = unit_rule(32)
    assert np.max(abs(windows(u)[1].real - response(u))) < 1e-13
    assert np.max(abs(windows(u)[1].imag - response(u, np.pi/2))) < 1e-13
    assert abs(w @ response(u)) < 1e-13
    assert abs(w @ response(u)**2 - 2/7) < 1e-13
    print('L M p q_jitter q_sine cutoff tie power')
    max_delta = 0
    for length in (8, 16, 32, 64):
        for p in (1., .95, .8):
            j = jitter_cf(length, p, 24)
            s = sine_cf(length, p, 3*length+24)
            delta = max(abs(j-jitter_cf(length, p, 14)),
                        abs(s-sine_cf(length, p, 2*length+24)))
            max_delta = max(max_delta, delta)
            assert delta < 2e-9
            qj, qs = map(bit_probability, (j, s))
            assert qs < qj
            m = 2048 // length
            k, tie, power = lower_tail_test(m, qj, qs)
            print(f'{length} {m} {p:.2f} {qj:.9f} {qs:.9f} {k} {tie:.7f} {power:.8f}')
            if p == 1:
                match = matched_efficiency(length, qs)
                if match is not None:
                    print(f'  Same bit law as full sine at jitter efficiency {match:.10f}')
        assert abs(jitter_cf(length, 0, 12) - 1) < 1e-13
    print(f'Maximum CF change on refinement: {max_delta:.3g}')
    print('Power-only readout: L p t q_jitter q_sine power_one power_two')
    for length in (8,16,32,64):
        for p in (1., .95, .8):
            t = .75
            coarse = radial_bits(length, p, 16, 14, 2*length+24, t)
            fine = radial_bits(length, p, 32, 24, 3*length+24, t)
            assert max(abs(fine - coarse)) < 1e-9
            double = radial_bits(length, p, 32, 24, 3*length+24, 2*t)
            assert max(abs(double - radial_bits(length, p, 16, 14, 2*length+24, 2*t))) < 1e-9
            m = 2048//length
            _, _, power = lower_tail_test(m, *fine)
            totals = [two_coin_total(q, q_double, m) for q, q_double in zip(fine, double)]
            _, _, power_two = lower_tail(*totals)
            print(f'{length} {p:.2f} {t} {fine[0]:.9f} {fine[1]:.9f} {power:.8f} {power_two:.8f}')


if __name__ == '__main__':
    main()

