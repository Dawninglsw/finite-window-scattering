"""Powers of two-projection encodings of one scalar intensity. Use --soft for epsilon=.01."""

import argparse
from functools import lru_cache
from math import comb, sqrt
from pathlib import Path
import sys

import numpy as np
from numpy.polynomial.polynomial import polymul, polypow


def coefficient_row(trials, successes):
    # Powers of z centered on zero: w=(2+z+z^-1)/4.
    plus = np.array([0.25, 0.5, 0.25])
    minus = np.array([-0.25, 0.5, -0.25])
    return comb(trials, successes) * polymul(
        polypow(plus, successes), polypow(minus, trials - successes)
    )


def repeated_convolution(pmf, frames=128):
    total = np.ones(1)
    for _ in range(frames):
        total = np.convolve(total, pmf)
    return total


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", nargs="?", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--soft", action="store_true",
                        help="also check the epsilon=0.01 one-bit test on the finer grid")
    args = parser.parse_args()
    sys.path.insert(0, str(args.package.resolve() / "scripts"))
    from first_mode_binary import lower_tail, radial_bits

    configs = [(16, 16, 56, False), (32, 24, 72, False)]
    if args.soft:
        from soft_jitter import jumps, soft_characteristic
        from first_mode_binary import sine_cf
        soft_mass = jumps(48, 0.01)
        configs.append((32, 24, 72, True))
    for angles, cell_order, sine_order, soft in configs:
        @lru_cache(None)
        def radial(r_squared):
            if r_squared == 0:
                return np.ones(2)
            if soft:
                theta = np.arange(angles) * np.pi / angles
                frequency = 0.75 * sqrt(r_squared)
                return np.array([
                    np.mean([soft_characteristic(soft_mass, frequency, u, cell_order).real
                             for u in theta]),
                    np.mean([sine_cf(16, 0.8, sine_order, frequency, u).real
                             for u in theta]),
                ])
            q = radial_bits(16, 0.8, angles, cell_order, sine_order,
                            0.75 * sqrt(r_squared))
            return 2 * q - 1

        for trials in ((10,) if soft else (2, 10)):
            frequencies = range(-trials, trials + 1)
            transform = np.array([
                [radial(i*i + j*j) for j in frequencies] for i in frequencies
            ])
            coeff = np.array([
                coefficient_row(trials, k) for k in range(trials + 1)
            ])
            joint = np.einsum("ai,bj,ijp->pab", coeff, coeff, transform)
            sum_index = np.add.outer(np.arange(trials + 1), np.arange(trials + 1))
            masses = [np.bincount(sum_index.ravel(), weights=law.ravel())
                      for law in joint]
            assert all(np.min(mass) >= 0 and abs(sum(mass) - 1) < 1e-12
                       for mass in masses)
            null, alt = map(repeated_convolution, masses)
            cutoff, tie, power = lower_tail(null, alt)
            print(f"soft={soft} angles={angles} K={trials} total D: reject below {cutoff}, "
                  f"tie={tie:.10f}, power={power:.10f}")
            if not soft:
                assert abs(power - {2: 0.39304521515, 10: 0.56120207154}[trials]) < 1e-8
            if trials == 10:
                bit_p, bit_q = [sum(law[:15]) for law in masses]
                null = repeated_convolution([1 - bit_p, bit_p])
                alt = repeated_convolution([1 - bit_q, bit_q])
                reverse_cut, tie, power = lower_tail(null[::-1], alt[::-1])
                print(f"binary D<=14: p={bit_p:.12f} q={bit_q:.12f} "
                      f"reject above {128-reverse_cut}, tie={tie:.10f}, "
                      f"power={power:.10f}")
                assert abs(power - (0.34048515 if soft else 0.43744932444)) < 1e-7


if __name__ == "__main__":
    main()
