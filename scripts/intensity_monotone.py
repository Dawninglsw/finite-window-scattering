"""One-bit intensity test of the two specified point processes."""
import argparse
import sys
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scripts", nargs="?", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    sys.path.insert(0, str(args.scripts.resolve()))
    from first_mode_binary import jitter_cf, sine_cf
    from soft_jitter import jumps, soft_characteristic
    from count_control import upper_tail_rule

    mass = jumps(48, .01)
    for radial, angular, cell, sine in (
        (24, 16, 16, 56), (32, 24, 22, 80),
        (48, 32, 24, 96), (64, 48, 30, 112),
    ):
        nodes, weights = np.polynomial.laguerre.laggauss(radial)
        angles = np.arange(angular) * np.pi / angular
        transforms = []
        for u in nodes:
            t = 2 * np.sqrt(u)
            transforms.append([
                np.mean([jitter_cf(16, .8, cell, t, a).real for a in angles]),
                np.mean([soft_characteristic(mass, t, a, cell).real for a in angles]),
                np.mean([sine_cf(16, .8, sine, t, a).real for a in angles]),
            ])
        # L_0 + L_1 + L_2. For x=16I, the integral gives exp(-x)(1+x+x^2/2).
        q = 1 - (weights * (3-3*nodes+nodes**2/2)) @ np.asarray(transforms)
        print("orders(radial, angular, cell, sine)", radial, angular, cell, sine)
        print("bit frequencies (P, P_eps=.01, Q)", *q)
        powers = []
        for q0 in q[:2]:
            power, k, gamma = upper_tail_rule(128, q0, q[2], alpha=.05)
            print("reject above, coin at equality, power", k, gamma, power)
            powers.append(power)
        if radial >= 48:
            assert abs(q[2] - .44623767854) < 1e-8
            assert powers[0] > .3961 and powers[1] > .3117


if __name__ == "__main__":
    main()
