"""Upper bound on power of all count-only tests for the two specified models."""
import math
import numpy as np

from count_control import jitter_counts, sine_counts, sine_eigenvalues


def dual_upper(null, alt, m, step, cap=10., alpha=.05):
    # Round each finite log likelihood ratio upwards. Keep only paths whose
    # intermediate rounded score is inside [-cap,cap]. The discarded paths
    # contribute a nonnegative term to the exact dual overlap integral.
    bins = math.ceil(cap / step)
    score = np.arange(-bins, bins+1) * step
    distribution = np.zeros_like(score)
    distribution[bins] = 1
    increments = {}
    for a, b in zip(null, alt):
        if a > 0 and b > 0:
            jump = math.ceil((math.log(b) - math.log(a)) / step)
            if abs(jump) < len(score):
                increments[jump] = increments.get(jump, 0.) + b
    for _ in range(m):
        updated = np.zeros_like(distribution)
        for jump, probability in increments.items():
            if jump > 0:
                updated[jump:] += probability * distribution[:-jump]
            elif jump < 0:
                updated[:jump] += probability * distribution[-jump:]
            else:
                updated += probability * distribution
        distribution = updated

    # On a retained path, dP/dQ >= exp(-rounded_score). Minimize the
    # piecewise linear bound over lambda >= 0 at its slope change.
    reciprocal = np.exp(-score)
    tail = np.cumsum((distribution * reciprocal)[::-1])
    index = len(score) - 1 - min(np.searchsorted(tail, alpha), len(score)-1)
    lam = np.exp(score[index])
    overlap = np.dot(distribution, np.minimum(1., lam * reciprocal))
    return min(1., alpha * lam + 1 - overlap), lam


def check_one_window():
    # Includes a count outside the null support. The exact NP test rejects
    # there and then randomizes on the highest finite likelihood ratio.
    null, alt = np.array([.5,.4,.1]), np.array([.1,.4,.3,.2])
    exact = .2 + .05 * .3/.1
    upper, _ = dual_upper(null, alt, 1, .001)
    assert exact-1e-13 <= upper < exact+.001


def main():
    check_one_window()
    print('L p upper_coarse upper_fine dual_lambda')
    for length in (8,16,32,64):
        coarse, fine = (sine_eigenvalues(length, order) for order in (8,10))
        for p in (.8,.95):
            null = jitter_counts(length,p)
            a, _ = dual_upper(null, sine_counts(coarse,p), 2048//length, .001)
            b, lam = dual_upper(null, sine_counts(fine,p), 2048//length, .00025)
            assert b <= a + 1e-9
            if length == 16 and p == .8:
                mixed_fine_grid, _ = dual_upper(null, sine_counts(coarse,p), 128, .00025)
                mixed_coarse_grid, _ = dual_upper(null, sine_counts(fine,p), 128, .001)
                print('Mixed quadrature/grid (8,.00025) and (10,.001):',
                      mixed_fine_grid, mixed_coarse_grid)
                assert abs(mixed_fine_grid-b) < 1e-7 and abs(mixed_coarse_grid-a) < 1e-7
            print(f'{length:2} {p:.2f} {a:.8f} {b:.8f} {lam:.7f}')


if __name__ == '__main__':
    main()
