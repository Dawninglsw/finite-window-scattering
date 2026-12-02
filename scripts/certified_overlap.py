"""Strict power bound for independent whole-window counts."""
from fractions import Fraction as F

from certified_counts import bernoulli_sum, check_pi, lattice_count, spectral_lower


FRAMES = 128
SIZE = F(1, 20)
KEEP = F(4, 5)
MULTIPLIER = F(23, 10)
R_NUM, R_DEN = 1001, 1000
LIMIT = 10_000
FRAME_UNIT = 1 << 20
STATE_UNIT = 1 << 32
PAYOFF_UNIT = 1 << 31


def ceil_log_ratio(ratio):
    """Smallest j with (R_NUM/R_DEN)**j >= ratio."""
    n, d = ratio.numerator, ratio.denominator
    assert n > 0 and d > 0
    j = 0
    while n > d:
        n *= R_DEN
        d *= R_NUM
        j += 1
    while n * R_NUM <= d * R_DEN:
        n *= R_NUM
        d *= R_DEN
        j -= 1
    return j


def overlap_lower(null, alternative):
    # Either one-sided support has zero overlap.
    steps = {}
    for p, q in zip(null, alternative):
        mass = q.numerator * FRAME_UNIT // q.denominator
        if p and mass:
            jump = ceil_log_ratio(q / p)
            steps[jump] = steps.get(jump, 0) + mass

    width = 2 * LIMIT + 1
    state = [0] * width
    state[LIMIT] = STATE_UNIT
    for _ in range(FRAMES):
        weighted = [0] * width
        for jump, mass in steps.items():
            for i in range(max(0, -jump), min(width, width - jump)):
                weighted[i + jump] += mass * state[i]
        state = [value // FRAME_UNIT for value in weighted]

    # At positive j round lambda*(R_DEN/R_NUM)**j down at each step.
    assert MULTIPLIER >= 1
    payoff = MULTIPLIER.numerator * PAYOFF_UNIT // MULTIPLIER.denominator
    total = 0
    for j in range(-LIMIT, LIMIT + 1):
        if j > 0:
            payoff = payoff * R_DEN // R_NUM
        total += state[LIMIT + j] * min(PAYOFF_UNIT, payoff)
    return F(total, STATE_UNIT * PAYOFF_UNIT)


def main():
    check_pi()
    lower = spectral_lower(16)
    assert len(lower) == 23 and all(0 <= x <= 1 for x in lower)
    null = lattice_count(16, KEEP)
    alternative = bernoulli_sum([KEEP * x for x in lower])
    assert all(x >= 0 for x in null + alternative)
    assert sum(null) == sum(alternative) == 1
    tv = FRAMES * KEEP * (16 - sum(lower))
    assert tv == F(413696, 10**9)
    overlap = overlap_lower(null, alternative)
    assert overlap == F(8156002220200864976, 1 << 63)
    upper = 1 + MULTIPLIER * SIZE - overlap + tv
    assert upper < F(231138164, 10**9) < F(1, 4)
    print("128-frame overlap lower bound:", overlap)
    print("128-frame TV allowance:", tv)
    print("Size-5% count-only power upper bound:", upper, "< 0.231138164")


if __name__ == "__main__":
    main()
