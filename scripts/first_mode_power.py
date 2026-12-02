"""Finite independent particle images. Run with Python 3 and NumPy."""
import numpy as np

TOTAL_LENGTH = 2048
NULL_VARIANCE = 59 / 245
T975 = {8: 2.364624, 32: 2.039513, 128: 1.978820}


def windows(u):
    phase = np.exp(-2j * np.pi * u)
    hann = np.sqrt(2 / 3) * (1 - phase.real)
    count = (hann * phase + np.sqrt(2 / 3) / 2) / np.sqrt(5 / 6)
    matched = hann * (phase + 0.5) / np.sqrt(7 / 12)
    return count, matched


def single_images(rng, length, efficiency, nimages, poisson):
    if poisson:
        counts = rng.poisson(efficiency * length, nimages)
        image_ids = np.repeat(np.arange(nimages), counts)
        u = rng.random(len(image_ids))
    else:
        # One point in each independently jittered cell, plus a common shift per image.
        x = np.arange(-1, length) + rng.random((nimages, 1)) + rng.random((nimages, length + 1))
        seen = (x >= 0) & (x < length) & (rng.random(x.shape) < efficiency)
        image_ids, cols = np.where(seen)
        u = x[image_ids, cols] / length

    def total(values):
        return np.bincount(image_ids, values, minlength=nimages)

    def power(values):
        return (total(values.real)**2 + total(values.imag)**2) / length

    count, matched = windows(u)
    matched_power = power(matched)
    raw = power(count) - matched_power
    off = raw - total(abs(count)**2 - abs(matched)**2) / length
    return np.column_stack((off, matched_power, raw))


def experiments(rng, length, efficiency, repetitions, poisson):
    images = TOTAL_LENGTH // length
    blocks = []
    for start in range(0, repetitions, 8):
        size = min(8, repetitions - start)
        values = single_images(rng, length, efficiency, size * images, poisson)
        blocks.append(values.reshape(size, images, 3))
    return np.concatenate(blocks)


def jitter_mean(length, efficiency):
    # C(r)=delta(r)-(1-|r|)_+ and finite Fourier coefficients of both windows.
    nodes, weights = np.polynomial.legendre.leggauss(48)
    r = (1 + nodes) / 2
    t = r / length

    def autocorrelation(modes, coeffs):
        out = np.zeros_like(t)
        for m, a in zip(modes, coeffs):
            for n, b in zip(modes, coeffs):
                d = (m - n) * (1 - t)
                out += a * b * (1 - t) * np.sinc(d) * np.cos(np.pi * (2*m*t + d))
        return out

    ca = autocorrelation([1, 2], np.array([2, -1]) / np.sqrt(5))
    cb = autocorrelation([1, 2, -1], np.array([3, -2, -1]) / np.sqrt(14))
    return efficiency**2 * np.dot(weights, (1 - r) * (cb - ca))


def analyze():
    rng = np.random.default_rng(202612021731)
    print("p L M  null hits(off,matched,raw)  alternative hits  coverage(off,raw)/1000  exact mean")
    for p in [0.8, 1.0]:
        for length in [16, 64, 256]:
            images = TOTAL_LENGTH // length
            train = experiments(rng, length, p, 999, True).mean(axis=1)
            null = experiments(rng, length, p, 1000, True).mean(axis=1)
            alternative = experiments(rng, length, p, 1000, False)
            means = alternative.mean(axis=1)
            ordered = np.sort(train, axis=0)
            cutoffs = ordered[[949, 49, 949], [0, 1, 2]]
            directions = np.array([1, -1, 1])

            def hits(result):
                return ((result - cutoffs) * directions > 0).sum(axis=0).tolist()

            truth = jitter_mean(length, p)
            cols = [0, 2]
            half = T975[images] * alternative[:, :, cols].std(axis=1, ddof=1) / np.sqrt(images)
            covered = (abs(means[:, cols] - truth) <= half).sum(axis=0)
            print(p, length, images, hits(null), hits(means), covered.tolist(), round(truth, 10))
            print("  off variance (Poisson simulation, exact):", null[:, 0].var(ddof=1),
                  NULL_VARIANCE * p**2 / images)


if __name__ == "__main__":
    analyze()
