"""Finite-frame powers for full-support tests, paired/independent controls, soft totals."""
from math import fsum
import numpy as np
from count_control import jitter_counts, sine_counts, sine_eigenvalues
from count_dual import dual_upper
from first_mode_binary import unit_rule
from split_counts import jitter_joint, sine_joint
from soft_jitter import intersections, jumps


def test_singular_score(null, alternative, scores, images, alpha=.05):
    """Always reject outside null support; calibrate score on its complement."""
    mask = null > 0
    lo = scores[mask].min()
    h0 = np.bincount(scores[mask]-lo, weights=null[mask])
    h1 = np.bincount(scores[mask]-lo, weights=alternative[mask], minlength=len(h0))
    def total(law):
        out = np.array([1.])
        for _ in range(images):
            out = np.convolve(out, law)
        return out
    n, q = total(h0), total(h1)
    k = len(n)-1-np.searchsorted(np.cumsum(n[::-1]), alpha)
    tie = (alpha-fsum(n[k+1:]))/n[k]
    assert 0 <= tie <= 1 and abs(fsum(n[k+1:]) + tie*n[k] - alpha) < 2e-12
    singular = -np.expm1(images*np.log1p(-fsum(alternative[~mask])))
    return singular+fsum(q[k+1:])+tie*q[k], k+images*lo, tie, singular+alpha*(1-singular)


def soft_whole_law(eps, radius, order):
    """Unpooled whole-image count law conditional on a common lattice offset."""
    mass = jumps(radius, eps)
    nodes, weights = unit_rule(order)
    result = np.zeros(len(mass)+17)
    for s, w in zip(nodes, weights):
        probs = .8*np.convolve(intersections(s,0,16),mass)
        row = np.array([1.])
        for p in probs:
            row = np.convolve(row,[1-p,p])
        result += w*row
    assert abs(result.sum()-1)<2e-12
    return result


def main():
    null, alt = jitter_joint(8,.8), sine_joint(8,.8,10,48)
    padded = np.zeros_like(alt)
    padded[:len(null),:len(null)] = null
    a, b = np.indices(alt.shape)
    assert np.array_equal(padded>0,(a<=9)&(b<=9)&(a+b<=17))
    score = np.zeros_like(alt, dtype=int)
    pos = padded>0
    score[pos] = np.rint(np.clip((np.log(np.maximum(alt[pos],1e-300))-np.log(padded[pos])),-2,2)/.05).astype(int)
    paired = test_singular_score(padded, alt, score, 128)
    print('paired score power, cutoff, tie, full support bit power:', *paired)
    assert abs(paired[0]-.5860512)<2e-7
    assert abs(paired[-1]-.385474)<2e-6

    h0 = jitter_counts(8,.8)
    h1 = sine_counts(sine_eigenvalues(8,10),.8)
    short_null = np.zeros_like(h1)
    short_null[:len(h0)] = h0
    weights = np.zeros_like(h1,dtype=int)
    weights[:10] = [6,5,4,3,2,1,0,-1,0,8]
    independent = test_singular_score(short_null,h1,weights,256)
    print('independent short score power, cutoff, tie, overflow bit power:', *independent)
    assert abs(independent[0]-.574660)<2e-6
    assert abs(independent[-1]-.365583)<2e-6

    at16 = sine_counts(sine_eigenvalues(16,10),.8)
    for eps, expected in ((.01,.189621),(.025,.146200),(.05,.095961)):
        null = soft_whole_law(eps,48,64)
        coarse = soft_whole_law(eps,40,52)
        assert np.max(abs(null[:len(coarse)]-coarse))<2e-9
        # Numerical direction applies to supplied single-window probabilities.
        upper, _ = dual_upper(null, at16, 128, .00025)
        assert abs(upper - expected) < 2e-6
        print('epsilon, refined single-total upper:', eps, upper)


if __name__ == '__main__':
    main()
