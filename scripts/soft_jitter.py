"""Two half-window counts versus one Fourier power for an unbounded displacement law.

Run alongside split_counts.py and first_mode_binary.py. All snapshots are independent.
"""
import math

import numpy as np

from first_mode_binary import bit_probability, lower_tail, response, sine_cf, two_coin_total, unit_rule
from split_counts import capped_score_test, jitter_joint, mass_of_total_score, sine_joint
from count_control import upper_tail_rule


LENGTH, KEEP, IMAGES = 16, .8, 128
SCORE_STEP, COUNT_CAP = .05, 13


def jumps(radius, epsilon):
    """Drop the very rare |J|>radius marks; omission probability epsilon * 2**-radius."""
    index = np.arange(-radius, radius+1)
    mass = epsilon * 2.**(-abs(index)-1)
    mass[radius] = 1-epsilon
    return mass


def intersections(shift, low, high):
    left = np.arange(-1, LENGTH) + shift
    return np.maximum(0., np.minimum(left+1, high)-np.maximum(left, low))


def shift_up(table, axis):
    out = np.roll(table, 1, axis=axis)
    near = [slice(None)]*2
    near[axis] = 0
    out[tuple(near)] = 0
    near[axis] = -1
    out[tuple(near)] += table[tuple(near)]
    return out


def pooled(table):
    a,b = np.indices(table.shape)
    ia,ib = np.minimum(a,COUNT_CAP), np.minimum(b,COUNT_CAP)
    return np.bincount((ia*(COUNT_CAP+1)+ib).ravel(), weights=table.ravel(),
                       minlength=(COUNT_CAP+1)**2).reshape(COUNT_CAP+1,COUNT_CAP+1)


def soft_counts(mass, order):
    shifts, weights = unit_rule(order)
    law = np.zeros((COUNT_CAP+1, COUNT_CAP+1))
    for s,w in zip(shifts,weights):
        left = KEEP*np.convolve(intersections(s,0,LENGTH//2),mass)
        right = KEEP*np.convolve(intersections(s,LENGTH//2,LENGTH),mass)
        table = np.zeros_like(law)
        table[0,0] = 1
        for a,b in zip(left,right):
            table = (1-a-b)*table + a*shift_up(table,0) + b*shift_up(table,1)
        law += w*table
    assert np.isclose(law.sum(),1,atol=1e-12,rtol=0)
    assert np.max(abs(law-law.T)) < 1e-13
    return law


def soft_characteristic(mass,t,angle,order):
    u,w = unit_rule(order)
    starts = np.arange(-1,LENGTH)
    total = 0j
    for shift,weight in zip(u,w):
        left = np.maximum(starts+shift,0)
        width = intersections(shift,0,LENGTH)
        x = left[:,None]+width[:,None]*u
        integrals = width*(np.expm1(1j*t*response(x/LENGTH,angle)) @ w)
        total += weight*np.prod(1+KEEP*np.convolve(integrals,mass))
    return total


def radial_pair(mass, angles, order):
    results = np.zeros(2)
    for angle in np.arange(angles)*np.pi/angles:
        results += [bit_probability(soft_characteristic(mass,t,angle,order))
                    for t in (.75,1.5)]
    return results / angles


def sine_radial(angles,order):
    return [sum(bit_probability(sine_cf(LENGTH,KEEP,order,t,phi))
                for phi in np.arange(angles)*np.pi/angles)/angles
            for t in (.75,1.5)]


def optimal_ternary_test(null,alt):
    """Neyman--Pearson power over every test of the stored trits, including ordering."""
    null_probs, alt_probs, scores = [], [], []
    for n0 in range(IMAGES+1):
        for n1 in range(IMAGES-n0+1):
            n2 = IMAGES-n0-n1
            mult = math.comb(IMAGES,n0)*math.comb(IMAGES-n0,n1)
            null_probs.append(mult*null[0]**n0*null[1]**n1*null[2]**n2)
            alt_probs.append(mult*alt[0]**n0*alt[1]**n1*alt[2]**n2)
            scores.append(np.dot([n0,n1,n2],np.log(alt/null)))
    # lower_tail expects highest-evidence tuples first.
    perm = np.argsort(scores)[::-1]
    return lower_tail(np.asarray(null_probs)[perm],np.asarray(alt_probs)[perm])[2]


def fixed_split_score(null,alt,reference):
    """Freeze the score from the bounded-displacement model; only recalibrate size."""
    score = np.full(alt.shape,round(2/SCORE_STEP),dtype=int)
    mask = reference>0
    score[mask] = np.rint(np.clip(np.log(np.maximum(alt[mask],1e-300))
                                 - np.log(reference[mask]), -2,2)/SCORE_STEP).astype(int)
    masses = [mass_of_total_score(x,score,IMAGES)[::-1] for x in (null,alt)]
    return lower_tail(*masses)[2]


def main():
    alt = pooled(sine_joint(8, KEEP, 10, 48))
    alt_q = sine_radial(32,3*LENGTH+24)
    alt_single = two_coin_total(*alt_q,1)
    alt_total = two_coin_total(*alt_q,IMAGES)
    hard_null = pooled(jitter_joint(8,KEEP))
    large = np.maximum(*np.indices(alt.shape)) >= 10
    print('eps S-coeff q0_max>=10 event split-fit split-frozen first-sum first-trit-opt')
    for eps in (0.,.01,.025,.05,.10,.25):
        fine = jumps(48,eps)
        # Each per-source PGF coefficient is affine in shift. The full product has
        # degree <= #sources=2R+L+1, hence these count quadratures integrate it exactly.
        null = soft_counts(fine,64)
        check = soft_counts(jumps(40,eps),52)
        assert np.max(abs(null-check)) < 2e-11
        if eps == 0:
            assert np.max(abs(null-hard_null)) < 1e-13
        q0, q1 = null[large].sum(), alt[large].sum()
        if q0 < q1:
            ev_power = upper_tail_rule(IMAGES,q0,q1)[0]
        else:
            ev_power = lower_tail(binomial(IMAGES,q0),binomial(IMAGES,q1))[2]
        split = capped_score_test(null,alt,IMAGES,SCORE_STEP)[0]
        frozen = fixed_split_score(null,alt,hard_null)
        qbits = radial_pair(fine,32,24)
        assert np.max(abs(qbits-radial_pair(jumps(40,eps),16,16))) < 1e-9
        first = lower_tail(two_coin_total(*qbits,IMAGES),alt_total)[2]
        optimal = optimal_ternary_test(two_coin_total(*qbits,1),alt_single)
        assert first <= optimal+1e-10
        print(f'{eps:.3f} {1/12+6*eps:.8f} {q0:.10f} {ev_power:.8f} '
              f'{split:.8f} {frozen:.8f} {first:.8f} {optimal:.8f}')
    print('Max coupled batch tail error', KEEP*LENGTH*IMAGES*.25*2.**-48)


def binomial(n,p):
    return np.array([math.comb(n,k)*p**k*(1-p)**(n-k) for k in range(n+1)])


if __name__=='__main__':
    main()

