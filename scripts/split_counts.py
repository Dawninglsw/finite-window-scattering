"""Two adjacent half-windows in each stationary image. Run with Python and NumPy."""
from itertools import product
from math import factorial

import numpy as np
from numpy.polynomial.legendre import leggauss

from count_control import binomial, jitter_counts, sine_counts, sine_eigenvalues, upper_tail_rule


def jitter_joint(half, keep):
    """Average three boundary cell assignments exactly over the lattice phase."""
    joint = np.zeros((half+2, half+2))
    for left, middle, right in product(range(2), repeat=3):
        count = left + middle + right
        weight = factorial(count) * factorial(3-count) / factorial(4)
        a = half + left - middle
        b = half + middle - right
        joint[:a+1, :b+1] += weight * np.outer(binomial(a,keep), binomial(b,keep))
    return joint


def sine_joint(half, keep, order, nfft):
    nodes, weights = leggauss(order)
    x = (np.arange(2*half)[:, None] + (nodes+1)/2).ravel()
    w = np.tile(np.sqrt(weights/2), 2*half)
    kernel = keep * np.sinc(x[:,None]-x) * w[:,None] * w
    values, vectors = np.linalg.eigh(kernel)
    assert values.min() > -1e-12 and values.max() <= 1+1e-12
    mask = values > 1e-13
    assert np.maximum(values[~mask], 0).sum() < 1e-12
    factors = vectors[:,mask]*np.sqrt(values[mask])
    rank = factors.shape[1]
    assert nfft > rank  # No aliasing in either variable of this rank-limited PGF.
    cut = half*order
    a = factors[:cut].T @ factors[:cut]
    b = factors[cut:].T @ factors[cut:]
    eye = np.eye(rank)
    roots = np.exp(-2j*np.pi*np.arange(nfft)/nfft)-1
    pgf = np.array([np.linalg.det(eye+ui*a+roots[:,None,None]*b) for ui in roots])
    coeffs = np.fft.ifft2(pgf)
    assert np.max(abs(coeffs.imag)) < 1e-12 and coeffs.real.min() > -1e-12
    joint = np.maximum(coeffs.real, 0)
    return joint/joint.sum()


def collapse(joint):
    a,b = np.indices(joint.shape)
    return np.bincount((a+b).ravel(), weights=joint.ravel())


def covariance(joint):
    a,b = np.indices(joint.shape)
    return (a*b*joint).sum() - (a*joint).sum()*(b*joint).sum()


def check_counts(half, p, null, alt):
    assert np.allclose(null.sum(0), jitter_counts(half,p), atol=1e-13, rtol=0)
    total = collapse(null)
    expected = jitter_counts(2*half,p)
    assert max(abs(total[:len(expected)]-expected)) < 1e-13
    assert max(abs(total[len(expected):]), default=0.) < 1e-13
    assert abs(covariance(null)+p*p/6)<1e-12
    for n, law in ((half,alt.sum(0)), (2*half,collapse(alt))):
        ref = sine_counts(sine_eigenvalues(n,10),p)
        common = min(len(ref),len(law))
        assert sum(abs(ref[:common]-law[:common])) + sum(ref[common:]) + sum(law[common:]) < 1e-11
    assert np.max(abs(alt-alt.T)) < 1e-12


def event_probabilities(law):
    a,b = np.indices(law.shape)
    return {
        'max >= 9': law[np.maximum(a,b)>=9].sum(),
        'max >= 10': law[np.maximum(a,b)>=10].sum(),
        'abs(A-B) >= 4': law[abs(a-b)>=4].sum(),
        'abs(A-B) >= 5': law[abs(a-b)>=5].sum()
    }


def mass_of_total_score(law, score, m):
    """Polynomial power for a bounded, integer score, including zero-mass bins."""
    offset = int(score.min())
    pmf = np.bincount((score-offset).ravel(),weights=law.ravel())
    result = np.ones(1)
    for _ in range(m):
        result = np.convolve(result,pmf)
    return result


def capped_score_test(null, alt, m, step=.10):
    """An attainable bounded log-LR score; randomize at its calibrated cutoff."""
    padded = np.zeros_like(alt)
    padded[:len(null),:len(null)] = null
    # A singular count gets the largest finite score. The null never assigns it mass.
    max_score = round(2/step)
    score = np.full(alt.shape,max_score,dtype=int)
    common = padded>0
    score[common] = np.rint(np.clip(np.log(np.maximum(alt[common],1e-300))
                                          -np.log(padded[common]),-2,2)/step).astype(int)
    p0,p1 = (mass_of_total_score(law,score,m) for law in (padded,alt))
    assert abs(p0.sum()-1)<1e-11 and abs(p1.sum()-1)<1e-11
    tail0 = np.cumsum(p0[::-1])
    cut = len(p0)-1-np.searchsorted(tail0,.05)
    tie = (.05-p0[cut+1:].sum())/p0[cut]
    assert 0<=tie<=1
    return p1[cut+1:].sum()+tie*p1[cut], cut+m*score.min(), tie


def certified_half_tail():
    """Rational Galerkin certificate for P(N_[0,8] >= 10), needing no quadrature."""
    from fractions import Fraction as F
    from math import prod

    degree, terms = 17, 90
    # Orthogonal Legendre polynomials in L^2([-1,1], dx/2). Integrating
    # x^k against P_n gives k! / [(k-n)!! (k+n+1)!!] for matching parity.
    def dfact(n):
        return prod(range(n,0,-2))
    moments = [[F(factorial(k),dfact(k-n)*dfact(k+n+1))
                if k>=n and (k-n)%2==0 else F(0)
                for k in range(terms+1)] for n in range(degree+1)]
    c = F(4*355,113)
    assert 13**(terms+1)*10**25 < factorial(terms+1)
    coeff = [(-1)**(k//2) * c**k / factorial(k) for k in range(terms+1)]
    # The odd-odd block carries a global i, irrelevant for singular values.
    blocks = []
    for parity in (0,1):
        indices = list(range(parity,degree+1,2))
        r = [[F(round(10**12 * sum(coeff[k]*moments[i][k]*moments[j][k]
                   for k in range(max(i,j),terms+1,2))),10**12)
              for j in indices] for i in indices]
        h = [[8*sum(r[i][k]*(2*n+1)*r[j][k] for k,n in enumerate(indices))
              for j in range(len(indices))] for i in range(len(indices))]
        blocks.append((indices,h))

    def inertia_above(threshold):
        count = 0
        for indices,h in blocks:
            a = [row[:] for row in h]
            for i,n in enumerate(indices):
                a[i][i] -= threshold/(2*n+1)
            for i in range(len(a)):
                pivot = a[i][i]
                assert pivot
                count += int(pivot>0)
                for j in range(i+1,len(a)):
                    for k in range(i+1,len(a)):
                        a[j][k] -= a[j][i]*a[i][k]/pivot
        return count

    levels = [999,999,999,999,998,992,936,698,298,64]
    for j,level in enumerate(levels,1):
        assert inertia_above(F(level,1000)) >= j
    # ||delta Fourier operator|| < 4e-6: pi approximation, Taylor remainder,
    # and rounding unnormalized Galerkin elements (< 1e-9 after normalization).
    # Thus the squared singular values lose at most 2*4e-6 here.
    marginal = F(4,5)**10 * prod(F(i,1000)-F(1,100000) for i in levels)
    lower = 1 - (1-marginal)**256
    assert lower > F(28,100)
    return float(marginal),float(lower)



def main():
    print('Rational lower bounds: one half-window, entire zero-size test',*certified_half_tail())
    half,p,m=8,.8,128
    null = jitter_joint(half,p)
    coarse = sine_joint(half,p,8,40)
    fine = sine_joint(half,p,10,48)
    assert np.abs(coarse-fine[:len(coarse),:len(coarse)]).sum()<1e-9
    check_counts(half,p,null,fine)
    print('Covariance jitter, sine',covariance(null),covariance(fine))
    print('event, P0, P1, power, cutoff, tie')
    for key,q0 in event_probabilities(null).items():
        q1=event_probabilities(fine)[key]
        print(key,q0,q1,*upper_tail_rule(m,q0,q1))
    for step in (.2,.1,.05):
        c = capped_score_test(null,coarse,m,step)
        f = capped_score_test(null,fine,m,step)
        assert np.allclose(c,f,atol=3e-8,rtol=0)
        print('score step, power, actual integer cutoff, tie',step,*f)


if __name__=='__main__':
    main()

