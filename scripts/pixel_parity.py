"""Expected losses from thinning followed by parity imaging of one unit-density gas."""
import math
import numpy as np
from numpy.polynomial.legendre import leggauss
from count_control import sine_counts


def sine_loss(width, p, order):
    nodes, weights = leggauss(order)
    x = width * (nodes + 1) / 2
    w = width * weights / 2
    root = np.sqrt(w)
    kernel = np.sinc(x[:, None] - x) * root[:, None] * root
    odd = (1 - np.linalg.det(np.eye(order) - 2*p*kernel)) / 2
    eigenvalues = np.linalg.eigvalsh(kernel)
    assert -1e-13 < eigenvalues[0] and eigenvalues[-1] < 1+1e-13
    pmf = sine_counts(np.clip(eigenvalues, 0, 1), p)
    n = np.arange(pmf.size)
    retained = p * width
    loss = retained - odd
    direct_loss = pmf @ (n - n % 2)
    assert abs(direct_loss-loss) < 2e-14

    # Compare pair and triple factorial moments with the actual lost count.
    pairs = 2 * p**2 * (w @ ((width-x) * (1-np.sinc(x)**2)))
    triples = pmf @ (n*(n-1)*(n-2))
    assert abs(pairs - pmf @ (n*(n-1))) < 2e-14
    assert -2e-14 < pairs-loss < triples+2e-14
    return direct_loss / retained


def jitter_loss(width, p):
    # The random phase yields a double occupancy with probability
    # integral_0^width v(width-v) dv before thinning.
    assert 0 < width <= 1
    exact = p * width**2 / 3
    nodes, weights = leggauss(8)
    v = width * (nodes+1) / 2
    single = (1-width) * p*width
    split = width/2 * (weights @ (p*width - 2*p**2*v*(width-v)))
    assert abs((1 - (single+split)/(p*width)) - exact) < 2e-14
    return exact


def main():
    print('a p model loss_relative_to_retained loss_relative_to_incident')
    for width in (.05, .1, .2, .5, 1.):
        for p in (.8, 1.):
            fine = sine_loss(width, p, 32)
            assert abs(fine-sine_loss(width, p, 16)) < 2e-14
            for model, fraction in [('sine',fine),('jitter',jitter_loss(width,p))]:
                print(f'{width:4.2f} {p:.1f} {model:6} {fraction:.10f} {1-p+p*fraction:.10f}')
    for p in (.8, 1.):
        width = .01
        leading = p * math.pi**2 * width**3 / 18
        assert abs(sine_loss(width, p, 24) / leading - 1) < 7e-5


if __name__ == '__main__':
    main()
