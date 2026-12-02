# Distinguishing a Fermi gas from a shuffled lattice with finite-image counts

The manuscript compares ways to store the same set of finite particle images, using specified unit-density point processes on the line. It distinguishes the information in a whole-frame count, several explicit encodings of the lowest tapered scattering intensity, and separate counts for the two halves of each frame. The sampling budget, image independence, and detector efficiency are explicit in each comparison.

[Letter (PDF)](paper/letter.pdf) · [Supplement (PDF)](paper/supplement.pdf) · [Letter source](paper/letter.tex) · [Supplement source](paper/supplement.tex)

## Reproduce the results

The two rational certificates use only the Python 3 standard library. The numerical programs additionally use NumPy. From the directory containing this README, install NumPy if needed with `python -m pip install numpy`. The scripts import neighboring modules, so keep the scripts directory together.

```sh
python scripts/certified_counts.py
python scripts/certified_overlap.py
python scripts/readout_controls.py
python scripts/intensity_projections.py --soft
python scripts/intensity_monotone.py
python scripts/count_dual.py
python scripts/first_mode_binary.py
python scripts/split_counts.py
python scripts/soft_jitter.py
```

| Program | Output |
|---|---|
| `certified_counts.py` | Exact finite-arithmetic comparison of a split-count test with all whole-frame count tests in the specified experiment. |
| `certified_overlap.py` | Exact one-sided integer overlap certificate giving an upper power bound of 0.231138164 for every test of the 128 total counts. |
| `readout_controls.py` | Support-sensitive two-count scores, independent shorter acquisitions and unpooled whole-window power bounds under displacement noise. |
| `intensity_projections.py` | Lower-tail tests of a two-projection score and upper-tail tests of its one-bit encoding, both computed from one scalar intensity. |
| `intensity_monotone.py` | Hankel–Laguerre integration for a monotone randomized bit computed from one intensity. |
| `count_dual.py` | Upper bounds for tests using one total count per frame, computed from the two count laws. |
| `first_mode_binary.py` | Powers of specified randomized tests of a Fourier projection or the first-mode intensity. |
| `split_counts.py` | The joint counts in the two adjacent halves of a single image, a rational lower bound for the support test, and powers of finite-score tests. |
| `soft_jitter.py` | Recalibration after independent unbounded displacements, including tests using both half counts and tests using the specified three-valued intensity readout. |
| `count_control.py` | Single-window count laws, checks of means and variances, and count-only controls. |
| `first_mode_power.py` | Window functions and earlier comparisons with Poisson images. |
| `power_moments.py` | Deterministic second- and fourth-moment calculations for the complex Fourier amplitude. Pass `--mc` to add an independent lattice simulation. |
| `pixel_parity.py` | Mean particle loss with parity detection inside a pixel, for the jittered lattice and the sine process. |

Each script prints its numerical results. The supplement identifies which bounds use exact arithmetic and which results use finite numerical quadrature.

## Build the documents

Both sources contain their references. With a TeX installation supporting the packages named in the preambles, compile each document in the paper directory, for example with `tectonic letter.tex` and `tectonic supplement.tex`.

The distributed PDFs are rendered from these TeX sources with KaTeX for mathematics and a browser for pagination. A conventional TeX build can give different line and page breaks.
