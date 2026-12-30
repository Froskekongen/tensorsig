# How much of the FordA gap comes from temporal reach?

The [follow-up study](../../rich_representations/README.md) tests label
budgets, unequal spacings, code restrictions, basis changes and recurrent
controls. Its [rank check](../../rich_representations/check_rank.py)
also verifies the original 420 and 372 dimensions with integer arithmetic.

[Experiment](compare_rocket.py) · [Default widths](rocket.json) · [Matched widths and restrictions](rocket_matched.json) · [Previous pilot](README.md)

The original bank can express every pooled polynomial through degree four on
adjacent triples of first differences. It misses even a quadratic interaction
at lag three. Expanding temporal reach gave the largest gain in this
exploratory comparison.

| Features | Width | FordA test accuracy (%) |
|---|---:|---:|
| Adjacent triples through degree 4 | 20 | 80.00 |
| Raw sample lag products, lags 0–19 | 20 | 90.91 |
| Spaced triples through degree 2 | 50 | 90.38 |
| Spaced triples through degree 4 | 420 | 92.95 |
| Same, restricted to Pascal at all spacings | 372 | 93.03 |
| Same, two temporal codes at all spacings | 420 | 92.95 |
| ROCKET, 210 kernels | 420 | 93.24 (93.03–93.48) |
| MiniRocket, 420 outputs | 420 | 93.50 (93.03–94.02) |
| ROCKET, default | 20,000 | 93.56 |
| MiniRocket, default | 9,996 | 94.77 |

The two 420-output convolutional baselines report the mean and range over
seeds 4319–4323. The default runs each use seed 4319. Seed variation on one
test split cannot estimate transfer to other data. MiniRocket at default
width gets 48 traces right that the full spaced bank misses, and the bank
gets 24 right that MiniRocket misses. Pascal scores one more correct overall
than the full bank. This offers little evidence for choosing between them.

## What a linear model can express

Let $u$ be the 499 first differences, zero outside their domain. For each
$d=1,\ldots,32$ take triples $(u_i,u_{i+d},u_{i+2d})$. Sum over all integer
$i$ and divide by 501, matching the original denominator at $d=1$. We
omit the constant and use a free intercept. For each spacing a linear
readout can thus pool **any** polynomial of degree at most four with zero
constant term. Different spacings may use different polynomials.
Only within-triple interactions occur before summing. A product involving
three distinct sites with unequal gaps is absent.

Translation identifies repeated columns. The 420 coordinates are

- 4 single-site powers,
- 6 positive exponent pairs per lag for 48 distinct lags in the union of
  $d$ and $2d$,
- 4 positive exponent triples per spacing for 32 spacings.

These are independent as polynomials on free increments since the supports
and exponents of their constituent monomials are disjoint. This measures
linear expressivity, independent of empirical conditioning or task value.
Spacing one alone contributes the original 20. The program checks that
these values agree with the padded implementation for all recordings.

For example, two equal-length increment trains with unit pulses at sites
10 and 13 versus 10 and 14 give identical pooled adjacent triples at
**every** degree. Each pulse occurs in isolation. At spacing 3 the pooled
product of the first two slots is 1/501 versus zero. A nonlinear model
using only the original bank cannot recover this distinction.

For the restriction, stack the complete degree-wise code maps from
[study.py](study.py) across spacings in the shared 420 coordinates.
Account for the training standard deviations before taking an orthonormal
row basis, so the penalty agrees with the full standardized model on the
allowed subspace. The numerical ranks are 372 for midpoint and 420 for
midpoint plus $t=0.8$. In the two-code case all test decisions agree
with unrestricted ridge. The program fits the projected bank directly.
These widths count independent linear features, not the number of raw
signature words.

## Relation to convolutional features

For a triple $v$ the moments support the pooled response $(w^T v)^m$
for *any* three taps $w$ and $1\le m\le4$ by polynomial expansion.
Conversely the collection of these powers spans the homogeneous polynomials
by reading off coefficients in $w$. One can therefore use a spanning set
of filter powers as alternative coordinates. Ridge depends on the
coordinate metric even when the span agrees.

[MiniRocket](https://arxiv.org/pdf/2012.08791) measures fractions of
responses above thresholds across dilated length-nine filters.
[ROCKET](https://arxiv.org/abs/1910.13051) uses random filters and includes
maxima. The inputs, supports and pooling functions all differ here.
Four moments cannot generally recover a tail probability. For example,
16 responses consisting of one 0, ten 2s and five 4s have the same first
four power sums as five 1s, ten 3s and one 5. Their fractions above 4.5
are zero and 1/16. Placing responses as isolated increments more than 64
sites apart makes the whole spaced bank coincide for those two records.
This illustrates the kind of query lost, without claiming that a specific
fitted MiniRocket bank separates them.

## Protocol and replay

Use the existing [FordA](https://www.timeseriesclassification.com/description.php?Dataset=FordA)
loader with file hashes and the official 3,601/1,320 split. Fit aeon
transforms on training waveforms only using their default preprocessing.
Use float32 input for aeon and float64 for moment and lag computations.
For all models fit column standardization on training features and use
RidgeClassifierCV with its default leave-one-out criterion over ten log
spaced penalties from 0.001 to 1000. The full training transform stays
fixed during penalty selection. Several selected penalties hit grid
endpoints. The earlier 81.14% adjacent result used a different metric
and penalty selection. The matched check followed inspection of the
default runs. The test split has been used in earlier research. Equal
feature counts do not equalize compute or bytes. No timing or general
accuracy claim follows.

Run from the TensorSig root with the same FordA.zip as the pilot.
The comparison uses a separate CPU environment, with no project dependency
changes.

```sh
p=research/pooled_signatures/reclocking
for mode in default matched; do
    set --
    if [ "$mode" = matched ]; then set -- --matched; fi
    VECLIB_MAXIMUM_THREADS=4 OPENBLAS_NUM_THREADS=4 uv run --no-project --python 3.12 \
        --with aeon==1.7.0 --with numpy==2.5.5 --with scikit-learn==1.9.1 --with numba==0.68.1 \
        python -B "$p/compare_rocket.py" FordA.zip "$@" > "forda-$mode.json"
done
```
