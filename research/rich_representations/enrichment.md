# What each additional measurement buys

[Experiment index](README.md) · [Local function spaces](../../../local_offset_coded_signatures/markdown/rich_representations/function-spaces.md) · [Filters and scales](../../../local_offset_coded_signatures/markdown/rich_representations/filters-and-scale.md) · [Coverage and risk](../../../local_offset_coded_signatures/markdown/rich_representations/coverage.md) · [Scope](../../../local_offset_coded_signatures/markdown/audit/chronological-descent-algebras/enrichment.md)

These controlled probes ask which measurements a learner should be
allowed to request after pooling. They use constructed records and a
specified probability law. No UCR or UEA labels enter the calculations.
The family choices and examples are illustrative, with known targets.

## Four features, different coverage

Let $x$ be uniform on $[-1,1]$. Keep a free intercept and four scalar
measurements. For each target, measure the fraction of centered variance
explained by its best population linear score. The same fractions apply
to sums of the corresponding site functions on independent identically
distributed records of fixed length, using only these sums. Centered
covariances all acquire the same factor.

| Measurements | Amplitude $x$ | $\sin(2\pi x)$ | Tail event | Sign | $\sin(3\pi x)$ |
|---|---:|---:|---:|---:|---:|
| $x$ through $x^4$ | 100% | 28.83% | 78.79% | 85.94% | 17.64% |
| Sine and cosine at $\pi,2\pi$ | 75.99% | 100% | 83.66% | 81.06% | 0% |
| Five equal cells | 96% | 57.28% | 100% | 80% | 25.46% |

![Best linear projections with four measurements and an intercept. The harmonic basis captures two cycles exactly but misses three.](coverage.png)

The cell dictionary omits the middle indicator, which is redundant given
the intercept. Its cuts are $-0.6,-0.2,0.2,0.6$. The event is
$\lvert x\rvert>0.6$, so a sum of the two exterior indicators recovers
it almost surely. Endpoint conventions matter for an atom on a cut.
Sign is unresolved in the middle cell. Fourier orthogonality explains
both extremes in the harmonic row. These are **one-site spans** with
four columns. A dictionary also containing products of the harmonics
would have access to higher frequencies at a higher cost.

[check_coverage.py](check_coverage.py) forms a weighted QR decomposition
on each dictionary after centering. Gauss–Legendre quadrature uses 24
and 48 nodes on each smooth interval, with an additional cut at zero.
The scores agree within $10^{-12}$. Analytic controls for sign are
$55/64$, $8/\pi^2$ and $4/5$, respectively. The first follows from
projecting onto the odd Legendre polynomials of orders one and three.
The second uses the first sine coefficient. The third loses exactly
the probability of the central cell.

### Retain four powers and spend two more numbers

Give the five targets equal weight after rescaling to unit variance.
Keep every polynomial measurement exact and allow combinations of the
four harmonic and four cell measurements as extras. Residualize these
against the mandatory powers before comparing candidates.

| Stored directions | Mean fraction explained |
|---|---:|
| Four mandatory powers | 62.24% |
| Add the best pair of the eight original columns | 91.44% |
| Add the best two linear combinations | 92.84% |

Exhaustive search of the 28 pairs chooses both sines. The last row uses
the [leading eigenvectors of the projected residuals](../../../local_offset_coded_signatures/markdown/rich_representations/coverage.md#where-to-spend-a-small-budget).
Both quadratures agree within $10^{-11}$. These are population optima
given the target list. The two mixtures may require all eight functions
at collection. Storage width and evaluation cost are separate resources.
The two extra measurements preserve only their own span modulo the powers.

### When an extra frequency pays

Under the same uniform law, let $Y=\pm1$ with conditional mean
$g(x)=0.6x+0.2\sin(2\pi x)$. Start with a constant and four powers.
Let $e$ be the unit residual of $\sin(2\pi x)$ after projection on
these five functions. Its squared signal is

$$
a^2=\langle g,e\rangle^2
=0.2^2\cdot\tfrac12(1-0.2883193\ldots)
\simeq 0.014233613.
$$

With a known orthonormal basis and coefficients estimated by sample
means on $\ell$ independent labelled records, the extra direction reduces
[expected squared loss](../../../local_offset_coded_signatures/markdown/rich_representations/coverage.md#when-to-estimate-an-extra-direction)
by $a^2-(1-a^2)/\ell$. The reduction is negative at 69 and positive at
70. The script also integrates the two conditional label outcomes
directly to check the risks at 10, 69, 70 and 200. This crossover is
specific to the selected law, signal strength, estimator and loss.
The larger archive lets a reader choose either model.

## Exact checks of the archive

### How much detail after a crossing?

[check_crossing.py](check_crossing.py) tests the added width for
[energy after an upward threshold crossing](../../../local_offset_coded_signatures/markdown/rich_representations/filters-and-scale.md#vibration-following-a-threshold-crossing).
Use thresholds 1 and 3, four future samples and zero extension.
Choosing any four taps later costs 20 numbers. Restricting them to
zero sum costs 12. Allowing all mixtures of $(1,-1,0,0)$ and
$(1,1,-1,-1)$ costs 6, choosing either alone costs 4.

To obtain lower bounds, sweep the event sample through six equally
spaced values near a threshold and take a fifth finite difference.
This kills every raw polynomial through degree four, with all other
entries fixed. Subtract the same sweep with future inputs set to zero.
The future values are all below both thresholds, so every pure
threshold function cancels. The resulting rows of actual query
values have ranks 20, 12, 6 and 4. For upper bounds the code stores
the corresponding products of filter outputs at crossings, checking
later reconstruction on two records. These checks use exact arithmetic.
The general continuous argument uses jumps at the thresholds.

### Nonpolynomial observations

[check_functions.py](check_functions.py) uses zero extension, all integer
translates and equally spaced triples with spacings 1, 2 and 3.
The following are dimensions of pooled product dictionaries through
successive orders, excluding the intercept.

| Generators | 1 | 2 | 3 | 4 |
|---|---:|---:|---:|---:|
| Three disjoint indicators, reference cell at zero | 3 | 48 | 129 | 129 |
| Identity and two hinges at 5 and 10 | 3 | 51 | 225 | 606 |
| First sine and cosine minus one | 2 | 24 | 90 | 224 |

The script compares site product spans on the integers 0 through 15.
Rational parametrization $t=\tan(\theta/2)$ gives exact circle values.
For each family the proposed columns have full rank on explicit sparse
seven-entry records. On a separate nine-entry record the reader gets
only the stored numbers and metadata. For each of two response mixtures
the reader recovers 46 transformed moments and 90 ordered coordinates
at middle labels $d/5$ for spacing $d$, checked against direct evaluation.
That gives 540 ordered coordinates across the three families. The
[width argument](../../../local_offset_coded_signatures/markdown/rich_representations/function-spaces.md#count-the-new-directions-at-each-product-order)
states which freedoms would make this storage necessary. Two mixtures
alone impose a smaller promise.

### Which missing component blocks a linear score?

[check_gaps.py](check_gaps.py) tests all real targets on the 81 records
in $\{0,1,2\}^4$ by linear algebra. Retain the intercept, the sum,
the sum of squares and the sum of adjacent products. These have rank
four. The [anchored conditions](../../../local_offset_coded_signatures/markdown/rich_representations/coverage.md#an-exact-membership-test)
give the following independent linear constraints.

| Missing capability | Constraints | Target failing just that test |
|---|---:|---|
| Geometry | 60 | Sum of lag-two products |
| Position | 14 | First entry |
| Local response | 3 | Sum of $x_i^2x_{i+1}$ |

All 77 rows annihilate the four columns. Since the ranks add to 81
the test is complete in this example. A failure concerns linear
decoding. The following collisions also rule out nonlinear recovery.

### Filters and collisions

[check_filters.py](check_filters.py) uses 84 moments through degree four
on six consecutive sites, with zero extension and filter tails retained.
A later reader recovers 180 ordered coordinates from three consecutive
outputs of two Haar details and one blur at two temporal tables, and two
products involving different filters. Two length-96 records agree on
all 84 moments but have absolute sums 48 and 72 for the four-tap detail.

For tap ratios 1 through 10 the script evaluates the two-site queries
$\rho(tu)+\rho(u+t v)+\rho(v)$ on 69 records with integer $u$ between
$-11$ and $11$ and $v$ in $\{-1,0,1\}$. Positive powers $p=1,\ldots,8$
have rank $p$. Adding the identity gives rank $p+1$ for $p\ge2$.
Both absolute value and $z^2/(1+z^2)$ have rank ten. The [general
criterion](../../../local_offset_coded_signatures/markdown/rich_representations/filters-and-scale.md#which-responses-allow-infinitely-many-later-filters)
uses a difference argument on freely varying real inputs.

Under **cyclic** boundaries the program checks exact diffusion energy
ranks $\lfloor n/2\rfloor+1$ for every $3\le n\le32$. Two length-12
binary records agree on all autocorrelations. Their cubic sums at
offsets $(0,1,4)$ are 1 and 0 and their sums of absolute Haar responses
are 8 and 10. See [filters and scales](../../../local_offset_coded_signatures/markdown/rich_representations/filters-and-scale.md)
for the extension to every linear convolution energy, and the separate
construction for arbitrary fixed finite raw degree and reach.

## Replay

From the TensorSig root, keep Python assertions enabled. The first
four scripts use only the Python standard library. The last uses
NumPy. The results above were checked with Python 3.14.

~~~sh
p=research/rich_representations
.venv/bin/python -B "$p/check_functions.py"
.venv/bin/python -B "$p/check_gaps.py"
.venv/bin/python -B "$p/check_filters.py"
.venv/bin/python -B "$p/check_crossing.py"
.venv/bin/python -B "$p/check_coverage.py"
~~~

The [figure script](coverage_figure.py) uses Matplotlib in an isolated
environment and writes the PNG beside the script.

~~~sh
uv run --no-project --python 3.14 --with matplotlib==3.11.2 --with numpy==2.5.4 python -B research/rich_representations/coverage_figure.py
~~~
