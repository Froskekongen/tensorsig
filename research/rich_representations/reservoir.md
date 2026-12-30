# External benchmark on reservoir pooling

This historical comparison and its hybrids are outside the multiscale
archive design. They need access to the original stream. The original
six-target [sign probe comparison](benchmark_probes.json) is preserved
separately. To replay it, run [benchmark_probes.py](benchmark_probes.py)
without data arguments in the [study environment](README.md#replay).
Its 54 and 420 outputs use the means and mean squares of the first 27
and 210 units of the same 420-state systems, respectively. The results
are population projections on all 4,096 length-12 sign strings.

[Source](reservoir.py) · [Seed-level results and paired decisions](reservoir.json) · [Original moments comparison](../pooled_signatures/reclocking/rocket.md)

On FordA the time average of a fixed recurrent network was much more
predictive than its final state. The 420 explicit moments from spaced
triples were within one percentage point of each of the pooled readouts
when averaged over the three seeds.

| Features per trace | Width | Mean accuracy (%) | Seed range (%) |
|---|---:|---:|---:|
| Terminal state | 420 | 60.23 | 59.62–60.98 |
| Time mean | 420 | 92.07 | 91.67–92.50 |
| Time mean of squares | 420 | 92.07 | 91.89–92.20 |
| Both means on the first 210 units | 420 | 92.30 | 92.20–92.42 |
| Spaced moments through degree four | 420 | 92.95 | Deterministic |

## Controlled change in readout

For each raw 500-sample trace, start with $h_0=0$ and use the same 420
states for every readout of that seed. The row-vector update is

$$
h_t=\tanh(h_{t-1} W+x_t u+b).
$$

Take $W=0.95Q$ with $Q$ orthogonal from a Gaussian QR with positive
diagonal convention. Draw each coordinate of $u$ and $b$ independently
from uniform distributions on $[-0.5,0.5]$ and $[-0.2,0.2]$, respectively.
These are fixed choices. Use every sample, without washout or leakage
mixing, and average over the 500 updates where applicable. The mixed
readout concatenates the means and the uncentered second moments of the
first 210 coordinates of the same full system. It uses all 420 states
internally. Seeds are 4319, 4320 and 4321.

For exact $Q$, a common input suffix of length $k$ shrinks any difference
of two incoming states in Euclidean norm by a factor at most $0.95^k$.
This follows from the operator norm of $W$ and the unit Lipschitz constant
of tanh. The terminal readout can thus suppress early evidence even when
that evidence contributed to many earlier states. Time averaging lets
such states contribute directly. The bound alone cannot explain the
observed accuracy gap. For the rounded matrix the script checks
$\|W^\top W-0.95^2 I\|_F<10^{-5}$, giving an upper bound of
$\sqrt{0.95^2+10^{-5}}$ on its operator norm in real arithmetic.

## Do the errors overlap?

Over the same 1,320 test traces, the 420-feature mixed readout uniquely
classified 36–38 correctly per seed compared with the moments. The moments
uniquely classified 43–48 correctly. After seeing these discrepancies, we
concatenated the two standardized blocks and fitted one ridge classifier
with one penalty. As a further post hoc width control we also read out both
means on all units.

| Post hoc readout | Width | Mean accuracy (%) | Seed range (%) |
|---|---:|---:|---:|
| Both means on all 420 units | 840 | 92.42 | 92.27–92.58 |
| Both means on the first 210 units plus 420 spaced moments | 840 | 93.71 | 93.64–93.79 |

Adding the mixed readout to the moments gained 15–23 correct decisions and
lost 6–12 for a net gain of 9–11 per seed. The combined classifier still
has an additive score. It cannot express arbitrary products between the
two feature blocks. It also needs both computations and twice the output
width of either 420-feature baseline.

## Holding the signal fixed

The first hybrid combines differences with raw levels. To check this
confound we ran a separate [post hoc control](signal_control.py) with
the same input channel for both blocks. See [counts and paired decisions](signal_control.json).
The wider moment control doubles the maximum gap from 32 to 64 and
retains all the original measurements. It increases reach and produces
836 outputs. Its width differs from the hybrid by four.

| Representation | Width | Levels (%) | First differences (%) |
|---|---:|---:|---:|
| Moments at gaps 1–32 | 420 | 93.18 | 92.95 |
| Recurrent means and squares on 210 units | 420 | 92.30 | 93.06 |
| Moments at gaps 1–64 | 836 | 93.56 | 94.02 |
| Recurrent means and squares on all units | 840 | 92.42 | 93.16 |
| Moments at gaps 1–32 and recurrent outputs on 210 units | 840 | 93.48 | 94.29 |

Each recurrent entry averages the same three seeds. To keep the input
gain comparable, divide first differences entering the network by the
training RMS (0.31009). Positive global scaling cancels in standardized
monomial columns. Levels use the provided waveforms with no further
scaling before extraction. The level moments use all 500 samples,
implemented by feeding their cumulative sums with an initial zero to
the differencing extractor. The script checks the round trip. For a
nonrecurrent two-input reference, concatenating the two 420 moment
blocks reached 93.86%.

For differences the hybrid got 1,250, 1,243 and 1,241 right compared
with 1,241 for the wider moments. For levels, the hybrid averaged one
fewer correct than the wider moments. The choice of input and the
additional lag coverage matter for interpreting the initial gain.
This comparison gives no clear reason to prefer either wider model
across tasks.

## Scope and replay

We used the hash-checked FordA files and official 3,601/1,320 split via
the [existing loader](../forda/run.py). The deterministic comparator uses
the [same moment code](../pooled_signatures/reclocking/compare_rocket.py)
on first differences as the earlier comparison. The network consumes raw
samples. All readouts use training-only column standardization and
RidgeClassifierCV at ten log-spaced penalties from 0.001 to 1,000.
The training scaler is held fixed in the default leave-one-out penalty
criterion. Reservoir weights are independent of data. Each model fixes its random map before fitting and uses training labels
for penalty selection. The split has been inspected
several times and the 840-feature variants are exploratory. Seed ranges
describe variability conditional on this split. They cannot establish
an advantage across datasets, runtime, or reservoir designs.

The recurrent calculation and pointwise squares use float32 with float64
sums. Across five traces per seed including block boundaries, the maximum
absolute error versus a single-trace double precision reference for final,
mean and mean-square states was below $8.2\times10^{-7}$. Last digits may
vary with the numerical backend. The JSON records correct counts, selected
penalties and paired errors against moments.

Run on CPU from TensorSig with the previous FordA archive. The shared
comparison module imports aeon. No aeon feature extractor is run here.

```sh
VECLIB_MAXIMUM_THREADS=4 OPENBLAS_NUM_THREADS=4 uv run --no-project --python 3.12 \
  --with aeon==1.7.0 --with numpy==2.5.5 --with scikit-learn==1.9.1 \
  python -B research/rich_representations/reservoir.py FordA.zip > forda-esn.json
VECLIB_MAXIMUM_THREADS=4 OPENBLAS_NUM_THREADS=4 uv run --no-project --python 3.12 \
  --with aeon==1.7.0 --with numpy==2.5.5 --with scikit-learn==1.9.1 \
  python -B research/rich_representations/signal_control.py FordA.zip > forda-signal.json
```
