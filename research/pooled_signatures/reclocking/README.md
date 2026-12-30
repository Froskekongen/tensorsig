# Choosing a temporal code after collection

**Keep the 20 moments if the next query is unknown.** In this scalar
experiment three extra numbers beyond a complete midpoint report suffice
for every later three-slot code through degree four. They rescue a
filtered cubic exactly. Ridge on all 20 values also did better than the
midpoint on two of four hydraulic tasks and on FordA. Choosing a single
clock by validation made little difference.

[Mathematics and counterexamples](../../../../local_offset_coded_signatures/markdown/task_aware_representations/changing-the-clock.md) · [Plan before fitting](PLAN.md) · [Study](study.py) · [All folds and paired changes](results.json) · [Numerical controls](replay.py) · [Control results](replay.json)

## Was anything useful lost?

Imagine a logger retaining one unlabeled summary per run. A new analyst
wants the average cube of $x-y/2-z$ over consecutive triples of signal
differences. This is a three-tap contrast with middle clock weight 0.75.
With rows $(1,0),(1,2t),(1,2)$ apply the linear functional $(1,-1)$
to each slot of the cubic tensor at $t=0.75$ and multiply by six.
We compute the raw third moment. Other queries such as centered
skewness also require the corresponding mean and variance.

The direct moment evaluation reproduced the waveform calculation across
**all 2,205 pressure records and 4,921 FordA traces**. The relative
Euclidean discrepancies were $2.96\cdot10^{-16}$ and
$1.31\cdot10^{-15}$ in binary64. A weighted least squares fit with
intercept predicting the new statistic from all 17 midpoint directions
had held-out relative RMSE of **18.74%** and **1.15%** respectively,
using the RMSE of predicting the training mean as denominator. These
are different normalizations. One compares numerical replay with the
direct answer, the other compares a fitted approximation with a
constant predictor. The latter has access to training examples of the
new statistic. There is no distribution-free impossibility of a good
approximation. FordA shows how small the remaining gap can be.

## Would a different clock help learning?

Scores are percentages. The validation procedure selects one global
middle weight per task and training split. The same 20 entries support
each fit, except the raw controls, which were computed separately from
the trace. The midpoint and selected models both have 17 coordinates.
Direct use of all 20 is a larger hypothesis class.

| Task | Constant | Ordinary | Midpoint | Selected | All moments | Raw control |
|---|---:|---:|---:|---:|---:|---:|
| Cooler | 27.78 | 59.88 | 83.44 | 83.50 | 87.60 | 97.98 |
| Valve | 16.67 | 12.37 | 13.03 | 13.03 | 12.83 | 51.68 |
| Pump | 27.78 | 34.38 | 37.21 | 37.03 | 36.96 | 65.16 |
| Accumulator | 13.89 | 30.85 | 65.36 | 64.72 | 68.72 | 59.78 |
| FordA symptom | 51.59 | 53.71 | 80.08 | 80.15 | 81.14 | 90.98 |

On the planned hydraulic split the bank beats the midpoint on accumulator
in all five outer folds and on cooler in four. For valve the whole
approach is weaker than the constant control. On FordA the selected
clock corrects exactly one midpoint error and introduces none. Against
the selected model, the bank gains 26 and loses 13. The selected FordA
penalty hits the small end of the grid. These are exploratory differences
on the same test collections, without a significance or transfer claim.

### Did a fitted classifier actually need the extra directions?

Project the centered moment vectors onto the midpoint subspace before
evaluating the selected clock. Score once with the frozen head and
once after refitting it at the selected penalty. Both diagnostics
inherit a choice made with access to the full training archive. The
standalone baseline is the separately tuned midpoint. The final column
fits only the three orthogonal directions missing at midpoint.

| Task | Selected weights in outer fold order | Frozen | Refit | Missing only |
|---|---|---:|---:|---:|
| Cooler | .5, .8, .8, .9, .4 | 83.97 | 83.44 | 42.33 |
| Valve | .5, .5, .5, .3, .5 | 12.93 | 13.03 | 17.30 |
| Pump | .8, .1, .1, .1, .1 | 37.60 | 37.21 | 26.35 |
| Accumulator | .9, .1, .5, .9, .9 | 62.33 | 65.43 | 26.12 |
| FordA symptom | .8 | 79.17 | 80.15 | 62.50 |

FordA illustrates the hazard. A frozen head loses nearly one percentage
point, yet a refit recovers the selected accuracy. Good marginal prediction
from the missing directions does not establish incremental value. Choosing
a different clock also discards directions the midpoint can see.

### Data and grouping

- [Helwig, Pignanelli and Schütze, UCI Hydraulic Systems](https://doi.org/10.24432/C5CW21)
  ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)) has 2,205
  cycles from one rig. Use PS1 only, 6,000 pressure readings per cycle
  at 100 Hz, all cycles including transient ones. The first four columns
  of the profile give the tasks. Keep the 144 joint settings together
  as groups, with each setting receiving unit total weight in training,
  validation and testing. Use five random folds of settings and inner
  validation on each of the other four in turn. Aggregate held-out
  predictions across folds. Paired totals in the JSON are equivalent
  setting weights, often fractional. This split simulates later labels
  on held-out combinations on one rig. It uses the labels to group
  records, has no chronological holdout and cannot establish performance
  on new equipment. The raw comparator averages each successive block
  of 300 readings, retaining absolute level and phase.
- [FordA](https://www.timeseriesclassification.com/description.php?Dataset=FordA)
  supplies 3,601 training and 1,320 test traces, 500 readings each.
  Use the official split and the [previous study's](../../forda/README.md)
  stratified training folds. The test split has been used before. Give
  each trace unit weight. The raw comparator is mean sample lag products
  at lags zero through nineteen. Our padding, cutoff and metric differ
  from the earlier FordA results.

Random groups can have very different class proportions. The constant
control predicts the training majority with ties going to the smallest
class. After seeing the low valve scores we repeated the entire hydraulic
study with four folds defined by the sum of the four zero-based ordinal
condition indices modulo four. Each marginal is now balanced by setting,
since there are two four-level factors. Each task still uses a separate
nested selection. This is a **post hoc sensitivity check** on the same rig.

| Task | Midpoint | Selected | All moments | Raw control |
|---|---:|---:|---:|---:|
| Cooler | 84.45 | 84.73 | 87.31 | 98.87 |
| Valve | 21.12 | 21.08 | 21.00 | 52.09 |
| Pump | 45.12 | 45.06 | 47.47 | 70.72 |
| Accumulator | 71.70 | 71.78 | 72.26 | 67.79 |

The advantage of the full bank for accumulator shrinks to 0.55
percentage points. Valve remains below a 25% constant rule.

### What the learner receives

Take first differences and add two zero increments per end. In each
record average $x^a y^b z^c$ for $a>0$ and $1\le a+b+c\le4$ over
**all** triples, including the padded ones. This gives 6,001 windows
per pressure record and 501 per FordA trace. Every monomial with leading
empty slots has the same mean as its leftmost translate. The 20 values
are thus sufficient, 160 bytes per record at binary64 excluding shared
maps and metadata. No individual window or pooled label is stored.
This convention eliminates differences of the two boundary pair
marginals. Ordinary open windows without padding have different ranks.
The code simulates discarding paths in memory and keeps the source files
for checks. The learner has no waveform input except for the explicit
raw baseline.

Use the Euclidean metric of $\mathbb E[(x,y,z)^{\otimes m}]$. For an
anchored moment multiply by the square root of the sum of multinomial
coefficients across its translates. The expanded tensor has the same
inner products as these reduced coordinates. Compute each signature
map by enumerating all ordered cuts in endpoint axes $(1,0),(1-t,t),(0,1)$.
Use orthonormal bases of the row spaces, with numerical rank checked
against the theoretical dimensions. Ordinary pooling retains just the
one displacement-power direction per degree. Direct Chen multiplication
checks every level and all nine clocks for the first record of each dataset.

Center inside the fitting split and divide each complete degree by the
training standard deviation of the ordinary displacement power, computed
with the same weights. This common scalar is available at every clock.
The ordinary direction itself has unit coefficient norm. Scale the raw
control by one centered training RMS of its vector norm. Use a free
intercept and minimize weighted mean squared error on class indicators
plus the penalty times squared Frobenius norm. Fit by SVD in binary64.
Maximize inner validation accuracy on 13 penalties $10^0,\ldots,10^{-12}$
and, where applicable, nine clocks $0.1,\ldots,0.9$. Break tied weighted
counts rounded to eight decimal places by midpoint first, then ascending
remaining clock and largest penalty for that clock. No selection uses
the outer scores. Each held-out record contributes once.

## What should the writer store?

A [post hoc check](replay.json) rounds the report once to IEEE binary32
and solves in binary64. The moment metric is as above. Keep 20 values
in every case. The first row stores the scaled moments directly. Each
other row keeps 17 orthonormal midpoint coordinates and three more
values. The three words are $011$ at degree three and $0111,0011$ at
degree four, on rows $(1,0),(1,t),(1,1)$. The derivative is with respect
to $t$ at $1/2$. The gap is from that midpoint. The last two columns
are relative Euclidean errors on the **same** cubic query over all records
in each dataset, compared with the unrounded moment result.

| Format | Degree-four condition | Hydraulic | FordA |
|---|---:|---:|---:|
| Moments | 1 | 1.96e−8 | 1.34e−7 |
| Orthogonal complement | 1 | 2.57e−8 | 7.14e−8 |
| Derivatives | 12.4 | 4.38e−8 | 2.28e−7 |
| Words at gap 1/4 | 51.1 | 1.72e−7 | 1.12e−6 |
| Words at gap 1/256 | 3,164 | 7.53e−6 | 5.75e−5 |
| Words at gap 1/65,536 | 809,702 | 1.94e−3 | 1.44e−2 |

All second-clock supplements above are sufficient in exact arithmetic.
The last result is an extrapolation to a fixed distant query. Close
clocks need not be poor for interpolation. The practical choices here
are direct moments or a complement if the original report must survive.

Finally, [the constrained ridge formula](../../../../local_offset_coded_signatures/markdown/task_aware_representations/changing-the-clock.md#fitting-a-clock-by-changing-a-small-system)
uses a three-by-three solve for each middle weight after preparation.
At a fixed penalty of $10^{-6}$ on the first accumulator split and
FordA, the largest absolute score discrepancy over all nine clocks
against independent SVD fits was $7.67\cdot10^{-12}$ or less.
This is a finite arithmetic check. No speedup, normal-equation
stability or accuracy result for continuous clock search follows.

## Replay

Run from the TensorSig root. Only NumPy and the local [FordA helper](../../forda/run.py)
are needed. The scripts check member hashes. Data are downloaded separately.
The recorded environment was Python 3.14.9 and NumPy 2.5.4 on CPU.

```sh
work=$(mktemp -d)
curl -fLsS https://archive.ics.uci.edu/static/public/447/condition+monitoring+of+hydraulic+systems.zip -o "$work/hydraulic.zip"
curl -fLsS https://www.timeseriesclassification.com/aeon-toolkit/FordA.zip -o "$work/FordA.zip"
p=research/pooled_signatures/reclocking
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for script in study replay; do
  .venv/bin/python -B "$p/$script.py" "$work/hydraulic.zip" "$work/FordA.zip" > "$work/$script.json"
done
diff -u "$p/results.json" "$work/study.json"
diff -u "$p/replay.json" "$work/replay.json"
```

Small floating-point differences, including the basis returned by SVD
and its effect on rounding, can vary by library. The exact rank and
collision checks have [separate instructions](../../../../local_offset_coded_signatures/markdown/task_aware_representations/checks/README.md#changing-the-clock).
