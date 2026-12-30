# Can an engine-noise archive support a new classifier?

A ridge classifier trained from **128 stored signature words** reproduced
all 1,320 decisions of one trained from the full 510 entries. The temporal
code raised accuracy from 59.24% to 81.97% over ordinary scalar signatures
of the same windows. Several controls did better. This is a useful test of
exact feature reduction and of how a downstream model responds to rounding.

[FordA](https://www.timeseriesclassification.com/description.php?Dataset=FordA)
is a binary automotive symptom task from the 2008 WCCI competition, available
in the [UCR archive](https://cs.ucr.edu/~eamonn/time_series_data_2018/).
We used its fixed split of 3,601 training and 1,320 test recordings. The
[analysis plan](protocol.md) was written before fitting. The unit of
analysis is a recording. There is no vehicle-level holdout claim.

## What the code adds

Each 500-sample trace gives 499 first differences. For each consecutive
triple $(a,b,c)$ the scalar signature at degree $m$ is just
$(a+b+c)^m/m!$. Lifting the increments to $(a,0),(b,b),(c,2c)$ adds, for
example, the signed area $(S_{01}-S_{10})/2=(ab+2ac+bc)/2$. It detects
local lag products even if the three-step displacement is unchanged.
We averaged over all 497 triples per recording. Already the six words
through degree two reached 80.38%.

Each row below used the same five-fold TRAIN ridge procedure, with an
independent penalty choice per representation. The last two columns count
test records classified correctly by only the depth-eight code or only
the comparison in that row.

| Input | Features | Correct | Accuracy | Code only | Other only |
|---|---:|---:|---:|---:|---:|
| Ordinary scalar, depth 8 | 8 | 782 | 59.24% | 416 | 116 |
| Lag products 0–2 of differences | 3 | 1,054 | 79.85% | 53 | 25 |
| Pascal, depth 2 | 6 | 1,061 | 80.38% | 41 | 20 |
| Pascal, depth 4 | 30 | 1,059 | 80.23% | 45 | 22 |
| Pascal, depth 6 | 126 | 1,070 | 81.06% | 20 | 8 |
| Pascal, depth 8 | 510 | 1,082 | 81.97% | 0 | 0 |
| Graph archive, depth 8, FP64 | 128 | 1,082 | 81.97% | 0 | 0 |
| Clock increments $(x,1)$, depth 8 | 510 | 1,144 | 86.67% | 16 | 78 |
| All divided triple monomials, depth 8 | 164 | 1,178 | 89.24% | 38 | 134 |
| Power spectrum, excluding DC | 250 | 1,200 | 90.91% | 86 | 204 |
| Lag products 0–127 of original samples | 128 | 1,212 | 91.82% | 79 | 209 |

## How 128 words replace 510 entries

The scalar three-row graph mask at degree $m$ keeps $0^m$ and
$0^a1\,0^{b-1}1^c$ for $a+b+c=m$ and $b>0$. A single physical channel
removes any dependence on the graph period. This gives
$1+m(m+1)/2$ words per level and 128 in total. At equal precision that is
74.9% fewer numbers than the full tensor and 74.4% fewer than the raw
trace. The trace itself and arbitrary future signal features cannot be
recovered. These counts exclude shared maps and the classifier.

For each degree let $Q$ be an orthonormal basis of the column space of
the divided-moment-to-word matrix, and $R$ the row selector. Decode a
stored column $Ry$ to $(RQ)^{-1}Ry=Q^\top y$. This preserves inner
products, including after centering and scaling each degree by a single
training RMS. Fitting standard ridge directly on the selected words would
change the penalty. The replay computes selected rows from pooled moments,
and separately computes the full tensor as a reference. It checks the maps
against direct concatenation and the area formula against all recordings.
The FP64 refit had relative test score error $1.83\times10^{-7}$.

## Precision can matter more than chart size

Freeze the full classifier and round only the archive. The errors below
are Euclidean norms over TEST divided by the corresponding reference norms.
FP16 uses one power-of-two scale per degree and recording, eight extra
scales per record, with graph rows normalized as in the NATOPS experiment.

| Archive | Degree-8 tensor error | Score error | Flips | Correct |
|---|---:|---:|---:|---:|
| Graph FP64 | 4.57e−16 | 1.61e−12 | 0 | 1,082 |
| Graph FP32 | 2.73e−8 | 1.39e−4 | 0 | 1,082 |
| Graph FP16 | 2.34e−4 | 1.14 | 337 | 895 |
| Orthogonal FP16 | 2.02e−4 | 0.805 | 279 | 943 |

**Post hoc diagnosis.** Rounding only degree two changed 295 decisions.
All four words at that degree are stored, so omitted-word reconstruction
cannot explain those changes. Degree four alone changed 168 decisions
and degree eight alone changed 10. These counts overlap. With block
weight $w_m$, training RMS $s_m$ and rounding error $e_m$, the score
change is $\sum_m w_m^\top e_m/s_m$. Small tensor error can matter when
the standardized weight norm is large. Here the norm was 6,314 overall,
including 2,702 at degree two. Four of five folds preferred the smallest
penalty tested ($10^{-10}$). Omitting any one fold's validation counts
preserved this choice. A direct SVD refit at that penalty reproduced all
decisions. The grid boundary limits conclusions about the optimum.

Repeating training and tuning on the FP16 graph archive chose $10^{-8}$,
reduced the weight norm to 385 and gave 1,054 correct (79.85%). The
[full results](results.json) include all per-degree and fold diagnostics.
No further test-based tuning was performed.

## Replay

Run from the TensorSig root with NumPy (tested with 2.5.4). The
[script](run.py) reads two text members directly from the public ZIP,
verifies their hashes, and writes JSON to stdout. No sibling repository
or GPU is needed. Two repetitions produced identical JSON here. Small
numerical differences are possible across linear algebra libraries.

```sh
work=$(mktemp -d)
curl -fLsS https://www.timeseriesclassification.com/aeon-toolkit/FordA.zip -o "$work/FordA.zip"
env VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  .venv/bin/python -B research/forda/run.py "$work/FordA.zip" > "$work/results.json"
diff -u research/forda/results.json "$work/results.json"
```
