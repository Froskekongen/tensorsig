# Choose temporal codes after multiscale pooling

[Program](../../../local_offset_coded_signatures/markdown/rich_representations/README.md) · [Decoding and minimum widths](../../../local_offset_coded_signatures/markdown/rich_representations/recoding.md) · [Learning plan](PLAN.md)

The writer observes the input once. The reader gets only a list of
pooled products, their offset patterns and the normalization metadata.
The exact experiments ask which codes the reader can still evaluate.
The statistical experiments ask which part of the archive helps a
learner. The previous external benchmarks are retained separately.

## Enriching the local function space

The [controlled comparisons](enrichment.md) hold the width fixed while
varying powers, harmonics and cells. They also quantify when estimating
an extra frequency pays, test retrospective filtering and illustrate
what can be missing even with every smoothing scale. A
[threshold crossing example](enrichment.md#how-much-detail-after-a-crossing)
prices the ability to select wavelets after the record is gone.
The [five checks](enrichment.md#replay) need no downloaded data.

The [UCR and UEA study](archive_panel/README.md) used
[eight predictions fixed before fitting](archive_panel/PLAN.md).
Replacing 168 of 420 incremental moments with the predicted measurements
raised mean accuracy from 80.87% to 92.49% on the selected official
splits. MiniROCKET averaged 96.92% at 420 columns. The report includes
all competing families, paired errors, controls and seed ranges.

## Exact recoding

Consider equally spaced triples of scalar increments at spacings
1, 2 and 3. Zero-extend the record and sum over all translates with
denominator $n+2$ for $n$ increments. Through degree four there are
46 distinct translated monomials. The following checks use only
Python integer and rational arithmetic.

* [Decode after pooling](check_recode.py). For a nine-increment record,
  the decoder received only these 46 measurements. All 540 ordered
  coordinates matched independent products of segment exponentials
  across the three supports under a common midpoint, distinct middle
  labels $d/5$ and a three-channel rational temporal table. A separate
  224-coordinate archive that distinguishes rises and falls recovered
  all 46 moments under two choices of gains.
* **Ask for an unrecorded support.** The sites $(0,1,3)$ need only
  available lags through degree two. Suppressing the middle row permits
  the two endpoints through four. At $t=1/3$ the cubic word 000 differs
  by $1/11$ for the records 110100000 and 101100000 even though their
  archives coincide. No later algorithm can infer that value on both.
* [Price a family of contrasts](check_contrasts.py). Compare the
  support $(0,1,3)$ to $(0,2,3)$. Four extra pooled differences
  suffice for all shared-clock word contrasts through four. All 30
  contrasts matched recomputation at each of three later labels.
  Independent clocks require eight extra coordinates, as do both
  complete reports with a common clock. Six families of mixed outputs
  were checked through degree six.
* [Rank of a fixed code](check_rank.py). For 32 spacings through
  degree four, a full moment archive has 420 independent coordinates.
  A single midpoint readout has rank 372. The remaining 48 directions
  are available for another code if the archive retains them.
  See the [scope record](../../../local_offset_coded_signatures/markdown/audit/chronological-descent-algebras/shared-lags.md)
  for the small exhaustive checks and the larger 484-coordinate case.

## Mechanism recovery

Under the uniform law on all 4,096 length-12 sign strings, project each
centered target onto each archive's centered linear span. The entries
are fractions of recoverable variance rounded to zero or one. There is
no training split or fitted classification threshold in this experiment.

| Target | Base 46 | Cubic 47 | Contrast 50 | Both 54 |
|---|---:|---:|---:|---:|
| Lag-2 product | 1 | 1 | 1 | 1 |
| Cubic at 0, 2, 4 | 1 | 1 | 1 | 1 |
| Cubic at 0, 1, 3 minus cubic at 0, 2, 3 | 0 | 1 | 1 | 1 |
| Quartic contrast residual | 0 | 0 | 1 | 1 |
| Sum of the same two asymmetric cubics | 0 | 0 | 0 | 1 |
| Lag-7 product | 0 | 0 | 0 | 0 |
| First minus last input | 1 | 1 | 1 | 1 |
| Product at 0, 1, 2, 3 | 0 | 0 | 0 | 0 |
| Centered rank on signs | 24 | 25 | 27 | 30 |

The base archive contains the 46 moments above. The 47-value archive
adds only the signed cubic coincidence. The 50-value archive includes
the differences for all four genuine three-site monomials. The 54-value
archive keeps all four measurements for each shape separately.
The quartic probe takes
$\sum_i u_i^2(u_{i+1}-u_{i+2})u_{i+3}$ and removes its projection onto
Base, isolating the information gained. It is a deliberately constructed
diagnostic. The endpoint contrast survives because squaring an in-range
sign gives one and the zero padding remains zero.

Widths count coordinates independent on free real inputs. Centered ranks
and capacities here are specific to the sign law. For instance one of
the four additional differences vanishes when the middle samples are
squared on signs. See the [orthogonality argument](../../../local_offset_coded_signatures/markdown/rich_representations/learning.md#measuring-mechanisms-under-a-law),
[script](mechanism.py) and [projections](mechanism.json). The relative
singular value cutoff is $10^{-10}$ after unit column normalization.

## Label budget on FordA

The [writer](design.py) forms one 484-value archive per recording.
It releases the waveform before choosing the training examples, code,
basis or penalty. Every model below is fitted from this same archive.
Widths here count model inputs. An Equal model uses 420 of the stored
values. For the Hermite basis the training RMS is computed as
$\sqrt{(n+2)\overline{Z_{(0,0)}}/n}$ for $n=499$ increments.
The archive-only fit reproduced the previous JSON byte for byte.

Use the [official split](https://www.timeseriesclassification.com/description.php?Dataset=FordA)
and [hash-checked loader](../forda/run.py). The table gives test accuracy
in percent on the same 1,320 observations. For each reduced budget it
shows the mean of five nested stratified training draws and their range.
Seeds range from 4319 to 4323. Full training is deterministic.

| Features | Width | 64 labels | 256 labels | 1,024 labels | 3,601 labels |
|---|---:|---:|---:|---:|---:|
| Equal | 420 | 87.33 (85.68–90.00) | 90.73 (90.15–91.14) | 92.65 (92.42–92.95) | 92.95 |
| Powers and pairs | 292 | 87.53 (86.29–88.79) | 90.55 (89.92–91.97) | 92.33 (92.12–92.80) | 92.65 |
| Exchange | 420 | 87.61 (85.98–89.24) | 91.18 (90.76–91.59) | 92.88 (92.73–92.95) | 93.11 |
| Union | 484 | 87.33 (85.83–90.00) | 90.70 (89.85–91.29) | 92.71 (92.58–93.03) | 93.18 |
| Pascal | 372 | 87.50 (86.14–89.62) | 91.00 (89.77–91.52) | 92.65 (92.42–93.03) | 93.03 |
| Soft Pascal | 420 | 87.55 (86.14–89.70) | 90.91 (89.77–91.44) | 92.70 (92.35–92.95) | 93.18 |
| Anchored Hermite | 420 | 87.73 (86.14–89.62) | 91.03 (90.45–91.59) | 92.32 (91.89–92.73) | 93.18 |

The small-label results give weak evidence for a benefit from Pascal
on this split. With 64 labels its paired changes in correct counts
were +2, +8, −5, 0 and +6. At full size, soft Pascal gains four and loses
one compared with equal. Changing the basis and the induced penalty
helps in some settings and hurts in others. The overlapping draws and
previously examined split do not support model selection or a
generalization claim. [All counts and penalties](design.json) · [Script](design.py)

### What changes in each fit

* **Support.** Use first differences of the 500 samples. Zero-extend the
  499 increments and pool all translates of each product divided by 501.
  Equal uses triples with spacings 1–32. Powers and pairs keeps every
  column except those on three distinct sites. Exchange keeps the same
  powers and pairs, then replaces the triples at spacings 17–32 with
  triples at sites (0,d,3d) and (0,2d,3d) for d from 1 to 8. It exchanges
  reach for shape diversity at equal width. Union keeps both sets.
* **Code.** In standardized coordinates use the orthonormal rows of the
  [original stacked Pascal map](../pooled_signatures/reclocking/compare_rocket.py)
  after accounting for training scales. Soft Pascal multiplies the
  orthogonal complement by 1/4, equivalent to a 16-fold ridge penalty
  there. Neither projection is standardized again.
* **Basis.** Replace powers of v, the increment divided by training RMS,
  by v, v², v³−3v and v⁴−6v² at each occupied site before pooling
  products. These are probabilists' Hermite polynomials minus their
  values at zero. They preserve padding and define an invertible
  triangular change on the included columns. There is no orthogonality
  assumption on the data. Standardizing the new columns changes the
  penalty. Undoing the basis change before applying the old scaler and
  ridge reproduces all full-training decisions, with maximum score
  error below 1.2e-12.
* **Readout.** Use a free intercept and RidgeClassifierCV with ten
  penalties log-spaced from 0.001 to 1000. Compute each mean, scale and
  code basis on the corresponding training subset and hold them fixed
  in the default leave-one-out criterion. Stratification uses the
  available training labels to simulate limited annotation.

### Earlier comparisons

The [external benchmarks](reservoir.md) and [ROCKET pilot](../pooled_signatures/reclocking/rocket.md)
measure predictive performance on the same split. They require the
waveform and are outside the family of post-collection decoders.

## Replay

From the TensorSig root, supply the same FordA.zip as the
[previous pilot](../pooled_signatures/reclocking/README.md#replay).
Python 3.12 on CPU with a separate environment leaves project
dependencies unchanged. All three exact checks use only the standard library.
The mechanism script needs the imported comparison packages and no data.

```sh
p=research/rich_representations
python3 -B "$p/check_rank.py"
python3 -B "$p/check_recode.py"
python3 -B "$p/check_contrasts.py"
run_rich_study() {
  VECLIB_MAXIMUM_THREADS=2 OPENBLAS_NUM_THREADS=2 uv run --no-project --python 3.12 \
    --with aeon==1.7.0 --with numpy==2.5.5 --with scikit-learn==1.9.1 \
    python -B "$@"
}
run_rich_study "$p/mechanism.py" > mechanism-replay.json
run_rich_study "$p/design.py" FordA.zip > design-replay.json
```

Rank calculations use fraction-free elimination. The pilot uses NumPy
and scikit-learn, so last digits can vary by backend. The mechanism
script also checks the pulse collision, all 484 translated features
and all 420 basis transforms against direct evaluations on separate
input arrays.
