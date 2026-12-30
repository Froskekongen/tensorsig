# Predicting useful enrichments on UCR and UEA

30 December 2026. Frozen before fitting on this panel or inspecting its
test results. We chose eight small to medium fixed-length tasks to test
four distinct predictions. We used the archive descriptions linked
below and prior work on other tasks. These are deliberate case studies.
We downloaded the archive zips and checked names and hashes before
freezing. No dataset selection or family selection based on test scores.

## Predictions

The primary prediction on each row is a **strict increase in test
accuracy** from replacing 168 of 420 polynomial features with the
named family. The empirical comparison against MiniROCKET is open.
A tie counts separately. A secondary, harder test asks whether the
named family beats the mean of the other applicable enrichment swaps.
Report all alternatives and the number of outright family wins.

| Archive and description | Chosen swap | Reason the original measurements might be insufficient |
|---|---|---|
| UCR [BME](https://www.timeseriesclassification.com/description.php?Dataset=BME) | Position | The early and late versions of a bump can have the same pooled local statistics. Absolute position distinguishes the classes. |
| UCR [UMD](https://www.timeseriesclassification.com/description.php?Dataset=UMD) | Excursion | The sign of a bump matters, either end is allowed. Signed occupancy and overshoot can preserve its polarity while averaging over location. |
| UCR [PowerCons](https://www.timeseriesclassification.com/description.php?Dataset=PowerCons) | Position | Daily household profiles may differ by when consumption occurs between seasons. |
| UCR [FreezerRegularTrain](https://www.timeseriesclassification.com/description.php?Dataset=FreezerRegularTrain) | Excursion | The two appliances may differ in on-state dwell and switching at a characteristic load. |
| UEA [BasicMotions](https://www.timeseriesclassification.com/description.php?Dataset=BasicMotions) | Envelope | Watches see movements of different intensity and cadence with uncertain phase. |
| UEA [Epilepsy](https://www.timeseriesclassification.com/description.php?Dataset=Epilepsy) | Envelope | Walking, running, sawing and simulated movements may differ in the scales at which bursts recur. This is an activity task on healthy participants. |
| UEA [RacketSports](https://www.timeseriesclassification.com/description.php?Dataset=RacketSports) | Orientation | Coordinated accelerometer and gyroscope changes could reveal the direction of a stroke. |
| UEA [UWaveGestureLibrary](https://www.timeseriesclassification.com/description.php?Dataset=UWaveGestureLibrary) | Orientation | Lagged axis order could distinguish gestures with similar single-axis dynamics. |

A further signed prediction is that the **gain** of Position over the
polynomial reference is larger on BME than on UMD. The similar pulse
descriptions give this comparison a specific rationale. Also report
the corresponding difference against Excursion. Absolute location is
outside uniform pooling on arbitrary isolated motifs. The real records
need not be indistinguishable, since edges or other events can act as
reference points. Analogous cautions apply to all the predictions.
The [theory](../../../../local_offset_coded_signatures/markdown/rich_representations/coverage.md)
identifies which information might be missing, without identifying the
label law. The archive descriptions supply the extra assumptions.

## Feature budgets

Keep each official split. Use each channel's first differences $u$
and centered levels $z=x-\bar x$ with the mean computed within that
record and channel. Centered levels are reconstructible from the
differences by cumulative sum and centering. Both discard constant
offsets. No per-record variance normalization. No learned projections.

* **Poly** is the [FordA reference](../../pooled_signatures/reclocking/compare_rocket.py)
  on first differences. Use spacings 1–32 and powers through four on
  triples $(0,d,2d)$, anchored and deduplicated with denominator
  $n_u+2$. Take the existing order by spacing, degree and loads,
  interleaving channels inside each key and stopping at 420. This
  preserves all 420 values for each univariate task. For three or
  six axes it keeps 140 or 70 values per channel. Skip spacings with
  $2d\ge n_u$. The tasks have sufficient supports.
* All swaps retain the same first 252 Poly columns. Report this **Core**
  alone to check the effect of deletion. Include a **Level** swap using
  the first 168 corresponding moments on $z$ to control the change
  of signal, and a full **LevelPoly** with 420 moments on $z$.
* **Position** uses low-frequency cosine projections with weights
  $\cos(\pi k(i+1/2)/L)$ for the length $L$ of each sequence. For each
  $k=1,2,\ldots$ take $z,z^2,u,u^2$ and every channel. These weights
  measure the time of an event relative to the record.
* **Excursion** uses the positive and negative exceedance indicators
  and the two corresponding excess magnitudes at half the per-channel
  RMS of training $z$. Include the four means, then all 16 ordered
  products at each positive lag. These measure occupancy, dwell and
  transitions.
* **Envelope** uses absolute differences of adjacent block means
  of $z$ at dyadic half-widths $h=1,2,4,\ldots$ with $4h\le L_z$.
  Include means, then all ordered products at positive lags across
  these scales. Align by the start of the first block, using valid
  positions for both responses.
* **Orientation** is multivariate only. For each positive lag $d$ and
  unordered axis pair $a<b$ take the mean of
  $z_{i,a}z_{i+d,b}-z_{i,b}z_{i+d,a}$. Include a separate **Symmetric**
  control with the plus sign. Both contain cross-axis information,
  and only Orientation changes sign under time reversal.

For lagged extras sweep lags from one upward, taking ordered pairs in
lexicographic order, channels innermost when applicable. Average over
valid starts. Stop at exactly 168 columns. Compare the named family
with the other two (UCR) or three (UEA) named families. Level and
Symmetric are diagnostic controls. A swap can lose a useful polynomial
term. It preserves only the common core for future linear recoding.

## Training and reporting

Train aeon MiniRocket on the original multichannel waveform (float32)
at 420 columns and the standard request of 10,000 (9,996 actual).
Use seeds 4319–4323 for both and average their test accuracies. Keep
seed-level scores, without treating seeds as extra test records.
Our deterministic features use float64. Match **stored column count**,
without assuming equal numerical rank, cost or channel mixing.

Use the same train-only StandardScaler and RidgeClassifierCV with
ten log-spaced penalties from $10^{-3}$ to $10^3$ for all methods.
Keep the full training transform fixed in the internal selection step,
as in the previous pilot. Use official test accuracy, paired counts of
only one model correct, and a dataset-weighted mean with each task
counted once. Report exact two-sided paired binomial tests for the
eight predicted swaps versus Poly, with Holm correction. These are
sensitivity summaries assuming independent records. Repeated subjects,
shared households, hand-selected tasks and the single split constrain
inference. A positive point estimate need not be a reliable improvement.
No tuning on the panel's test labels or substituting the best family
after observing scores. Report technical deviations explicitly.
