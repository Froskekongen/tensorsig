# Do predicted enrichments help on UCR and UEA?

[Predictions before fitting](https://github.com/Froskekongen/tensorsig/blob/dc27ec9/research/rich_representations/archive_panel/PLAN.md) · [Protocol and dataset sources](PLAN.md) · [All fitted results](results.json) · [Replay](#replay) · [Research index](../README.md)

**The predicted change beat the 420-column polynomial reference on
seven tasks and tied on UMD.** Its mean accuracy was 92.49% against
80.87% for the reference. MiniROCKET won seven comparisons and tied
on BasicMotions, averaging 96.92% at the same width. The two questions
are distinct. Changing which information was retained helped, while
a gap to the comparator remains.

![Changes in accuracy for each swap, with preselected cells outlined and absolute accuracies for both MiniROCKET widths](panel.png)

## Fixed choices and held-out accuracy

The [plan](PLAN.md) identifies a possible missing component from each
archive description and fixes one enrichment. These choices are hypotheses
about the tasks. No test-set selection enters the predicted column.
Every input has its original official train/test split. Accuracy is in
percent. Each dataset has equal weight in its archive and the overall mean.
The two MiniROCKET columns are means over the same five fixed seeds.

| Dataset | Train / test | Choice | Poly | Predicted | Gain in points | Mini 420 | Mini 9,996 |
|---|---:|---|---:|---:|---:|---:|---:|
| BME | 30 / 150 | Position | 61.33 | 92.67 | +31.33 | 99.60 | 100.00 |
| UMD | 36 / 144 | Excursion | 92.36 | 92.36 | 0.00 | 99.31 | 99.31 |
| PowerCons | 180 / 180 | Position | 81.11 | 92.22 | +11.11 | 97.89 | 99.33 |
| FreezerRegularTrain | 150 / 2,850 | Excursion | 93.16 | 98.49 | +5.33 | 99.92 | 99.95 |
| **UCR mean** | | | **81.99** | **93.94** | **+11.94** | **99.18** | **99.65** |
| BasicMotions | 40 / 40 | Envelope | 87.50 | 100.00 | +12.50 | 100.00 | 100.00 |
| Epilepsy | 137 / 138 | Envelope | 92.75 | 96.38 | +3.62 | 99.86 | 100.00 |
| RacketSports | 151 / 152 | Orientation | 75.00 | 81.58 | +6.58 | 87.89 | 88.29 |
| UWaveGestureLibrary | 120 / 320 | Orientation | 63.75 | 86.25 | +22.50 | 90.94 | 93.25 |
| **UEA mean** | | | **79.75** | **91.05** | **+11.30** | **94.67** | **95.38** |
| **All tasks** | | | **80.87** | **92.49** | **+11.62** | **96.92** | **97.52** |

Gains use the unrounded scores. In the hardest comparison against other
enrichments, the chosen family was the unique best on **five of eight**
tasks (all four UEA tasks and PowerCons). It beat the mean of the other
eligible families on **six of eight**, missing on UMD and by 0.05 points
on FreezerRegularTrain. That alternative mean averaged 86.99%. The
controls below were excluded from the family contest as specified.

## Which predictions were specific enough?

These are the held-out accuracies for **every** candidate and control.
Each candidate replaces the same last 168 incremental moments.
Core retains only the first 252. Level replaces the last 168 by moments
of centered levels. LevelPoly takes all 420 moments from centered levels.
Symmetric changes the minus to a plus in the Orientation features.

| Dataset | Position | Excursion | Envelope | Orientation | Core | Level | LevelPoly | Symmetric |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BME | 92.67 | 72.67 | 95.33 | — | 68.67 | 72.67 | 80.67 | — |
| UMD | 95.14 | 92.36 | 93.75 | — | 93.06 | 94.44 | 57.64 | — |
| PowerCons | 92.22 | 87.78 | 86.67 | — | 78.89 | 82.22 | 86.67 | — |
| FreezerRegularTrain | 97.54 | 98.49 | 99.54 | — | 95.05 | 96.81 | 99.54 | — |
| BasicMotions | 92.50 | 95.00 | 100.00 | 95.00 | 82.50 | 97.50 | 97.50 | 97.50 |
| Epilepsy | 86.96 | 93.48 | 96.38 | 87.68 | 92.75 | 95.65 | 93.48 | 92.03 |
| RacketSports | 79.61 | 79.61 | 75.00 | 81.58 | 69.08 | 75.66 | 88.16 | 84.21 |
| UWaveGestureLibrary | 80.94 | 57.50 | 71.88 | 86.25 | 63.44 | 57.19 | 54.38 | 69.38 |
| **Mean of eight** | **89.70** | **84.61** | **89.82** | — | **80.43** | **84.02** | **82.25** | — |

* **Time of occurrence.** The predicted Position gain was 31.33 points
  on BME versus 2.78 on UMD. The difference of 28.56 points has the
  predicted sign. Using Excursion as the reference instead gives 17.22
  points. Envelope also did well on BME. Its multiscale valid windows
  can see boundaries and the relative spacing of the pulse and central
  plateau. High accuracy alone cannot establish the mechanism.
* **Thresholds.** Excursion tied Poly on UMD and trailed LevelPoly on
  FreezerRegularTrain. The latter improved by 6.39 points by changing
  the signal alone. There is little support here for prioritizing this
  threshold design. UMD had eight constant columns in the selected swap.
* **Wavelet envelopes.** Envelope was the best named swap on both
  activity tasks, but beat the simpler Level swap by just one correct
  case on each. Gains against the original reference overstate the
  evidence for the absolute wavelet response itself.
* **Cross-axis order.** On UWaveGestureLibrary the antisymmetric
  lag measurements beat their symmetric counterpart by 16.88 points
  (61 correct only with Orientation, seven only with Symmetric).
  RacketSports went the other way, with six versus ten. LevelPoly also
  exceeded both on RacketSports. A general preference for directed
  products across all gesture tasks would be premature.

**Additional descriptive checks chosen after seeing scores.** Using
Envelope on all tasks would have achieved 89.82%, 2.68 points below
the preselected choices. The best named candidate per row chosen with
test labels would average 93.31%. This is an upper reference for this
fixed list, with about 0.81 points of improvement available even with
perfect selection. Matching MiniROCKET will require better features
or fitting within this comparison.

Reassigning the same two pairs of family choices among the four tasks
in each archive gives six distinct assignments per archive. The
registered assignment ranked first in each. Across these reassignments
the mean was 91.11% on UCR and 86.72% on UEA. The margin over second
place was only 0.42 points on UCR and 2.89 on UEA. These hand-picked
tasks are not exchangeable, so no randomization inference is intended.

## Paired errors and uncertainty

The first two counts compare the named prediction to Poly on each
test record. We used two-sided exact binomial tests on discordant pairs
and Holm correction over the eight predeclared comparisons. The last
two columns are min–max accuracy over seeds on the same split.

| Dataset | Only predicted | Only Poly | Adjusted p | Mini 420 range | Mini 9,996 range |
|---|---:|---:|---:|---:|---:|
| BME | 49 | 2 | 7.07e−12 | 99.33–100 | 100–100 |
| UMD | 3 | 3 | 1 | 99.31–99.31 | 99.31–99.31 |
| PowerCons | 28 | 8 | 0.00597 | 96.11–98.89 | 98.89–99.44 |
| FreezerRegularTrain | 177 | 25 | 1.70e−28 | 99.82–99.96 | 99.93–99.96 |
| BasicMotions | 5 | 0 | 0.1875 | 100–100 | 100–100 |
| Epilepsy | 5 | 0 | 0.1875 | 99.28–100 | 100–100 |
| RacketSports | 15 | 5 | 0.1656 | 86.18–90.13 | 85.53–90.13 |
| UWaveGestureLibrary | 83 | 11 | 5.60e−14 | 89.69–92.50 | 93.12–93.75 |

Four rows pass 0.05 under the independent-pair assumption. Related
measurements from the same people or households can violate it. No
claims about a wider population of datasets, subject generalization,
causality or clinical performance follow. The eight deliberately chosen
cases include synthetic examples and small test sets. An independent
panel would be needed to assess a revised rule.

## What was held fixed

[Feature code](panel_features.py) implements the [protocol](PLAN.md).
The univariate baseline is the earlier FordA archive on increments.
For UEA the 420 total columns are interleaved across channels in the
original moment order. This reduces single-axis coverage. Realized
centered training ranks for Poly and the predicted swap matched on
every task. Equal column counts leave differences in computation,
precision, preprocessing and training geometry.

Position uses weighted cosine pooling. Excursion uses separate positive
and negative indicators and hinges at a training-derived threshold.
Envelope uses absolute Haar details, including aligned products between
scales. Orientation uses antisymmetric lagged products of centered axes.
Only the common polynomial core is guaranteed to survive a swap. These
are different acquisition designs. They do not test decoding an
unrecorded measurement from a fixed archive. The centering operation
uses each record's own mean, so centered levels can be recovered from
increments before pooling.

[Training code](run_panel.py) fits transforms on the training prefix.
It uses the same standardized ridge classifier and penalty grid in
every comparison. [MiniROCKET](https://arxiv.org/abs/2012.08791)
receives the original waveforms. We used the aeon multivariate transform
where applicable. The nominal 10,000 request gives 9,996 columns.
The frozen protocol uses a common training transform in the internal
penalty search. No official test labels enter fitting.

**Technical notes.** The downloaded UWaveGestureLibrary TS split
contains 120/320 records and Epilepsy has 206 time steps. These differ
from the current summary pages. We used the supplied files without
resplitting. Before inspecting test scores we fixed the identically
zero first moment of centered levels to zero in Level and LevelPoly.
This prevents the scaler from magnifying roundoff. Comparing prediction
digests with the initial execution confirmed that only these two
controls changed. Two final runs produced byte-identical JSON, including
all 144 model fits and ordered decision digests. No predictions, grids
or datasets were revised after reading the scores.

## Replay

From the TensorSig root, download the [eight pinned archives](sha256.txt)
from the [time series classification archive](https://www.timeseriesclassification.com/).
The loader verifies each zip before reading the train and test TS files.
The independent [feature checks](check_panel.py) test all added columns
on synthetic cases, original polynomial order, width, threshold ties,
translation by a constant, reversal and held-out row independence.

~~~sh
p=research/rich_representations/archive_panel
work=$(mktemp -d)
while read -r digest zip; do
    curl --fail --location --retry 2 "https://www.timeseriesclassification.com/aeon-toolkit/$zip" -o "$work/$zip"
done < "$p/sha256.txt"

run_archive_panel() {
    VECLIB_MAXIMUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMBA_NUM_THREADS=4 \
    uv run --no-project --python 3.12 --with aeon==1.7.0 --with numpy==2.5.5 \
        --with scikit-learn==1.9.1 --with numba==0.68.1 --with scipy==1.18.1 \
        python -B "$@"
}
run_archive_panel "$p/check_panel.py"
run_archive_panel "$p/run_panel.py" "$work" "$work/replay.json"
cmp "$p/results.json" "$work/replay.json"
python3 -B "$p/summarize.py"
uv run --no-project --python 3.14 --with matplotlib==3.11.2 --with numpy==2.5.4 python -B "$p/plot_panel.py"
~~~

[Summary checks](summarize.py) use the included results and independently
recompute the paired probabilities, Holm adjustment and model comparisons.
The [chart](plot_panel.py) uses the same file. Versions and fitted
penalties are in the JSON. Hardware and library differences can affect
floating-point results. Raw records are excluded from this repository.
