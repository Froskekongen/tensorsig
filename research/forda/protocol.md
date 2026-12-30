# FordA pilot design

Written before fitting or inspecting predictions. This is an internal analysis
plan for a public benchmark. The dataset description and file formats were
already known. Keep all comparisons even if the coded representation loses.

**Question.** After discarding a recording, can we train and apply the same
linear predictor as on its pooled depth-eight Pascal tensor? Does that
representation improve accuracy over pooling ordinary scalar signatures?

Use [FordA](https://www.timeseriesclassification.com/description.php?Dataset=FordA),
the 3,601 TRAIN and 1,320 TEST rows of the published text files. One row is
one example. Take 499 first differences of its 500 samples. In each of the
497 overlapping triples reset the index to 0, 1, 2 and lift difference x at
index i to (x, i x). Average signatures through degree 8, dropping degree 0.
Store only the scalar period-four graph words. The period is immaterial with
one physical channel. Decode to an orthonormal basis of the full image
separately at each degree. Check against explicit full tensors, including
a direct difference-product check of the degree-two signed area.

**Prediction.** Least squares ridge on ±1 targets with a free intercept.
Center each feature and divide every degree block by the root mean squared
Euclidean norm of its centered training rows. Refit all scales inside each
fold. Minimize training mean squared error plus lambda times the squared
coefficient norm. Select lambda by highest pooled validation accuracy in
five stratified folds of TRAIN (NumPy default RNG seed 4319, shuffle each
class and distribute round-robin). Try powers of ten from −10 to 2 inclusive,
preferring larger lambda on ties. Refit on TRAIN and predict +1 at scores
at least zero. Report correct counts and accuracy on TEST, and discordant
correctness counts versus the full coded classifier. No test-based selection.

**Comparisons.** Same learner and tuning per representation. Include coded
prefixes through 2, 4 and 6, pooled scalar signatures of x, pooled
time-augmented signatures with increments (x, 1), and pooled monomials
x₀ᵃx₁ᵇx₂ᶜ/(a!b!c!) through degree 8. Also compare mean lag products at
lags 0–2 of differences, mean lag products at lags 0–127 of original
samples and squared magnitudes of the original real FFT excluding DC.
Treat each lag or spectrum vector as one block.

**Storage.** Compare the same fitted full-tensor classifier on decoded
binary64 graph words, binary32 graph words, and binary16 graph or
orthonormal coordinates. For binary16, normalize graph rows by the row
norm of the orthonormal basis and use a shared power-of-two peak scale per
series and degree as in the NATOPS experiment. Leave all other arithmetic
in binary64. Report score changes and decision flips. Separately train
from the decoded graph archive in binary64 and after binary16 storage,
using the same fitting procedure. Compare feature counts to the raw record
and the full signature, accounting for shared scales separately.
