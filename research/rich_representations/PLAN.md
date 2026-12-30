# FordA exploratory contrasts

The [initial ROCKET pilot](../pooled_signatures/reclocking/rocket.md) test
results are known. Hold the official split fixed for diagnosis. A fresh
multi-dataset assessment is still needed.

* Use 64, 256, 1024 and all 3601 training labels. Take nested stratified
  subsets for seeds 4319 through 4323. Run full training once. Use the
  pilot's column standardization and RidgeClassifierCV penalty grid on
  each training subset. All input scales, projections and fits use that
  subset alone. Report accuracy, paired changes and seed ranges.
* Compare equal spacings 1 to 32 through degree four, pair terms only
  (including powers), the same pair terms with half the triple shapes
  exchanged for unequal gaps (d,2d) and (2d,d) for d from 1 to 8, and
  the union. Exchange removes equal gaps 17 to 32 at the triple level.
* Restrict the original 420 directions to the Pascal code with the same
  standardized penalty. Also shrink its orthogonal complement by a
  factor of four in the features, i.e. 16 times the coefficient penalty.
  Compare to a different basis of the same 420-dimensional span using
  products of zero-anchored Hermite polynomials on increments, scaled by
  training RMS. Standardize these columns before ridge. Check the
  coordinate change separately. This choice tests a prior, without
  assuming Gaussian or independent increments.
* No test-set model selection, blended scores in this study, timing
  comparison or independent significance claim. The
  [reservoir comparison](reservoir.md) has a separate protocol.
