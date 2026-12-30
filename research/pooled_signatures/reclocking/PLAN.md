# Learning after a change of clock

Exploratory plan recorded before fitting. The FordA split has been used
in [other work](../../forda/README.md). For the hydraulic data I checked
the label counts and groups before choosing the split. Neither study is
a blind replication or an industrial deployment.

1. Use one pressure sensor PS1 on UCI Hydraulic Systems and, separately,
   the single channel of FordA. Take first differences. Add two zero
   increments per end, with no jump in level, and average over every
   consecutive triple. Save the 20 distinct translated monomials of
   degrees one to four without labels. No windows cross a recording
   boundary. Check the clock maps against direct computations.
2. Use four separate hydraulic labels, keeping all cycles at each of
   the 144 joint condition settings together. Partition the settings
   into five random folds with seed 4319. Hold out each fold once,
   using the other four as inner validation folds in turn. Give each
   setting equal total weight in fitting, selection and scoring. This
   tests new combinations on the same rig. For FordA use the original
   split and five stratified validation folds within TRAIN as before.
3. Fit ridge on class indicators. Compare ordinary triple displacement
   powers, the fixed midpoint, a clock chosen from 0.1 through 0.9 by
   steps of 0.1, and all moments. Use the orthogonal projection onto
   each available subspace in the **same** symmetric tensor metric,
   with common training centering and one RMS per complete degree.
   Also try just the directions missing at midpoint. As a raw control
   use 20 successive bin means of pressure or 20 lag products on FordA
   levels. Choose the penalty by validation accuracy from powers of ten
   from 1 to 1e-12, favoring the midpoint then the larger penalty in ties.
4. At the selected clock remove the directions unavailable to the
   midpoint before projection. Evaluate with the same fitted head, then
   refit at the selected penalty. This separates dependence of a fitted
   score from the ability to relearn. Report paired gains and losses.
   Measure how well the midpoint can linearly predict a new filter's
   cubic moment, compared with exact replay. Use taps (1, -1/2, -1),
   a contrast on the 0.75 clock. Repeated overlapping triples are never
   independent examples. Keep all outcomes including failures.

Before fitting, a clarification on common scaling. Use the training
standard deviation of the **ordinary** displacement power in each degree,
available at every clock, so the baseline never needs the other clock
even for normalization. Use one total RMS for the raw control. For the
new cubic query fit a weighted least squares predictor with intercept
from all midpoint coordinates. Compare held-out RMSE against the training
mean error. Include results for the query without tuning against them.
