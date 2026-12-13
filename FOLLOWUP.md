# Did the controller adapt to individual questions?

Results from [197646a](https://github.com/anttiluode/PulsatingConceptHead2/tree/197646a/runs). These are exploratory analyses of the same prompts.

The [button run](runs/buttons.md) gave 121/192 clean and 123/192 with the learned ordered policy. Randomly reassigning the ordered policy's decisions once gave 126. Ordinary token PCA was the best observed learned bank at 129/192, with 11 fixes and 3 regressions (two-sided paired sign test p = 0.057 before accounting for five banks). The lookup task started at 64/64. A random bank's hindsight ceiling also exceeded the ordered bank's ceiling. Maximizing over 19 choices using the answer is a weak test of meaningful control.

The [routing audit](runs/routing.md) reconstructs the family sequence from buttons.problems and reads the saved choices. The token policy made just one exception to a three-rule description. Its most frequent action for each family would therefore score within one item of its actual total. This describes what it did. We still need to learn the family rule on training examples only and evaluate it on held-out examples. None of the five learned policies abstained, despite an explicit leave-alone option. Editing the final prompt position costs only a fraction of a full edit.

## Two CPU follow-ups

From this repository after git pull, with the original local files still in place:

~~~powershell
python3.13 routing.py
python3.13 arrow.py --harvest ..\PulsatingConceptHead\runs\harvest_ops.npz
~~~

- routing.py recomputes runs/routing.md from policy.json. When the matching runs/trials.npz is present locally it also compares against one best training action per known family and permutes actions **within** families. A global shuffle destroys both family and individual information. With only one exception the token policy has very little power to show individual adaptation.
- arrow.py writes runs/arrow.md and runs/arrow.json. These scripts do not invoke Qwen. The raw arrays are git-ignored. Keep them local. Tests use synthetic data.

## Which part of time survived?

In [controls.json](runs/controls.json) the ordered three-axis mean correlation after removing each evaluation passage mean was 0.222 at L14 and 0.182 at L21. The highest of 39 shuffled fits was 0.174 and 0.127 respectively. The table's shuffle row and writer overlap use the **first** shuffled fit only. The test passages are second generations of the same openings. A structured trajectory, positional drift or language regularity could all contribute. The three intervention directions span nearly the same space after shuffling, so it remains unclear whether temporal order improves steering.

### Can directional lag patterns identify operations?

The original fit used the symmetric part of lagged covariance. Reversing the stored states within a passage transposes that covariance. Its symmetric part stays the same and its skew part changes sign. This identity is a unit test. The empirical question is whether signed patterns match across subjects and wordings.

Primary exploratory measure fixed before running this follow-up on Qwen arrays: **L14, arrow, lag 16, mean match margin**. Use only generated states. Subtract each passage's mean and linear trend. Fit whitening in up to 64 principal components on template A, seed 0 of five subjects. For each held-out subject use template B, seed 1. Rotate through the six subjects. Each test passage is scored once. This offline analysis uses the whole passage, with no causal online interpretation.

For each passage compute C as the average outer product of states 16 tokens apart. Compare four features:

- arrow uses (C − Cᵀ)/2.
- symmetric uses (C + Cᵀ)/2.
- slow_plane projects the skew matrix into three slow directions fitted anew within each fold on detrended data. These differ from the original full-corpus axes.
- shuffled uses skew after one independent token-order shuffle per passage, as a diagnostic.

Center each flattened feature by its training mean, normalize, and build four unit prototypes from the corresponding training operations. The margin is cosine similarity to the matching prototype minus mean similarity to the three rivals. Accuracy uses the largest similarity. Permute the four held-out labels independently within each subject 9,999 times, keeping trained predictions fixed. The one-sided permutation p assumes interchangeable assignments under the null. Other rows and L21 are exploratory comparisons. All subjects appeared in earlier work.

A positive result means directional associations generalize across these prompts. It does not establish a causal mechanism or an advantage over symmetric features. Prompt structure, vocabulary, syntax and task-specific generation habits could still produce a match. If only symmetric structure transfers, there is little reason here to build a direction-sensitive controller.
