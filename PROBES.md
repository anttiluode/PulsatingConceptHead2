# Separating scale, direction and subtotal transfer

These are exploratory follow-ups to the [first Arrow run](runs/arrow.md). The tests exercise synthetic arrays and a tiny random Qwen. Real scores require the local harvest and the pinned model.

~~~powershell
cd D:\anttiluode\PulsatingConceptHead2
git pull --ff-only
python3.13 norm_audit.py --harvest ..\PulsatingConceptHead\runs\harvest_ops.npz
python3.13 transplant.py
~~~

Both commands reuse the Head2 environment. Output goes to runs. The CPU and GPU jobs are independent. If GPU memory is tight, use `python3.13 transplant.py --batch 1`. A quick wiring check is `python3.13 transplant.py --n 4 --layers 14 21 27 --out runs/smoke`. Run the full sweep before interpreting peaks.

## 1. Does centering turn amplitude into an apparent direction?

Check runs/norms.md. The original L14 directional votes should reproduce 22, 1, 1, 0 and L21 should give 1, 18, 5, 0. Check the first shuffle in runs/norms.json against the old shuffled row. Small floating-point differences can occur. The archived results are preserved.

Each fold repeats the original whitening and lag 16 for 20 training and four test passages. The test subject, wording and generation seed are held out. Compare the following on exactly the same features.

- **original** subtracts the training mean, then normalizes each passage.
- **unit_first** applies Neon's correction. Give each passage unit norm before estimating or subtracting the mean, then normalize again.
- **cosine** skips centering the lag features and compares their normalized directions.
- **scale** discards directions and scores negative distance to each class mean norm divided by the pooled training mean norm.

The primary diagnostic is whether unit_first removes the L14/L21 vote collapse while preserving a positive match margin beyond 99 within-passage token shuffles. Label p uses 9,999 permutations of operation labels within held subjects. Tail uses the fraction of scrambled margins at least as large as the real margin with a plus-one correction. These answer different questions. Each fold shuffles independently. Treat both as descriptive checks on reused passages. The JSON also includes symmetric scores, the first shuffle, individual fold norms and all shuffled margins.

If the favored classes have low raw norms and the dominant votes vanish after normalization, scale is a plausible contributor. Other covariance geometry can still matter. A shuffled control can preserve information about token composition and variability. Even a surviving directional effect cannot by itself establish a functional circuit.

The descriptive profile uses all 96 generated passages. Norm is mean residual length. Variance is summed coordinate variance within a passage. Step is mean Euclidean displacement. Effective rank is the participation ratio of the detrended covariance eigenvalues. Entropy is next-token entropy. Digit and punctuation count token fractions with at least one such character. Unique is distinct decoded pieces divided by length. Reported profiles average passages equally. The final state is already model-normalized. Whitened lag norms and raw residual variance are distinct quantities.

## 2. Can a subtotal cross contexts?

### First run · invalid answer position

The [original data](https://github.com/anttiluode/PulsatingConceptHead2/blob/4bbaae5/runs/transplant.json) contain zero native digit winners across 80 clean receiver prompts and all 8,960 patched decisions. The original prompts ended at "=" or "is" before the usual space. The old format saved -1 for any non-digit, so the exact winning token is unknown. The reported 0/40 cannot establish arithmetic failure. Self-patches and last-block boundary patches reproduced the original digit logits exactly, and last-block answer patches reproduced the donor digit logits.

On the subtotal prompt, the highest scoring digit was the first operand in every clean receiver and donor. At the answer site, the donor's first operand won among digits in 0/40 cases at block 20, 36/40 at 21 and 40/40 at 22. At the closing parenthesis the recipient's first operand remained the preferred digit at every block. This concerns digit ranking under a vocabulary restriction. No subtotal transfer was established.

### Revised run

The default destination is now runs/transplant_v2. Use a fresh --out path on a repeat. Three worked examples specify the expected format, including a space immediately before the digit. Every digit boundary and the last closing parenthesis are checked. baseline.json includes the native winning token ID and text. baseline.md reports native accuracy on unpatched prompts. For each task the script skips the sweep unless at least half the pairs have correct native receiver, donor and literal hybrid responses together. This is a practical screening threshold selected after the failed first run. The paired transfer counts and clean eligibility now use full vocabulary predictions. Digit-only scores remain secondary diagnostics.

Consider a receiver **(3 + 1) + 3 = 7** and donor **(1 + 4) + 1 = 6**. At the closing parenthesis the donor has seen only (1 + 4). If its subtotal transfers, the receiver should produce **8**, absent from both query expressions. The donor's own final answer is 6. Changing just one receiver operand to the corresponding donor operand cannot yield 8.

The fixed set has 40 pairs, balanced between larger and smaller donor subtotals. Terms and targets repeat, so treat percentages as descriptive. Each block is patched in a separate forward pass on frozen Qwen3-1.7B. Within a pass, replace the entire residual at one aligned token after that block. No answers are supplied.

| Patch | Purpose |
|---|---|
| boundary | Donor state at the closing parenthesis, before the final operand is visible |
| same_sum | Same site, reversed receiver operands with unchanged subtotal |
| answer | Donor state at the last prompt position where all operands are visible |
| self | Identical recipient state as a wiring check |

The main contrast is boundary minus same_sum on hybrid-versus-original logit change for total prompts at zero-based block 14. Check paired hybrid wins and losses and the full layer sweep. Block 21 and other layers are exploratory. First inspect clean accuracy, self drift and the final block. There the boundary has no further route to affect the last position, while answer patching should copy donor logits. A collapsed clean baseline makes transfer hard to interpret.

runs/transplant.md separates all pairs from those where the receiver, donor and literal hybrid problem were all solved cleanly. The latter is a selected subset. Accuracy uses competition among ten digit tokens. Native hybrid checks the entire vocabulary. Delta measures change from the clean recipient in logit(hybrid) minus logit(original). For the subtotal prompt, donor and hybrid coincide by construction. The report includes both for consistency. runs/transplant.json preserves individual scores.

The subtotal prompt requests only the intermediate sum. runs/examples.md shows greedy format continuations for the first two pairs at blocks 14 and 21, using one patch during prefill. This tests explicit reporting of a subtotal. It does not measure explanation quality. A positive hybrid result could also arise from transferring both operands and computing later. Establishing an abstract subtotal or a specific L14-to-L21 pathway would require further interventions. A null result applies only to this site, format and patch.

Run `python3.13 -m unittest -v` for the CPU tests.
