# PulsatingConceptHead 2

Can a small controller learn when an internal intervention helps a frozen model answer a question? First check what information the intervention directions contain. Then give the controller credit for getting answers right.

This is a new experiment following [PulsatingConceptHead](https://github.com/anttiluode/PulsatingConceptHead/tree/734ff10a9bf1cab304838f7c8aa07dba749fc464). The Qwen loader and crossed prompt harvest come from that MIT-licensed revision. See the [first Qwen run and follow-up protocol](FOLLOWUP.md).

## New experiments · scale and subtotal transfer

[Run the normalization audit and transplant sweep](PROBES.md). The first reuses the saved harvest on CPU. The second patches Qwen one block at a time to see whether a donor subtotal can be combined with a different final operand. The original Arrow results remain available.

## Start with the existing harvest

In PowerShell, use the Python environment that already ran the original Qwen experiment.

~~~powershell
cd D:\anttiluode
git clone https://github.com/anttiluode/PulsatingConceptHead2.git
cd PulsatingConceptHead2
python3.13 controls.py --harvest ..\PulsatingConceptHead\runs\harvest_ops.npz
python3.13 buttons.py
~~~

If already cloned, enter your checkout and use git pull instead of cloning again. The controls need only NumPy. For a fresh install use a CUDA-enabled PyTorch environment and run the following from the new checkout. Regenerate the harvest only if the old file is missing.

~~~powershell
python3.13 -m pip install -r requirements.txt
python3.13 harvest_ops.py
python3.13 controls.py
python3.13 buttons.py
~~~

Read [controls.py](controls.py) and [buttons.py](buttons.py) for the exact protocol. Reports are local in **runs/controls.md** and **runs/buttons.md**. For a quick wiring check use the following. Lower the batch size if VRAM is tight. The default experiment scores 576 prompts under 91 interventions including clean, so the smoke run is much shorter.

~~~powershell
python3.13 buttons.py --n 4 --batch 2 --out runs/smoke
python3.13 -m unittest -v
~~~

## 1. Does order matter?

Fit three lag-16 features on generated positions from seed 0 at each of blocks 14 and 21. Center globally, whiten up to 128 principal components, diagonalize symmetric lagged covariance and compute unit covariance patterns for writing. Seed 1 contains new completions of the same prompts. It stays in order throughout evaluation.

- **Ordered** uses original position pairs.
- **Shuffle** randomly reorders training residuals within each passage, preserving its mean and token distribution. Refit 39 times with a fixed RNG. Use the first draw for the action bank to avoid selecting a favorable draw. Whitening is invariant to row permutation.
- **Passage** uses the first three PCs of training passage means. **Token** uses ordinary token PCs. Each serves as both reader and writer for its own baseline.
- **Random** supplies three norm-matched Gaussian writers for the button test.

Read the pooled lag correlation alongside the correlation after subtracting each test passage's mean. A large drop suggests that stable passage differences account for much of the pooled score. Compare the ordered centered value with the distribution from shuffled fits. This is a descriptive reference, not a significance test. Shuffling contextual residuals leaves any information already encoded in individual positions intact.

Writer overlap is the mean squared cosine of the three principal angles with the ordered writing subspace. One means the same span, even if axes change sign or rotate. Operation and subject η² are descriptive fractions of variance associated with each grouping. Labels never enter the fit. Per-axis measurements and shuffled scores are in controls.json. The two NPZ banks contain the readers, training mean, median training norm and writers.

## 2. Can the controller use the directions?

Each bank gets six signed buttons, three schedules per button and a no-op. A block-14 hook adds a vector of length 0.25 times the median training residual norm. Early pushes all real prompt positions except the last, late pushes just the final position, and both covers the entire prompt. These are fixed schedules chosen once per question. Early effects can reach the last position through later blocks. No generated reasoning or extra instructions are inserted.

A frozen Qwen3-1.7B scores four answer letters. The highest logit among the four wins. This measures constrained multiple-choice accuracy on arithmetic, table lookup and sequence order, with balanced answer locations. Training uses 128 questions per family, testing uses 64, with different wording and objects. Both splits share the underlying generators. Chance is 25%.

All banks share the same clean observations, three mean ordered feature readings and the top-two answer logit gap. For each training question we measure all actions. A ridge regressor learns each action's advantage over doing nothing. Reward equals correctness minus 0.02 times the fraction of prompt tokens edited. This charges intervention coverage, not compute. Qwen's weights stay frozen. At test time the policy selects from clean observations only. Full evaluation runs every alternative for comparison, so this is offline policy evaluation.

### Reading the results

1. Compare **learned** with **clean**, the best **fixed** training action and a permutation of the learned decisions across questions. Look at wins and losses and all three task families. The permutation preserves action counts, though spending may vary with prompt length.
2. Compare ordered with shuffle, passage, token and random under the same observations and budget rule. A gain shared by all banks weakens the case for temporal discovery.
3. **Oracle ceiling** uses test labels to choose per question. A large gap to clean only establishes that useful choices exist in hindsight. It says nothing about whether the controller can predict them.

A positive pilot warrants fresh question generators, seeds and paired uncertainty estimates. It cannot establish autonomous mode switching, operation transplantation, or general reasoning improvement. The test only chooses when to edit a fixed prompt. The earlier writing-mode classifier is absent from the reward.

The full action logits, prompts, truth, split index, features and costs are in trials.npz. Column zero is clean, followed by 18 actions per bank in saved order. policy.json saves fitted weights, normalization, choices and metrics. Repeated runs overwrite the output directory's matching files. Use --out to keep comparisons separate, and --bank to point buttons.py to a different L14.npz.
