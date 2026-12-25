# Adaptive learning controller — full class-project extension

Run:
```sh
python -m pip install -r requirements.txt
python -u run.py --data ~/Downloads/mn_real_corpus/montree_data --out runs/full
python verify.py runs/full/summary.json
```
Use original MonTree v3 four genres. No Ollama calls or GPU needed. Use a fresh output path. Full run only; no pilot stage. An ordinary data integrity preflight runs automatically. Runtime depends on CPU; many small classifier fits. Summary checkpoint after each completed genre; no automatic resume. Send summary.json after completion. No sentence text in summary; IDs and corpus label metadata are present, so follow dataset terms before public redistribution. MonTree source: https://doi.org/10.17632/7xpzh9fv8f.3. No raw corpus included.

## Question
Can a controller learn from its own earlier skill-acquisition decisions and allocate a fixed supervision budget better than fixed rules or non-contextual reward averages?

## Design
Same POS, phrase and grammatical-function span-classification skills as the V3 budget experiment. Three separate classifiers and shared prediction features; replay/refit after each acquisition. Four held-out genre folds. Within each other genre, randomly split sentence roots into historical and evaluation halves before fitting; no shared sentence roots between historical, evaluation and test. Four historical episodes per fold; four fixed random rollouts per historical episode, six actions each (96 observed transitions/fold). Historical episodes may reuse roots within their own half. No held-genre labels or tests used during historical learning. Three evaluation seeds per genre. 24 initial training labels per skill, then six actions of 24 labels each, exactly 216 training labels and 288 fixed validation labels per policy. Queue batches class-balanced by benchmark construction. Test evaluation is isolated from controller inputs; all policies receive the identical starting state and per-skill queue per evaluation seed.

Reward = change in mean balanced validation accuracy across three skills, after an actual allocation/refit. Ridge regression maps action and current state (counts, scores, entropy, prior reward history, remaining rounds) to anticipated reward. Historical_mean uses the same archive but only action-average reward. Frozen_context fits on the historical archive only; shuffled_context permutes historical rewards while preserving feature rows. Adaptive_context adds its own newly observed transitions to the historic training set with fixed weight 4, and refits the controller at each decision. No LLM used: the earlier V3 Qwen result remains a distinct experiment, not a direct same-split comparator. Baselines uniform, random, weakest, uncertainty, UCB. No policy sees test metrics, unpurchased labels, or counterfactual rewards. The summary includes queue gold only for auditing; never passed to the controller.

Primary outcome: final held-out balanced accuracy averaged equally across tasks and fold-seeds. Secondary: mean learning-curve accuracy across seven checkpoints, per-genre effects, allocation distribution. Compare adaptive_context vs uniform/random/UCB, frozen_context (online update effect), historical_mean (context effect) and shuffled_context vs frozen_context (historical reward signal effect). Report all results regardless of direction. No test-driven selection, tuning, or significance claim. Four genres and repeated test sets are not independent replicates.

Historical annotation cost is additional to the 216+288 evaluation labels, shared as a fixed archive (baseline rules do not use it). Output reports unique historical labels consumed per fold, including historical validation. Meta-episode rollouts reuse annotations rather than paying again. This is a comparison under a matched **evaluation** budget, not a claim of equal total supervision with memory-free rules. Models and policy can adapt, but skill definitions remain human-designed; no autonomous skill discovery. SGD convergence warnings may occur at the inherited iteration limit.

Audit replays decisions, checks disjoint split IDs and exact per-round budgets, recomputes metrics using stored predictions, and verifies historical/online reward records. This is not a fresh-training audit. Unit test: python -m unittest test_controller.
