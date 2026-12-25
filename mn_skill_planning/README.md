# Long-term skill acquisition planning

## Run
```sh
python -m pip install -r requirements.txt
python -u planning.py --data ~/Downloads/mn_real_corpus/montree_data --history ~/Downloads/mn_adaptive_controller/runs/full/summary.json --out runs/full
python verify_planning.py runs/full/summary.json --history ~/Downloads/mn_adaptive_controller/runs/full/summary.json
```
If the prior result lives elsewhere, change --history. This uses the completed adaptive-controller summary (not the V3 report). No GPU, Ollama, new data or historical retraining. Full experiment only. New output directory required. Writes a checkpoint after each genre; no automatic resume. Send runs/full/summary.json. Unit tests: python -m unittest test_planning.

## Question
Does estimating the cumulative return of future skill acquisitions improve limited-budget learning compared with estimating only the next action's return?

Four held-out genres and three evaluation seeds per genre; same three skills, same fixed class-balanced queues and same historical/adaptation/test partitions as the preceding experiment. Each initial skill gets 24 labels; six additional batches of 24 labels produce 216 training labels in total, plus fixed 288 validation labels. Historical data is additional supervision, shared by archive-using methods; its unique annotated item count is retained per genre. The previous historical archive is validated against the actual corpus manifest and partitions. Deduplicate observed state configurations within each historical episode. No prior evaluation result used to fit the response surface. This is a follow-up on the same benchmark/test set, not independent replication.

The learned response surface predicts cumulative validation improvement from initial skill accuracy and allocation counts; ridge regression contains per-task linear, squared, context interactions, and cross-task allocation interaction terms. Refit on historical states and newly observed real states (online weight 4). No intercept: initial allocation is anchored at zero gain. Planning enumerates all feasible terminal allocations of remaining labels (28 at round zero); it chooses the predicted best target, takes one action toward that target with highest predicted immediate score, retrains, observes reward and replans. All predictions used for decisions are learned forecasts, not evaluation of unpurchased batches. Actual skill classifiers refit on the purchased labels and share predicted linguistic features, same as previous experiment. With this environment final outcomes are deterministic functions of counts, not order: this tests planning label allocation, not order-dependent learning or autonomous skill discovery.

Arms:
- uniform, random, UCB and adaptive_context: exact previous decision algorithms, rerun with same data and seeds.
- greedy_surface: same online response model, horizon one (primary matched baseline).
- plan_adaptive: remaining-budget planning, learns from real online outcomes.
- plan_additive: same but removes cross-task count interactions.
- plan_frozen: no online update to the surface.
- plan_shuffled: historical response targets permuted, online observations left intact.
- plan_supported: adaptive planner restricted to terminal allocations observed in historical episodes (reduces unsupported extrapolation).

After ALL realistic controllers complete each fold-seed, benchmark separately evaluates all 28 terminal allocations. oracle_dev chooses highest final validation score using full retrospective knowledge of the evaluation allocation grid; oracle_test chooses highest final test score. Both are hindsight diagnostics, cost extra supervision and compute, and are NOT eligible controllers. Oracle_test supplies a strict upper bound for final accuracy within this finite budget/grid, oracle_dev gives a validation-informed reference but not a test upper bound. Their test predictions never enter a decision. No comparisons to a true interactive agent or to LLM inference. Computational costs not matched.

Primary comparison: plan_adaptive vs greedy_surface final held-out balanced accuracy (equal weight across tasks and fold-seeds); secondary plan_supported, UCB and other ablations, mean learning curve including initial state, oracle gap. Do not select models using held-out results or interpret repeated cases as independent. Historical random rollouts sparsely cover the allocation space; unconstrained extrapolation may be inaccurate. Stronger final accuracy is not guaranteed.

Audit checks source summary hash and archive equality, exact data split equality, all recorded scores, step budgets, decisions/plans and offline terminal enumeration. It does not rerun training. The included run.py, budget.py, level4.py and parser are inherited from the prior package. No raw corpus included.
