# Error-conditioned skill discovery

## Run
```sh
python -m pip install -r requirements.txt
python -u discover.py --data ~/Downloads/mn_real_corpus/montree_data --out runs/full
python verify.py runs/full/summary.json
```
Use a fresh output location. No Ollama, GPU or new dataset. Full experiment only (four genres × three seeds). Output checkpoint after every fold-seed; no automatic resume. Send runs/full/summary.json. No raw sentence text is in the summary, but original span IDs and derived labels are present; follow source dataset terms before public distribution.

## Research question
Can the agent discover reusable auxiliary linguistic classifiers by diagnosing its own grammatical-function mistakes, rather than being given the exact list of auxiliary skills? Does this produce better target performance than random proposals from the same family, and do the accepted skills transfer to phrase classification?

The search grammar is intentionally bounded: two-way auxiliary classifiers for membership in a pair of six existing POS categories. There are 15 possible groups; the groups are candidate **skill definitions**, not preassigned useful skills. The learned classifier consumes text features and predicts group membership; it is not a hand-coded linguistic rule or independently annotated new task. The data supplies the original POS and grammatical-function labels. The agent uses its own current predictions, not held-out test errors, to rank candidates. No LLM or open-ended ontology invention is involved. The outer genre is held out throughout selection. Within the other genres, source, role training, role proposal, role gate and phrase transfer training sentence roots are disjoint. Balanced samples:
- 384 POS source labels (64 per tag), shared for all source-aware arms.
- 96 grammatical-function training labels, 96 proposal labels and 96 gate labels.
- 96 phrase training labels; never used for proposal/ranking or gating.
- fixed 180 role and 120 phrase test spans per genre, reused across seeds. Test labels never used to propose or accept.

Start with a POS classifier and a role head using raw and pooled POS features. On the proposal split, compare mean estimated pair-membership probability in error and correct examples within each role; average absolute differences across roles with both groups. Propose the top three as new skill candidates. Train a separate binary classifier for each proposed grouping from the same 384 source POS annotations (no new annotation). Add its pooled predictions to the role head, train on the same 96 role labels, and measure gate balanced accuracy. Accept only the candidate with highest gate accuracy if it improves at least one percentage point. Exclude all attempted definitions in the next round; repeat once, using the new role head's errors. The accepted skill library is then reused by a separately fitted phrase head without phrase validation selection.

Arms:
- raw: raw feature head only, does not consume source POS labels.
- pos: previously learned full POS classifier, no skill discovery.
- error_guided: proposes error-associated groups, gate selects.
- random_guided: three uniform random remaining groups per round; same gate and candidate count.
- shuffled_source: same error-guided mechanism and source label counts, but derived binary training labels are shuffled for proposed auxiliary models; base POS model is meaningful and unshuffled. Selection trajectories can differ from error_guided, so this is a policy-level negative control, not a fixed-group matched ablation.

Primary comparisons: error_guided vs random_guided and pos, on held-out role balanced accuracy. Secondary: phrase transfer, shuffled auxiliary control, number and identity of accepted groups, and frequency of rejection. Raw baseline receives less effective supervision; source-aware arms share annotation pool, not equal compute. No claim of autonomous discovery of entirely new linguistic concepts, superiority, novelty or independent replications. Results remain valid even if no groups improve performance. Test spans are supplied rather than detected. Audit recomputes scores and reconstructs proposals and validation choices from recorded predictions; it does not rerun model fitting. Dataset: MonTree v3 (https://doi.org/10.17632/7xpzh9fv8f.3), obtained separately.
