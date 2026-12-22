# Level 4 feasibility: reusable linguistic skills
Purpose: test if source skills learned from real annotations transfer to a new target task and if sequential composition beats parallel reuse. This is an offline feasibility study, not an autonomous agent or an LLM experiment. No new corpus or model download is needed.

Data: use the four original MonTree v3 .tbf files from https://doi.org/10.17632/7xpzh9fv8f.3 (the previously downloaded Mongolian treebank.zip). Raw data is not redistributed here. Parser adapted from our earlier project. Original 6099 trees, 5778 unique normalized roots after global deduplication, 32096 role spans. POS uses an explicit subset of 31 native preterminal tags (no role-tagged nodes); phrase type uses nine base phrase categories and strips functional suffixes. Conflicting labels per span excluded. Task is classification of supplied spans, not parsing or morphological segmentation.

## Run on Mac
Python 3.10+; use existing Python environment if numpy, scipy and scikit-learn are installed, or install with python -m pip install numpy scipy scikit-learn. Tested here with sklearn 1.8.0. Run:
```sh
python -u level4.py --data ~/Downloads/mn_real_corpus/montree_data --profile full
python verify.py runs/level4/summary.json
```
Pilot uses seed 71, full uses 71,72,73, same 480-item per-genre test sample. The full profile is an extension over additional feedback seeds, not an independent test corpus. No Ollama calls.

## Protocol
Four genre holdouts; all source learners and target feedback use only non-held genres. Globally deduplicate normalized sentences. Separate 256 roots each for POS and phrase source training; remaining roots supply target labels. Same target examples across methods; nested 24/96/384 balanced feedback labels; test is 80 spans per class per genre. Related spans can share roots within partitions. Raw baseline uses word, prefixes, suffixes, character n-grams, context and positions. All trainable components are hashed-feature SGD logistic classifiers with fixed settings. Source skills frozen after learning. Only predictions, never gold POS or phrase tags, are passed to target learners. Raw and all transfer arms use identical target labels and same target classifier. Source diagnostics evaluate held-out POS and phrase tasks using supplied spans; diagnostic balanced accuracy averages classes observed in the test. Some source/target fits reach the fixed iteration limit, reported by sklearn; this is a pilot not tuned optimization.

Arms: raw; POS reuse; phrase reuse; composed (POS also informs phrase classification); shuffled (same source root pools with source labels permuted); independent POS+phrase (both reused, phrase learns without POS). The latter is the important composition control. POS/phrase annotations have additional cost (recorded per fold); gains are in marginal target-task label efficiency, not proven total supervision savings. Predictions per arm and source/target IDs are retained in summary. No source or target model weights from the previous project. Shared corpus previously used for an earlier project; not independent external confirmation.

## Decision rule for full screen
Before viewing the additional seeds: proceed with transfer if mean gains over raw and shuffled are both at least 3 pp at either 24 or 96 target labels and positive in at least 3/4 genre averages at that budget. Prioritize sequential composition only if it beats independent POS+phrase reuse by at least 2 pp at one of those budgets and is positive in at least 3/4 genre averages. These are engineering screening thresholds, not significance tests. No agent construction if both fail; adapt based on the actual result. Freeze these tests before a new external evaluation. The archived full result includes the exploratory pilot seed.

Consolidated V3 result: ../results/level4/transfer_full.json (see root verification and limitations).
