# Cross-corpus skill transfer — feasibility pilot

Run in an environment with numpy, scipy and scikit-learn (existing project environment is fine).
No Ollama calls. No external dataset redistributed.

```sh
python fetch.py
python -u run.py --montree ~/Downloads/mn_real_corpus/montree_data --unimorph data/unimorph --sig-root data/sigmorphon --out runs/pilot
python verify.py runs/pilot/summary.json
```

Fetching needs internet; if GitHub API is unavailable, clone the two official repositories locally and pass their directories to the same arguments:
```sh
git clone --depth 1 https://github.com/unimorph/khk.git data/unimorph
git clone --depth 1 --filter=blob:none --sparse https://github.com/sigmorphon/2022SegmentationST.git data/sigmorphon
git -C data/sigmorphon sparse-checkout set data/surprise
```
If necessary, expand sparse checkout to data. If multiple word-training candidates are detected, give the exact official Mongolian word-level training file via --sig-train (do not use dev or test).
Download commits and raw file hashes are recorded. If using manual clones record commit IDs with git rev-parse HEAD. Use a fresh output directory. --audit-only checks available data and class budget without running target experiments.
Full profile repeats three seeds and two source budgets, only after pilot feasibility is confirmed. The full profile may stop if a class does not support its larger fixed budget; do not silently downsample.

## Experiment
Two externally supervised skills: six-way noun case classification learned from UniMorph (GEN/DAT/ACC/ABL/INS/COM; excludes NOM); binary simple/complex classification using explicit canonical morpheme delimiters in SIGMORPHON 2022 word training data. This is not full segmentation or inflection generation. Ambiguous words removed separately in each source; source resources may share lexical/transducer origins. Source training excludes exact casefolded NFC word overlap with entire held-out MonTree genre; related forms/lemmas can remain, and this is not a lemma-disjoint evaluation. All data source formats checked before execution. Source budget 384 labels per skill, balanced; full additionally 1536. Source models fitted on character features only, frozen and pooled over target spans and adjacent words by the prior Level 4 feature interface.
Held-out genre folds use the same supplied-span tasks (six POS classes, four phrase classes, six role classes), 24/96/384 nested class-balanced target labels, 30 test spans per class. Entire held genre excluded from supervised target training. Test set within each genre reused in each seed; no claim of independent replicates. Cross-task target training roots can overlap; each task is separately trained. Within a task all arms have same target examples and same classifier hyperparameters. Five arms: raw character+position, raw+case, raw+complexity, raw+both, raw+both with shuffled source labels (matched feature dimensions and source examples). Raw has fewer external labels; shuffled controls supervision content but not equal human annotation cost vs raw. Primary contrast both versus shuffled_both at 96 target labels, mean over three tasks/four genres. Secondary both versus raw/case/segment across target learning curves. Report every result including negative transfer. No test-score-based arm selection. Source skills are acquired from labeled data rather than autonomously discovered; no LLM reasoning or persistent versioning claimed for this experiment.

## Sources
- MonTree v3: https://doi.org/10.17632/7xpzh9fv8f.3
- UniMorph Khalkha: https://github.com/unimorph/khk (repository lists CC BY-SA 3.0)
- SIGMORPHON 2022: https://github.com/sigmorphon/2022SegmentationST (repository lists CC BY-SA 3.0); task paper https://aclanthology.org/2022.sigmorphon-1.11/
Keep external dataset licenses separate from software. The dataset formats are based on published examples; the live files were not downloadable in the authoring sandbox. Local test covered parser fixtures and real MonTree splits/feature interface, not end-to-end real source training. No fake experimental result included. Send audit.json and summary.json (and data/provenance.json if fetch used).

Consolidated V3: fetch.py now pins the two commit IDs in ../results/cross_corpus/provenance.json. Compare downloaded hashes against ../results/cross_corpus/audit.json. Recorded pilot and full results reside in that results directory.
