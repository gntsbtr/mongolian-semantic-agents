# Self-improving agents for low-resource Mongolian NLP

**Structured skill acquisition, transfer, continual learning and learning control**  
Consolidated research milestone (V5, 25 December 2026).

This project studies when supervised experience improves a bounded agent. The agent stores learned statistical linguistic skills, reuses their predictions, and in the local prototype manages immutable versions and dependencies. Frozen Qwen3:4B is used in some earlier semantic studies and as an optional controller; it is not the linguistic predictor in the Level 4 or cross-corpus offline benchmarks. The V4 extensions learn allocation policies from historical validation feedback and compare greedy and remaining-budget planning. V5 investigates bounded error-driven discovery of auxiliary POS abstractions and transfer to phrase classification. The project is not a demonstration of unrestricted autonomous skill invention or LLM weight updates.

## Main findings

| Experiment and evaluation configuration | Comparison | Balanced accuracy or exact match |
|---|---|---|
| Synthetic role assignment, 40 examples | Qwen episodic before → after | 42.50% → 42.50% |
| Same 40 examples | Structured before → after | 35.00% → 60.00% |
| Early real MonTree, 120 examples | Qwen / structured / hybrid at high budget | 26.67% / 45.83% / 49.17% |
| MonTree role transfer, 96 target labels | Raw / independent POS+phrase reuse | 38.16% / 43.04% |
| MonTree skill selection, 16 labels/class, three tasks | Fixed both / validation-selected | 53.50% / 52.07% |
| MonTree continual learning, stage 3, 16 labels/class | Independent / reuse / shuffled-source reuse | 49.63% / 51.95% / 50.91% |
| Budget allocation, same 216 training + 288 validation labels | Random / Qwen | 53.24% / 46.55% |
| Cross-resource transfer, 384 labels per source skill, 96 target labels | Raw / both / shuffled-source control | 51.77% / 54.35% / 51.94% |
| MonTree adaptive control, 12 fold-seeds | UCB / adaptive contextual | 49.99% / 48.74% |
| MonTree planning, same evaluation splits | Greedy surface / adaptive planner / test oracle | 50.37% / 49.42% / 52.21% |
| MonTree bounded discovery, 12 fold-seeds | POS / error-guided (role) | 38.15% / 38.33% |
| MonTree bounded discovery, phrase transfer | POS / error-guided (phrase) | 62.50% / 63.13% |

Each row is a distinct experiment, not a single leaderboard. Source annotations and validation overhead differ. The early synthetic rows use exact-match accuracy; the later real-data rows use balanced accuracy. See [consolidated technical report](report/Consolidated_Report.md) for all major configurations and qualifications.

![Cross-corpus transfer results](figures/cross_corpus_v3.png)

![Learning control results](figures/learning_control_v4.png)

## Quick verification

From the root using Python 3.12 recommended:

```sh
python -m pip install -r requirements-audit.txt
python verify_all.py
```

This runs the original V2 audits and checks 1,074,624 Level 4/cross-resource prediction entries plus 1,612,800 V4 learning-control prediction entries and 52,560 V5 discovery prediction entries (2,739,984 in total, excluding earlier V2 entries and including deliberately repeated snapshots). These are not independent samples. No fresh linguistic inference or training occurs; V4 audits replay controller decisions by refitting small reward models to recorded observations. The allocation summary is checked without a raw controller log, and the agent demo summary and requests are checked without a saved model store. The original store verifier remains available for a newly executed demo.

## Experiments and reproduction

Each original runner and its detailed protocol remain in its own directory. Run from that directory. Use `python -m pip install -r requirements.txt` from root for the offline statistical benchmarks. Local Ollama/Qwen is required only for live LLM experiments.

| Directory | Purpose | Archived result |
|---|---|---|
| `mn_semantic_agent`, `mn_role_revision`, `mn_structured_agent` | Synthetic memory, revision and hybrid experiments | `results/semantic`, `results/revision`, `results/hybrid` |
| `mn_real_corpus` | Early MonTree real-data learning | `results/real` |
| `mn_level4` | Within-corpus transfer and composition | `results/level4/transfer_full.json` |
| `mn_level4_controller` | Validation-based selection | `results/level4/selection_full.json` |
| `mn_level4_continual` | Continual reuse, dependency updates | `results/level4/continual_full.json` |
| `mn_level4_agent` | Persistent bounded agent, rules vs Qwen | `results/level4/agent_*.json` |
| `mn_level4_budget` | Annotation-budget allocation | `results/level4/budget_live.json` |
| `mn_cross_corpus` | Morphological skill transfer across resources | `results/cross_corpus/full.json` |
| `mn_adaptive_controller` | Historical and online learning of immediate label-allocation rewards | `results/learning_control/adaptive_full.json.gz` |
| `mn_skill_planning` | Learned cumulative response surface, planning, ablations and terminal oracles | `results/learning_control/planning_full.json.gz` |
| `mn_skill_discovery` | Error-driven search for reusable auxiliary linguistic classifiers | `results/learning_control/discovery_full.json.gz` |

Reproduction of the cross-resource result:

```sh
cd mn_cross_corpus
python fetch.py
python -u run.py --montree ~/Downloads/mn_real_corpus/montree_data --unimorph data/unimorph --sig-root data/sigmorphon --profile full --out runs/full
python verify.py runs/full/summary.json
```

Use a fresh output path. Official source commits and hashes are in `results/cross_corpus/provenance.json` and `audit.json`. The consolidated fetch.py pins the recorded commits; compare downloaded SHA-256 hashes with audit.json. Older V2/V3 Word reports are retained as historical context; the Markdown consolidated report is the current report.

Reproduce V4 from the original MonTree data (no Ollama or GPU):

```sh
python mn_adaptive_controller/run.py --data ~/Downloads/mn_real_corpus/montree_data --out runs/adaptive_v4
python mn_skill_planning/planning.py --data ~/Downloads/mn_real_corpus/montree_data --history runs/adaptive_v4/summary.json --out runs/planning_v4
```

The planning run can also reuse the archived historical summary; see [recorded evidence](results/learning_control/README.md). The learned greedy controller outperforms the full-horizon adaptive planner by 0.95 percentage points. The hindsight test oracle exceeds the best realistic controller by 1.84 points; the hindsight validation oracle reaches 49.30% on test. Planning does not establish improved long-term performance. All evaluation policies pay 216 training and 288 validation labels; archive-based methods consume additional historical supervision. No claim of equal lifetime annotation cost.

Reproduce V5 bounded discovery:

```sh
python mn_skill_discovery/discover.py --data ~/Downloads/mn_real_corpus/montree_data --out runs/discovery_v5
python mn_skill_discovery/verify.py runs/discovery_v5/summary.json
```

Error-guided discovery selects an average of 1.58 new classifiers per fold-seed. Role accuracy increases from 38.15% to 38.33%, but random discovery (39.21%) and shuffled auxiliary training (40.00%) are stronger on role. Phrase transfer rises from 62.50% to 63.13%. The experiment demonstrates bounded skill proposal and validation, not superiority of error-guided discovery.

## Datasets

- [MonTree V3](https://doi.org/10.17632/7xpzh9fv8f.3): 6,099 trees before normalized deduplication, 5,778 unique roots and 32,096 retained role spans.
- [UniMorph Khalkha](https://github.com/unimorph/khk): 12,347 eligible unambiguous noun-case word forms.
- [SIGMORPHON 2022](https://github.com/sigmorphon/2022SegmentationST): 15,171 eligible word-level training forms; simple/complex canonical morphology classification, not full segmentation. [Shared task paper](https://aclanthology.org/2022.sigmorphon-1.11/).

The external resources are downloaded separately; no raw external dataset is included. UniMorph and SIGMORPHON share 9,862 eligible word forms and related lexical/transducer origins. Code is MIT-licensed; external datasets retain their respective terms (UniMorph/SIGMORPHON repositories list CC BY-SA 3.0). Recorded results include derived labels, IDs and predictions; consult original data terms before redistribution or reuse.

## Scope and limitations

This is a research prototype and a series of controlled experiments, not one benchmark or a finished autonomous general agent. Early synthetic sentences are generator-labeled; later real experiments use annotated treebank spans and external morphological annotations. Supplied-span classification is not parsing. Features and update operators are manually designed; feedback is externally supervised. The later statistical experiments use fixed hashed character/context features with SGD classifiers; no deep model training is claimed. Laya is not used in these Mongolian experiments. All genre tests reuse one MonTree corpus; experimental seeds reuse test cases, so no statistical significance or independent replication is claimed. Shuffled-label controls match source budgets, but raw baselines have less total supervision. Some source/target fits reached their fixed iteration limit. Cross-corpus source exclusion prevents exact word overlap with held-out MonTree genres, not related lemmas. Qwen controller evidence is limited to one model and a small number of decisions. The V4 policy learns from externally supplied outcomes. V5 proposes new binary classifier definitions within a predefined family of POS-pair membership tasks; no independent linguistic concept invention is demonstrated. Final allocation uniquely determines the refitted models in the planning experiment; acquisition sequence effects are not tested. No new literature novelty claim is established. Negative results are retained. See the report for the evidence boundaries and next steps.
