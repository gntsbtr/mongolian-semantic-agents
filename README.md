# Self-improving agents for low-resource Mongolian NLP

**Structured skill acquisition, transfer, continual learning and learning control**  
Consolidated research milestone (V3, 22 December 2026).

This project studies when supervised experience improves a bounded agent. The agent stores learned statistical linguistic skills, reuses their predictions, and in the local prototype manages immutable versions and dependencies. Frozen Qwen3:4B is used in some earlier semantic studies and as an optional controller; it is not the linguistic predictor in the Level 4 or cross-corpus offline benchmarks. The project is not a demonstration of autonomous skill invention or LLM weight updates.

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

Each row is a distinct experiment, not a single leaderboard. Source annotations and validation overhead differ. The early synthetic rows use exact-match accuracy; the later real-data rows use balanced accuracy. See [consolidated technical report](report/Consolidated_Report.md) for all major configurations and qualifications.

![Cross-corpus transfer results](figures/cross_corpus_v3.png)

## Quick verification

From the root using Python 3.10+:

```sh
python verify_all.py
```

This runs the original V2 audits and checks 1,074,624 additional Level 4/cross-resource prediction entries (including deliberately repeated snapshots). These are not independent samples. No fresh inference or training occurs. The allocation summary is checked without a raw controller log, and the agent demo summary and requests are checked without a saved model store. The original store verifier remains available for a newly executed demo.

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

Recommended reproduction of the newest result:

```sh
cd mn_cross_corpus
python fetch.py
python -u run.py --montree ~/Downloads/mn_real_corpus/montree_data --unimorph data/unimorph --sig-root data/sigmorphon --profile full --out runs/full
python verify.py runs/full/summary.json
```

Use a fresh output path. Official source commits and hashes are in `results/cross_corpus/provenance.json` and `audit.json`. The consolidated fetch.py pins the recorded commits; compare downloaded SHA-256 hashes with audit.json. Older V2 report is retained as historical context, not the current result summary.

## Datasets

- [MonTree V3](https://doi.org/10.17632/7xpzh9fv8f.3): 6,099 trees before normalized deduplication, 5,778 unique roots and 32,096 retained role spans.
- [UniMorph Khalkha](https://github.com/unimorph/khk): 12,347 eligible unambiguous noun-case word forms.
- [SIGMORPHON 2022](https://github.com/sigmorphon/2022SegmentationST): 15,171 eligible word-level training forms; simple/complex canonical morphology classification, not full segmentation. [Shared task paper](https://aclanthology.org/2022.sigmorphon-1.11/).

The external resources are downloaded separately; no raw external dataset is included. UniMorph and SIGMORPHON share 9,862 eligible word forms and related lexical/transducer origins. Code is MIT-licensed; external datasets retain their respective terms (UniMorph/SIGMORPHON repositories list CC BY-SA 3.0). Recorded results include derived labels, IDs and predictions; consult original data terms before redistribution or reuse.

## Scope and limitations

This is a research prototype and a series of controlled experiments, not one benchmark or a finished autonomous general agent. Early synthetic sentences are generator-labeled; later real experiments use annotated treebank spans and external morphological annotations. Supplied-span classification is not parsing. Features and update operators are manually designed; feedback is externally supervised. The later statistical experiments use fixed hashed character/context features with SGD classifiers; no deep model training is claimed. Laya is not used in these Mongolian experiments. All genre tests reuse one MonTree corpus; experimental seeds reuse test cases, so no statistical significance or independent replication is claimed. Shuffled-label controls match source budgets, but raw baselines have less total supervision. Some source/target fits reached their fixed iteration limit. Cross-corpus source exclusion prevents exact word overlap with held-out MonTree genres, not related lemmas. Qwen controller evidence is limited to one model and a small number of decisions. No new literature novelty claim is established. Negative results are retained. See the report for the evidence boundaries and next steps.
