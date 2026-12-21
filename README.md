# Learning from Experience Beyond Textual Memory

**Structured skill acquisition in self-improving LLM agents for low-resource Mongolian NLP** — NLP with Deep Learning course project.

We compare external memory representations for a frozen Qwen3:4B agent on controlled transfer-event sentences and real MonTree syntactic constituents. The task assigns agent, recipient and theme to three supplied spans. The first study also predicts polarity and modality.

## Main results

| Method | Initial | Updated | Test size |
|---|---:|---:|---:|
| Episodic Qwen | 42.5% | 42.5% | 40 |
| Structured memory | 35.0% | 60.0% | 40 |
| Hybrid Qwen + structured memory | 42.5% | 62.5% | 40 |
| Combined structured memory (offline) | 50.0% | 73.125% | 160 |

![Hybrid comparison](figures/hybrid.png)

The no-memory Qwen baseline is 50% on the 40-item subset. The hybrid adds only one correct prediction over the updated standalone learner. The 160-item offline set includes the 40-item hybrid subset; these are not independent confirmations.

## Architecture

```mermaid
flowchart TD
  A[Labeled feedback] --> B[Incremental feature counts]
  C[Mongolian sentence and candidate spans] --> D[Constrained role assignment]
  B --> D
  D --> E[Proposal and score gap]
  C --> F[Frozen Qwen3:4B]
  E --> F
  F --> G[Semantic roles]
```

## Reproduce

Python 3.9+; no third-party Python dependencies for experiments or audit. From repository root:

```sh
python verify_results.py
```

This checks 548 recorded LLM-study arm outcomes (including structured-only controls) and recomputes 960 offline outcomes. It does not rerun model inference.

Live experiments require Ollama running locally and `qwen3:4b` installed. Run each from its own directory:

```sh
(cd mn_semantic_agent && python -u run.py --profile pilot --model qwen3:4b)
(cd mn_role_revision && python -u experiment.py --model qwen3:4b)
(cd mn_structured_agent && python offline.py)
(cd mn_structured_agent && python -u hybrid.py --model qwen3:4b --profile pilot)
```

The revision and hybrid packages intentionally use the original recorded feedback rather than automatically importing newly generated feedback. Each directory has a detailed protocol README and a mock pipeline test. Mock results are software checks only. The full hybrid profile is available but was not evaluated in the reported study.

## Repository layout

- `mn_semantic_agent/`: original semantic-frame pilot and dataset.
- `mn_role_revision/`: contrastive revision diagnostic and fixed prior note.
- `mn_structured_agent/`: offline learner, hybrid experiment, fixed feedback, dataset, memory states and offline results.
- `results/`: original uploaded JSON records for the three live studies.
- `figures/`: report figures.
- `report/`: final course report.
- `verify_results.py`: offline audit.

## Scope and limitations

This study combines controlled synthetic semantic parsing
experiments with real-corpus grammatical constituent
classification using the MonTree V3 Mongolian treebank.

The real-corpus experiments cover 32,096 extracted
constituents across four genres: literary, newspaper,
official, and scientific texts. Evaluation uses held-out
genres and feedback budgets of up to 384 labeled examples.

The synthetic experiments use generator-labeled sentences
without independent native-speaker annotation. The real
corpus uses existing linguistic annotations. Candidate
constituent boundaries are supplied; the task is not
unrestricted syntactic parsing.

Word-ending character features are coarse morphological
proxies. Feature design is manually specified, feedback
is externally supervised, and LLM weights remain frozen.
Self-improvement occurs through updates to external
structured memory.

The LLM experiments use Qwen3-4B. Laya is not part of
the final architecture. The high-budget hybrid evaluation
reuses the earlier balanced test subset and includes
cached model responses. No matched high-budget episodic
baseline was evaluated.

The findings demonstrate feedback-driven adaptation
within the evaluated settings, not unrestricted autonomous
learning or publication-level novelty.

Recorded results, available manifests, and verification
scripts are included. Complete raw model request logs
are unavailable for some experiments. The original
MonTree corpus is not redistributed.

The project source code is released under the [MIT License](LICENSE). Third-party datasets remain subject to their original license terms.

## Real-corpus extension (final release)

MonTree v3 ([dataset DOI](https://doi.org/10.17632/7xpzh9fv8f.3)): 6,099 annotated trees, 32,096 retained constituents, six syntactic functions. This is supplied-span classification, not semantic role labeling or full parsing. Four leave-one-genre-out folds, three offline seeds. Mean balanced accuracy of combined memory rises from 23.59% (6 labels) to 51.48% (384 labels).

![Real learning curve](figures/real_learning.png)

On the fixed balanced 120-item subset: Qwen 32/120; structured 384 labels 55/120; hybrid 384 labels 59/120. Episodic 24 labels 24/120; no matched high-budget episodic result. The final hybrid run reports 120 cache hits and zero fresh calls. The follow-up reuses the pilot subset and is exploratory.

![Genre comparison](figures/real_genres.png)

Download the original MonTree v3 archive separately and extract the four `.tbf` files into `mn_real_corpus/montree_data/`. The raw corpus is not redistributed. From the repository root:

```sh
python verify_real_results.py
cd mn_real_corpus
python -u corpus_v2.py --data montree_data --mode offline
python -u corpus_v2.py --data montree_data --mode pilot --model qwen3:4b
python -u real_high_budget.py --data montree_data --mode offline
python -u real_high_budget.py --data montree_data --mode pilot --model qwen3:4b
```

The high-budget script uses the archived reference evaluation by design. `results/real/` contains original uploaded summaries, predictions and manifests. The updated report is `report/Mongolian_Self_Improving_Agents_Final_v2.docx`. No fresh model inference is performed by the audit.
