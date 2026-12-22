# Self-Improving Agents for Low-Resource Mongolian NLP

Structured skill acquisition, cross-resource transfer, continual learning and learning control

Consolidated technical report — 22 December 2026

## Abstract

This study asks how supervised experience should be represented, reused and controlled in a bounded self-improving agent. We combine controlled Mongolian semantic-role experiments with supplied-span linguistic classification using real annotations from MonTree V3, UniMorph Khalkha and SIGMORPHON 2022. A common design distinguishes frozen learned source skills from downstream task heads and evaluates their transfer under genre holdouts. On the cross-resource primary configuration (384 source labels per skill and 96 target labels), combined morphological skills obtain 54.35% mean balanced accuracy, compared with 51.77% for raw features and 51.94% for shuffled-source labels. Transfer is positive on average in all four genres. Within-corpus continual reuse produces 51.95% at stage three versus 49.63% for independent skills at 16 labels per class. Revising upstream knowledge can cause downstream regressions; immutable versions permit retention but do not guarantee that migration improves all dependent tasks. Qwen3:4B does not outperform deterministic learning operations in one bounded demo and underperforms every allocation baseline in a four-genre pilot. The work supports externally supervised skill reuse, not autonomous discovery, statistical significance or publication novelty.

## 1. Research questions and system design

RQ1 — Representation: does a learned, structured memory extract more useful knowledge from labeled feedback than storing textual episodes alone? RQ2 — Transfer: can separately acquired linguistic skills improve subsequent tasks and generalize to a held-out text genre? RQ3 — Accumulation and revision: can prior skills assist later tasks, and what happens to dependent skills when an upstream skill changes? RQ4 — Control: does adaptive or LLM-based selection improve on simple predetermined learning policies?

The project has three experimental layers. The first uses frozen Qwen and count-based structured role memory on generator-labeled examples and early real treebank spans. The second uses hashed word, character n-gram, prefix, suffix, position and context features to learn statistical classifiers. The third is a local versioned agent prototype whose permitted operations are acquisition, revision and migration. Qwen can choose operations, but a verifier, not the LLM, determines acceptance. Actual linguistic predictions in this prototype are statistical models. The offline transfer and allocation studies isolate particular mechanisms; they are not a single integrated deployment of all components. No model weights in Qwen are updated.

For raw input x and learned skill probabilities p₁(x), p₂(x), a downstream head receives the concatenated representation [x, p₁(x), p₂(x)]. Word-level predictions are pooled at span boundaries, over the span and over adjacent tokens. Phrase- and role-level classifiers use the provided span. Shuffled-label controls train the same source estimator on permuted labels; this controls for the presence and dimensions of the additional feature block, though not every difference in calibration. Replay refits a downstream head on retained past labeled examples; pinning retains the old immutable dependency. Both incur costs beyond merely choosing an operation.

## 2. Data and evaluation protocol

| Resource | Usable data | Role in evaluation |
|---|---:|---|
| MonTree V3 [1] | 5,778 unique trees; 32,096 role spans | POS, phrase and grammatical functions |
| UniMorph Khalkha [2] | 12,347 unique eligible forms | Six noun-case classes |
| SIGMORPHON 2022 [3] | 15,171 eligible training forms | Binary morphological complexity |

MonTree contains 6,099 original trees in the four Cyrillic genres: literary, newspaper, official and scientific. Normalized duplicate sentences are removed globally. MonTree tasks use supplied spans and selected native tag classes, not complete parsing. Early semantic transfer-event sentences instead use generator labels for agent, recipient and theme; no independent native annotation is claimed. In the later rotation and cross-resource benchmarks the fixed subsets contain six POS classes, four phrase classes and six syntactic role classes. Metric: balanced accuracy, the unweighted mean of per-class recalls. The balanced test samples make it equal to item-level accuracy in these main evaluations.

All four genre holdouts keep the held-out genre outside supervised target training; the within-corpus transfer, selection and continual protocols also partition source, acquisition and revision roots as appropriate. Each experiment fixes target label budgets and uses the same target cases across arms. Full profiles use three feedback seeds but share test items: the repeated predictions are not independent. Cross-resource budgets are 384 or 1,536 labels per morphological skill, with 24, 96 or 384 target labels per task. UniMorph and SIGMORPHON annotations can overlap by lexical origin (9,862 eligible word forms overlap). Exact NFC-casefolded held-out genre word forms are excluded from both external source training pools. This does not ensure lemma-disjointness. The complexity task predicts simple versus multiple canonical morphemes; it does not predict individual segmentation boundaries. The sources are externally annotated or partly transducer-generated, not all independently human-labeled.

## 3. Experience representation and real-data acquisition

| Experiment | Baseline or initial | Updated |
|---|---:|---:|
| Synthetic episodic Qwen, 40 samples | 42.50% | 42.50% |
| Synthetic structured memory, 40 samples | 35.00% | 60.00% |
| Synthetic hybrid, 40 samples | 42.50% | 62.50% |
| Synthetic offline combined memory, 160 samples | 50.00% | 73.13% |
| MonTree offline memory, 6 to 384 labels | 23.59% | 51.48% |

Initial and updated values in the first four rows are exact-match outcomes rather than balanced recall. The 40-example subset is included in the 160-example set; do not count them as independent. No-memory frozen Qwen achieves 50% on the 40-item subset. The synthetic hybrid adds one correct prediction over its standalone updated structured learner.

The earlier real-corpus extension evaluates a fixed balanced 120-item subset: Qwen 32/120 (26.67%), structured high-budget 55/120 (45.83%), and hybrid high-budget 59/120 (49.17%). Episodic memory with 24 labels achieves 24/120; no matched high-budget episodic arm exists. The final hybrid response results were cache hits rather than new calls. These observations motivate structured acquisition but do not isolate equal-budget episodic versus structured learning on real data.

## 4. Within-corpus transfer and selection

| Target role labels | Raw | POS reuse | Phrase reuse | Sequential | Parallel | Shuffled |
|---|---:|---:|---:|---:|---:|---:|
| 24 | 26.94 | 28.61 | 27.74 | 30.64 | 30.16 | 27.24 |
| 96 | 38.16 | 42.33 | 39.51 | 42.55 | 43.04 | 38.39 |
| 384 | 48.21 | 51.75 | 49.22 | 53.07 | 53.00 | 48.70 |

Table entries are percentages, mean balanced accuracy over 12 fold-seeds. Each source model uses a separate 256-root training pool, so source annotations add cost beyond target labels. Sequential POS-to-phrase-to-role composition beats the raw baseline, but its differences versus parallel reuse are +0.49, −0.49 and +0.07 percentage points: no clear hierarchical advantage. The experiment separates representation transfer from recursive composition.

| Target labels/class | Raw | Fixed both | Validation-selected | Test oracle |
|---|---:|---:|---:|---:|
| 4 | 37.88 | 41.51 | 40.66 | 42.48 |
| 16 | 50.46 | 53.50 | 52.07 | 54.51 |
| 64 | 59.94 | 63.54 | 62.19 | 64.73 |

The selection study rotates POS, phrase and role as target, with the other two skills frozen (36 task-fold-seeds). A candidate replaces raw only when validation improves by at least 2 points; the test oracle is retrospective. Fixed reuse of both skills exceeds validation-selected reuse at all three budgets despite the selector's 16 extra validation labels per class. This is evidence against this particular gate, not against all adaptive selection.

## 5. Continual skill reuse and revision

| Labels/class | Independent stage 3 | Reuse stage 3 | Shuffled stage 3 |
|---|---:|---:|---:|
| 4 | 39.59 | 39.67 | 39.38 |
| 16 | 49.63 | 51.95 | 50.91 |
| 64 | 61.67 | 63.42 | 61.87 |

The continual protocol traverses all six task orders, four held genres, three seeds and three budgets (216 order-fold-seed-budget combinations). Later heads receive prior frozen skill predictions; future skills are unavailable. All arms receive the same task labels. At 16 labels/class, the reuse effect grows from +1.14 points at stage two to +2.32 at stage three; the stage-three advantage over shuffled source labels is +1.04 points. At the lowest budget, reuse nearly matches independence. This supports modest accumulated transfer, not monotonic improvement in every case.

Revision updates the first skill using 16 additional examples per class. At 16 initial labels/class, the first-skill mean rises from 49.63% to 57.31%. Downstream pinned accuracy is 51.36%, live dependency replacement 51.46%, and replay 51.55%. Across 144 downstream comparisons at this budget, live replacement regresses in 48 and replay regresses in 60, with worst losses of 6.11 and 10.00 points respectively. Pinned predictions are unchanged by construction; replay is not universally safe even with retained labels. Audit checks the identity of pinned predictions. This motivates explicit version dependencies and tests before migration.

## 6. Bounded agent and learning control

The persisted prototype implements acquired core and head models, explicit version references, validation gates, and manual CLI prediction and migration. The rules controller and live Qwen3:4B demo use the scientific genre with seed 101 and 16 labels per class. Both take the same eight actions: three acquisitions, three revision attempts (two accepted) and two migration attempts (one accepted). Their final predictions match exactly: POS 65.56%, phrase 61.67%, role 47.22%. The raw controller log confirms eight selected live operations. The trained stores from these two user runs were not uploaded, so the archive checks recorded decisions and predictions rather than binary artifact immutability; the fresh-run store verifier is included.

In a separate replay-based allocation benchmark, all six policies start with 72 training labels and allocate six additional 24-label batches among three tasks, yielding 216 training and 288 fixed validation labels per policy. The controller sees validation scores, uncertainty and previous gains; not test scores. The updated budget runner increases the Qwen output limit from 200 to 512 tokens and asks for a short reason, matching the successful user run after an earlier truncation failure.

| Policy | Final balanced accuracy | Allocation (POS/phrase/role) |
|---|---:|---|
| Uniform | 51.06 | 8 / 8 / 8 |
| Random | 53.24 | 12 / 4 / 8 |
| Weakest skill | 48.75 | 5 / 0 / 19 |
| Uncertainty | 51.02 | 8 / 7 / 9 |
| Marginal-gain heuristic | 48.56 | 9 / 9 / 6 |
| Qwen | 46.55 | 12 / 12 / 0 |

All start at 42.45%. Qwen gains 4.10 points but trails the strongest baseline by 6.69 points. In each genre it repeats the same task in all six rounds, even after some negative validation gains. The predeclared engineering screen (at least +1 point over the strongest baseline and positive in three genres) fails. Retrospective exhaustive enumeration of 28 final allocations per genre gives 54.54% test oracle and 49.70% for the allocation maximizing validation; these are hindsight diagnostics, not achievable policies with the same feedback budget. The random schedule is shared across genres within a single seed; neither superiority nor learning fixation across other models has been established. The new allocation raw request log was not uploaded.

## 7. Cross-resource transfer: full evaluation

The most recent experiment acquires a six-class noun-case skill from UniMorph and a simple/complex canonical morphology skill from SIGMORPHON. It freezes these classifiers and pools their probabilities into each of the three MonTree task heads. The full experiment runs 24 genre-seed-source-budget configurations, each with three target budgets, three tasks and five arms (1,080 target classifier evaluations). The pilot is reproduced exactly within the full run. Source training uses no exact held-out word types, independently of target budget.

| Source labels/skill | Target labels | Raw | Case | Complexity | Both | Shuffled both |
|---:|---:|---:|---:|---:|---:|---:|
| 384 | 24 | 40.29 | 42.25 | 41.40 | 42.24 | 39.20 |
| 384 | 96 | 51.77 | 53.26 | 52.22 | 54.35 | 51.94 |
| 384 | 384 | 62.06 | 62.88 | 61.91 | 63.66 | 61.42 |
| 1,536 | 24 | 40.29 | 41.88 | 41.23 | 43.44 | 39.62 |
| 1,536 | 96 | 51.77 | 54.01 | 52.77 | 54.34 | 51.97 |
| 1,536 | 384 | 62.06 | 62.69 | 62.90 | 63.60 | 62.42 |

Balanced accuracy in percent, equally weighted across tasks, genres and seeds. Shuffled both receives the same source training words, label counts and feature dimensions. Raw receives no source supervision; comparison with raw measures marginal target-label performance, not total annotation savings.

![Figure 1. Cross-resource skill transfer across target budgets; the same test sets are reused.](../figures/cross_corpus_v3.png)

At the primary configuration (384 labels per source skill, 96 target labels), both skills improve the raw baseline by 2.58 points and shuffled source labels by 2.41 points. The delta versus shuffled is positive in 10/12 fold-seeds and in all four genre means (literary +3.40, newspaper +2.96, official +1.64 and scientific +1.67). By task, the deltas are +3.10 points for POS, −0.07 for phrase and +4.21 for role. The gains are task-dependent. Larger source budgets help the smallest target budget, but at 96 and 384 target labels there is no further aggregate gain relative to the 384-source-label condition. This is evidence for diminishing returns in this design only. The larger source budget entails four times the external supervision.

## 8. Synthesis, limitations and future work

RQ1: structured memory supports supervised learning in controlled settings, with early real-data evidence but no equal-budget high-budget episodic comparison. RQ2: the full within- and cross-resource experiments support reusable linguistic features, while sequential composition does not clearly outperform parallel reuse. RQ3: continual reuse provides modest stage-three gains; upstream revisions can cause dependent regressions, and pinned dependencies preserve previous predictions by construction. RQ4: neither the validation gate nor the bounded Qwen learning controller demonstrates advantage over the simpler baselines tested. The weakest aspects of the project are the control policies and absence of independent replication, not the existence of a learning mechanism.

The data resources are not fully independent; all target genre splits come from one treebank. The supplied spans, balanced label queues and manually designed representations simplify real deployment. Some SGD fits reached the fixed iteration limit. Unequal source annotation costs, retained examples, compute cost, and validation overhead need to be counted when comparing learning efficiency. Repeated seeds and overlapping spans do not establish independent observations or statistical significance. Qwen controller evidence uses only one model and limited decisions. No literature search in this consolidation establishes publication novelty; a future paper requires independent related-work analysis, additional corpora and model replication. The class project demonstrates statistical learning with frozen LLM orchestration rather than training a deep neural language model. Future extensions should prioritize an independently annotated target corpus, contextual morphology, lemma-disjoint transfer, model diversity and matched total supervision before autonomous feature discovery.

## 9. Reproducibility and data provenance

The repository preserves each runner and its original protocol, all available result summaries and predictions, and the audit scripts. The single command python verify_all.py validates the earlier V2 evidence and 1,074,624 additional Level 4/cross-resource recorded prediction entries (including repeated snapshots). It does not rerun model training or inference. The original user-run MonTree manifest matches the locally available four .tbf files; the cross-resource audit records source file hashes and commits, and the source IDs have been checked against normalized held-out word hashes using local MonTree. Raw corpora, model weights and private runtime stores are not distributed.

[1] MonTree V3, dataset DOI: https://doi.org/10.17632/7xpzh9fv8f.3. Four original Cyrillic .tbf files. Download separately.

[2] UniMorph Khalkha, official repository: https://github.com/unimorph/khk. Recorded commit c062afd9bf2dc36f54cc8f16efecfd97fc4a6b8c. Repository lists CC BY-SA 3.0.

[3] SIGMORPHON 2022 Shared Task on Morpheme Segmentation: https://aclanthology.org/2022.sigmorphon-1.11/. Data: https://github.com/sigmorphon/2022SegmentationST. Recorded commit ac161e1107e423577e922b05f8c43c6ebad6722a, data/surprise/mon.word.train.tsv. Repository lists CC BY-SA 3.0.

Repository: https://github.com/gntsbtr/mongolian-semantic-agents. The V3 release package is prepared for local terminal upload; the remote repository has not been modified by this consolidation.
