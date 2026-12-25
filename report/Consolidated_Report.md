# Self-Improving Agents for Low-Resource Mongolian NLP

Structured skill acquisition, cross-resource transfer, continual learning and learning control

Consolidated technical report (V5) — 25 December 2026

## Abstract

This study asks how supervised experience should be represented, reused and controlled in a bounded self-improving agent. We combine controlled Mongolian semantic-role experiments with supplied-span linguistic classification using real annotations from MonTree V3, UniMorph Khalkha and SIGMORPHON 2022. A common design distinguishes frozen learned source skills from downstream task heads and evaluates their transfer under genre holdouts. On the cross-resource primary configuration (384 source labels per skill and 96 target labels), combined morphological skills obtain 54.35% mean balanced accuracy, compared with 51.77% for raw features and 51.94% for shuffled-source labels. Transfer is positive on average in all four genres. Within-corpus continual reuse produces 51.95% at stage three versus 49.63% for independent skills at 16 labels per class. Revising upstream knowledge can cause downstream regressions; immutable versions permit retention but do not guarantee that migration improves all dependent tasks. Qwen3:4B does not outperform deterministic learning operations in one bounded demo and underperforms every allocation baseline in a four-genre pilot. Two subsequent allocation studies use historical validation feedback and learned response surfaces. Adaptive immediate-reward learning reaches 48.74% against UCB at 49.99%. Remaining-budget planning reaches 49.42%, below the same learned response model used greedily (50.37%). A hindsight test oracle reaches 52.21%, indicating limited residual headroom in this fixed grid. The V5 follow-up implements bounded error-conditioned discovery of auxiliary classifiers: small phrase-transfer gains are observed, but role performance does not exceed random or shuffled controls. The work supports externally supervised skill reuse, not unrestricted autonomous discovery, statistical significance or publication novelty.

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

The cross-resource experiment acquires a six-class noun-case skill from UniMorph and a simple/complex canonical morphology skill from SIGMORPHON. It freezes these classifiers and pools their probabilities into each of the three MonTree task heads. The full experiment runs 24 genre-seed-source-budget configurations, each with three target budgets, three tasks and five arms (1,080 target classifier evaluations). The pilot is reproduced exactly within the full run. Source training uses no exact held-out word types, independently of target budget.

| Source labels/skill | Target labels | Raw | Case | Complexity | Both | Shuffled both |
|---:|---:|---:|---:|---:|---:|---:|
| 384 | 24 | 40.29 | 42.25 | 41.40 | 42.24 | 39.20 |
| 384 | 96 | 51.77 | 53.26 | 52.21 | 54.35 | 51.94 |
| 384 | 384 | 62.06 | 62.88 | 61.91 | 63.66 | 61.42 |
| 1,536 | 24 | 40.29 | 41.88 | 41.23 | 43.44 | 39.62 |
| 1,536 | 96 | 51.77 | 54.01 | 52.77 | 54.34 | 51.97 |
| 1,536 | 384 | 62.06 | 62.69 | 62.90 | 63.60 | 62.42 |

Balanced accuracy in percent, equally weighted across tasks, genres and seeds. Shuffled both receives the same source training words, label counts and feature dimensions. Raw receives no source supervision; comparison with raw measures marginal target-label performance, not total annotation savings.

![Figure 1. Cross-resource skill transfer across target budgets; the same test sets are reused.](../figures/cross_corpus_v3.png)

At the primary configuration (384 labels per source skill, 96 target labels), both skills improve the raw baseline by 2.58 points and shuffled source labels by 2.41 points. The delta versus shuffled is positive in 10/12 fold-seeds and in all four genre means (literary +3.40, newspaper +2.96, official +1.64 and scientific +1.67). By task, the deltas are +3.10 points for POS, −0.07 for phrase and +4.21 for role. The gains are task-dependent. Larger source budgets help the smallest target budget, but at 96 and 384 target labels there is no further aggregate gain relative to the 384-source-label condition. This is evidence for diminishing returns in this design only. The larger source budget entails four times the external supervision.

## 8. Learning the allocation policy from experience (V4)

The earlier controller results motivate replacing a fixed or LLM-selected action policy with a statistical model of the returns from skill acquisitions. The MonTree task definitions remain unchanged. Within each non-target genre, historical and evaluation roots are separated before fitting; the held-out genre does not contribute to policy training or rewards. Four historical episodes, each with four random trajectories of six actions, yield 96 observed transitions per genre (384 total). The unique historical annotation counts are 2,164, 2,170, 2,193 and 2,172 for literary, newspaper, official and scientific folds respectively. Each evaluation policy receives 72 initial labels and six further batches of 24 labels, plus 288 fixed validation labels. The objective is average balanced accuracy over three tasks, four held-out genres and three seeds. The reward is the observed change in validation accuracy. A ridge model predicts immediate reward conditional on task and state; the adaptive variant refits with its own new transitions (weight four).

| Controller | Final accuracy (%) | Mean curve (%) |
|---|---:|---:|
| Uniform | 49.43 | 45.89 |
| Random | 48.83 | 45.37 |
| Weakest | 48.32 | 45.08 |
| Uncertainty | 49.61 | 45.55 |
| UCB | 49.99 | 45.87 |
| Historical mean | 48.76 | 45.52 |
| Frozen contextual | 48.66 | 45.76 |
| Shuffled contextual | 46.34 | 44.20 |
| Adaptive contextual | 48.74 | 45.93 |

Meaningful historical rewards improve the frozen contextual model over shuffled rewards by 2.31 points. Online updating adds only 0.08 points versus the frozen variant and does not outperform UCB at the final budget (−1.25 points). The adaptive curve mean is highest by 0.05 points relative to uniform; this is negligible and not evidence of statistical significance. Archive-based arms incur additional historical supervision, so the comparison matches evaluation budgets, not lifetime annotation cost.

## 9. Long-term skill acquisition planning (V4)

The follow-up uses the same historical archive and evaluation splits, not an independent replication. The cumulative response surface predicts the validation gain relative to the initial state from the three allocation counts, their squared terms, interactions with initial task scores, and cross-task count interactions. A regularized ridge model is updated with actual observed gains. The greedy variant selects the best one-step predicted action. The adaptive planner enumerates feasible terminal allocations (28 at the initial state), chooses the predicted best final allocation, executes one action toward it, and replans after feedback. The support-restricted variant limits terminal plans to historical observed allocations; the additive variant omits cross-task count interactions. The shuffled-history and frozen variants test historical signal and online adaptation. No unpurchased evaluation labels or test outcomes enter the controller. The path-independent refitting scheme tests final label allocation, not order-dependent skill acquisition.

| Controller | Final accuracy (%) | Mean curve (%) |
|---|---:|---:|
| Uniform | 49.43 | 45.89 |
| Random | 48.83 | 45.37 |
| UCB | 49.99 | 45.87 |
| Adaptive contextual | 48.74 | 45.93 |
| Greedy surface | 50.37 | 46.23 |
| Additive planner | 49.03 | 45.22 |
| Frozen planner | 47.51 | 44.84 |
| Shuffled-history planner | 48.49 | 45.19 |
| Adaptive planner | 49.42 | 45.32 |
| Supported planner | 49.56 | 45.79 |
| Hindsight validation oracle (test score) | 49.30 | — |
| Hindsight test oracle | 52.21 | — |

![Figure 2. Recorded learning-control results; oracle uses hindsight and is not a deployable policy.](../figures/learning_control_v4.png)

The matched-model primary comparison favors greedy acquisition by 0.95 points. The adaptive planner improves over its frozen counterpart by 1.91 points, but fails to improve over UCB or the greedy surface. Restricting plans to observed support yields 0.14 points over unrestricted planning. The hindsight test oracle exceeds the best realistic policy by 1.84 points; the dev oracle underperforms the greedy controller on test, suggesting that optimizing validation alone is not sufficient. Both hindsight diagnostics require extra label access and are not feasible controllers under the matched budget. The small observed differences and the repeated test sets do not support significance or broad generalization claims.

## 10. Error-driven auxiliary skill discovery (V5)

Given six POS labels, the search grammar defines 15 two-tag membership tasks. A POS classifier fitted to 384 source labels provides span-level predicted membership probabilities. The agent analyzes the current role head's errors within role classes on a disjoint proposal split and ranks candidate membership groups by the mean absolute probability difference between incorrect and correct predictions. Each of two rounds proposes three groups, fits binary classifiers to the same source annotations, and accepts the strongest candidate only if held-out gate accuracy improves by at least one point. Previously attempted groups are excluded from the next round. The role training, proposal, gate and phrase training partitions contain 96 labels each and are sentence-disjoint from one another and source training. The separate phrase task receives the accepted skill predictions without influencing the selection. Four held-out genres and three seeds produce 12 fold-seeds; all arms share the same span partitions.

| Method | Role accuracy (%) | Phrase accuracy (%) | Mean accepted skills |
|---|---:|---:|---:|
| Raw | 35.37 | 60.62 | 0 |
| POS | 38.15 | 62.50 | 0 |
| Error-driven | 38.33 | 63.13 | 1.58 |
| Random discovery | 39.21 | 61.94 | 1.67 |
| Shuffled auxiliary labels | 40.00 | 61.88 | 1.42 |

The error-guided policy accepts 19 candidates over 12 fold-seeds and improves role accuracy by only 0.19 points relative to using POS alone; it trails random discovery by 0.88 points and shuffled auxiliary labels by 1.67 points. Phrase transfer rises by 0.63 points relative to POS alone and exceeds both discovery controls, but the small gains do not demonstrate statistical significance. The error-guided and shuffled arms can select different groups, so the latter is a policy-level negative control. Meaningful linguistic specialization is not established by the role results; validation selection and additional feature dimensions may explain apparent gains. These are learned auxiliary classifiers derived from existing annotations within a predefined search grammar, not autonomous invention of new concepts. Candidate trials share annotations but incur additional fitting cost; raw uses less effective supervision. Test labels never enter proposal or acceptance.

## 11. Synthesis, limitations and future work

RQ1: structured memory supports supervised learning in controlled settings, with early real-data evidence but no equal-budget high-budget episodic comparison. RQ2: the full within- and cross-resource experiments support reusable linguistic features, while sequential composition does not clearly outperform parallel reuse. RQ3: continual reuse provides modest stage-three gains; upstream revisions can cause dependent regressions, and pinned dependencies preserve previous predictions by construction. RQ4: neither the validation gate nor the bounded Qwen learning controller demonstrates advantage over the simpler baselines tested. V4 demonstrates historical reward learning and an adaptive response surface; the greedy learned surface yields the best feasible score in its own benchmark, but long-horizon planning does not improve on it. V5 implements error-conditioned auxiliary skill discovery with an independent acceptance gate, but the role results fail to establish its advantage over simpler or shuffled controls. The weakest aspects of the project are the control policies and absence of independent replication, not the existence of a learning mechanism.

The data resources are not fully independent; all target genre splits come from one treebank. The supplied spans, balanced label queues and manually designed representations simplify real deployment. Some SGD fits reached the fixed iteration limit. Unequal source annotation costs, retained examples, compute cost, and validation overhead need to be counted when comparing learning efficiency. Repeated seeds and overlapping spans do not establish independent observations or statistical significance. Qwen controller evidence uses only one model and limited decisions. No literature search in this consolidation establishes publication novelty; a future paper requires independent related-work analysis, additional corpora and model replication. The class project demonstrates statistical learning with frozen LLM orchestration rather than training a deep neural language model. Future extensions should prioritize an independently annotated target corpus, contextual morphology, lemma-disjoint transfer, model diversity and matched total supervision before autonomous feature discovery.

## 12. Reproducibility and data provenance

The repository preserves each runner and its original protocol, all available result summaries and predictions, and the audit scripts. The single command python verify_all.py validates the earlier V2 evidence and 1,074,624 Level 4/cross-resource entries plus 709,632 adaptive-controller and 903,168 planning prediction entries (2,687,424 additional recorded entries before V5; the discovery audit adds 52,560, for 2,739,984 total additional recorded entries, including repeated snapshots). It does not rerun linguistic model training or inference. V4 audits replay policy decisions from recorded observations and verify the source archive hash, recorded metrics and terminal oracle grid. The original user-run MonTree manifest matches the locally available four .tbf files; the cross-resource audit records source file hashes and commits, and the source IDs have been checked against normalized held-out word hashes using local MonTree. Raw corpora, model weights and private runtime stores are not distributed.

[1] MonTree V3, dataset DOI: https://doi.org/10.17632/7xpzh9fv8f.3. Four original Cyrillic .tbf files. Download separately.

[2] UniMorph Khalkha, official repository: https://github.com/unimorph/khk. Recorded commit c062afd9bf2dc36f54cc8f16efecfd97fc4a6b8c. Repository lists CC BY-SA 3.0.

[3] SIGMORPHON 2022 Shared Task on Morpheme Segmentation: https://aclanthology.org/2022.sigmorphon-1.11/. Data: https://github.com/sigmorphon/2022SegmentationST. Recorded commit ac161e1107e423577e922b05f8c43c6ebad6722a, data/surprise/mon.word.train.tsv. Repository lists CC BY-SA 3.0.

Repository: https://github.com/gntsbtr/mongolian-semantic-agents. The update preserves the V3 software license and earlier archived results. The V2/V3 Word reports remain historical; this Markdown report is current.
