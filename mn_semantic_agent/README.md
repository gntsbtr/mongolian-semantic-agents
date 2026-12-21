# Self-improving linguistic skill memory for Mongolian semantic parsing

**Research question:** Can a frozen small language model learn, compose and revise reusable linguistic procedures from explicit feedback, and does this improve semantic interpretation on new Mongolian sentences?

This is a controlled NLP course-project pilot, not a production parser or a claim of publication novelty. The agent has three skills: semantic role labeling, event polarity and epistemic modality. Their outputs are merged into a semantic frame. The graph structure and candidate phrase boundaries are predefined; the model learns textual skill memory, not weights or graph edges.

## Run (macOS/Linux; Python 3.9+, Ollama)
Start Ollama if needed (the usual Ollama app may already run the server). Ensure `ollama list` includes `qwen3:4b`. No Python packages or Laya server are needed.

```sh
python run.py --preflight-only
python -u run.py --profile pilot --model qwen3:4b
```

The pilot uses 12 balanced test cases. The full profile uses 24; only run it after interpreting the pilot. Both rebuild the same acquisition and revision protocol using deterministic settings, though inference is not guaranteed deterministic across systems. Results include all request payloads and raw outputs. Re-running the exact command reuses the request cache. Use `--run-tag repeat1` for a distinct run. A network or model-server failure stops rather than being counted as a linguistic error. A malformed model response counts as invalid. Pilot worst-case <300 unique model calls (actual typically fewer due to identical-request caching). No Python dependencies.

## Data and evaluation
- Twelve labeled acquisition examples (four per skill); no object-first or combined negative+possible clauses.
- Nine disjoint retention examples. Admit a generated memory if it achieves at least one correct and does not underperform zero-shot in that skill.
- Four challenge examples: evaluate each skill, then reveal corrections. Revise only when a challenge error occurs.
- Four disjoint gate examples. Accept revised note only when gate accuracy improves strictly and retention does not decrease.
- Four smoke examples (format-only stop criterion 3/4 valid).
- Twenty-four final held-out sentences (12 balanced in pilot). No test feedback or updates. Names and objects disjoint across partitions. Half test cases use predicate families not in acquisition, though these are ordinary Mongolian verbs potentially known from pretraining.
- Compare full semantic-frame exact match, all-roles exact match, polarity, modality, valid outputs, logical calls and token counts. Show paired improvements/regressions, object-first and negative+possible subsets. These tiny groups are descriptive, not significance claims.

The generator uses hand-specified Khalkha Mongolian surface forms and controlled word orders. No external corpus, human annotation or blind native-speaker review has been completed. The gold frame comes from construction, not independent annotation. Review `dataset_review.csv` for grammatical naturalness, possible ambiguity and label accuracy **before inference**. Do not change test cases after inspecting model outcomes. The input includes presegmented spans, so this is argument assignment, not end-to-end span detection. "Asserted" is linguistic speaker stance, not factual truth. The study concerns external textual memory self-improvement, not weight learning.

## Arms
| Arm | Logical calls per item | Information |
|---|---:|---|
| joint_no_memory | 1 | no learned memory |
| joint_episodic | 1 | acquisition feedback |
| joint_rules | 1 | admitted initial notes |
| staged_no_memory | 3 | separate skill prompts |
| staged_rules | 3 | initial notes |
| staged_revised | 3 | validated revised notes |
| staged_episodic_updated | 3 | acquisition and challenge feedback |

The strongest controls are staged vs staged (equal calls and same output structure). Updated episodic memory has the same source/challenge feedback pool available to the revision process; accepted rules may use less of it, and token budgets differ. Joint vs staged changes both decomposition and call budget. Challenge labels reveal some of the difficult compositions before final test, so initial methods test unseen combinations; revised methods test transfer to fresh examples of those combinations. No Laya in this experiment: every frame needs every skill, so adding a router is not necessary to the question.

## Outputs
Send `summary.json`, `acquisition.json`, `revision.json`, `evaluation.json` from the printed run directory. `skill_graph.json` records memory versions and provenance. `calls.jsonl` supports complete request/response inspection. `test_pipeline.py` is a mock-based software check; it is **not** an experiment result. The package has not run live Qwen inference here.
