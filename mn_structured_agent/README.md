# Structured skill memory in a self-improving Mongolian semantic-role agent

The previous free-text revision repeated the instruction, not a useful rule. This follow-up tests an explicitly structured, incremental alternative: smoothed counts associating role labels with token position and word-final character, then constrained assignment over six role permutations. The feature set and inference architecture are manually specified; the counts are acquired from observed labels. No LLM weight updates occur.

## Run
- `python offline.py` reproduces the included actual 160-sentence offline experiment (no Ollama).
- `python -u hybrid.py --model qwen3:4b --profile pilot` evaluates 40 fixed examples, six LLM calls each (240 maximum); the two structured-only controls do not require inference.
- `python hybrid.py --preflight-only` checks frozen data. Ollama must run for live experiment. Rerun identical command to reuse the request cache; --run-tag creates an independent run. No Python dependencies.

## Protocol
Use four original labeled role examples plus twelve challenge corrections from the actual prior pilot. Initial and updated states access their respective feedback pools. Test 160 controlled sentences with eight fresh lexical groups. Within each of sixteen blocks, two role assignments cross three word orders with case-marked object; unmarked variants are included only for subject-first or recipient-first orders. Candidate span boundaries are given. Predicates are familiar to the prior generator. The full dataset has 160 unique sentences, but related variants share lexical groups; do not treat all 160 as independent observations. Gold derives from the generator; no independent native annotation or real corpus verification. Some forms or constructions may be unnatural. Review dataset.json before live inference and do not change cases based on model outputs. Design is exploratory after observing the first pilot.

Offline: position, last-character, and combined feature memories before and after identical labeled feedback. The deterministic 160-item results and predictions are included. The first-pass 40-item LLM subset is fixed by group/block/swap parity, not individual scores. It overlaps offline evaluation, so it is not a completely independent confirmation of the design.

LLM arms: no memory; previous actual textual note; raw episodic initial/updated; hybrid initial/updated (structured model proposal and uncalibrated score gap, Qwen can override). All LLM arms use one call, same task and labels. The old note is diagnostic, acquired in the earlier pilot; comparison of episodic and structured updates controls label pool, but not prompt length. Structured-only controls use zero LLM calls. The hybrid uses an extra deterministic learner, not equal total computation; token comparison is descriptive. Neither the learner nor Qwen receives any test feedback. This version incorporates all externally verified corrections into structured memory, without a separate candidate-revision gate. Self-improvement is therefore externally supervised memory adaptation, not autonomous ground-truth discovery.

Send summary.json and evaluation.json from the printed runs directory. Offline results are at the package root. Mock tests are code checks only, not empirical LLM results.
