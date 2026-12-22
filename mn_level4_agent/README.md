# Level 4: Local versioned linguistic skill agent
A working bounded prototype using MonTree v3 (original four Cyrillic .tbf files, https://doi.org/10.17632/7xpzh9fv8f.3). Raw corpus and trained runtime artifacts are not included. Python 3.10+, numpy, scipy, scikit-learn. Local Ollama Qwen3:4B optional for the controller. The statistical models do the linguistic prediction; the LLM chooses permitted operations, not class labels.

## Quick start (from this directory)
Use your existing environment or install numpy scipy scikit-learn.
```sh
python -m pip install numpy scipy scikit-learn
python -u agent.py demo --data ~/Downloads/mn_real_corpus/montree_data --store runs/rules --controller rules
python verify.py --store runs/rules
```
In another terminal ensure Ollama is running and qwen3:4b is installed. Then:
```sh
python -u agent.py demo --data ~/Downloads/mn_real_corpus/montree_data --store runs/qwen --controller live --model qwen3:4b
python verify.py --store runs/qwen
```
Use a fresh store per demo; deliberately refuses to overwrite previous runs. Runs are single-writer only; no resume after an interrupted demo or automatic orphan recovery. Manual CLI operations can open a valid persisted store. Default experimental genre scientific, seed 101, 16 examples per class. Three acquisitions, three revision attempts, <=3 migration decisions; Qwen can select order within each phase, and stop optional migrations. Invalid model output stops rather than silently substituting rules. No Laya dependency. Run 'python test_controller.py' for mocked protocol tests, not real inference. Live controller receives only skill metadata and validation metrics, never test labels or test metrics. Ollama /api/chat structured response is constrained to allowed actions and parsed without executing model text. Rule baseline uses the first permitted action. This does NOT yet establish that Qwen chooses better than a deterministic policy.

## Persistent CLI
```sh
python agent.py status --store runs/qwen
python agent.py predict --store runs/qwen --task role --tokens '["Бат","ном","уншсан","."]' --start 1 --end 2
python agent.py predict --store runs/qwen --task role --version role@001 --tokens '["Бат","ном","уншсан","."]' --start 1 --end 2
```
Positions zero-based, end exclusive. Input tokens supplied, not a full parser. The labels are restricted to the task's subset of MonTree categories. Manual acquisition/revision from externally labeled JSON lists of records:
```sh
python agent.py acquire --store runs/custom --task pos --train train.json --dev dev.json
python agent.py revise --store runs/custom --task pos --feedback corrections.json
python agent.py migrate --store runs/custom --task phrase
```
Row format: ["unique-sentence-id",["Бат","ном","уншсан","."],1,2,"NN"]. This row is an illustrative format, not corpus data. All classes must be represented in each labeled batch. IDs and normalized sentence text must be disjoint across acquisition/validation/feedback, including rejected feedback. Manual mode needs user-provided held-out evaluation separately. Task labels POS NN NG VS JJ NC VDET3; phrase NP VP S SBAR; role SBJ OBJ CMP PRD ADV ADJ. No arbitrary code generation, no unconstrained task discovery. Do not treat a corpus prediction as user-confirmed correction.

## Mechanism
Core: versioned raw statistical classifier. Head: same raw features plus learned core distributions for prior acquired skills. POS distributions pooled over marked spans. Dependencies pin exact earlier core IDs; new acquisitions use active versions. Revision fits core and head on old + new labels, requires neither validation score to decrease and one to gain >=1 percentage point. Rejected feedback is still charged. Migration recomputes head with latest versions and same retained training labels; requires >=1 pp validation improvement. Immutable model arrays (NumPy NPZ, allow_pickle=False), metadata and retained labeled records stored per version; SHA256 checked on every reload. Index atomic, single writer. Old heads continue to use pinned versions; prior snapshots remain reproducible. Versioning guarantees unchanged pinned predictions, NOT improved generalization by construction. Validation gates can overfit on repeated validation. Replay retains labels and costs computation/storage.
Demo splits real normalized roots into 9 disjoint task/phase pools and held-out genre. Test metrics printed to terminal and stored but never exposed to controller. Verifies all previous version predictions after each operation and that unmodified tasks are unchanged; reloads from disk each time. Source labels and separate validation labels cost supervision. Demo same source corpus previously used, not independent validation. The demonstration is not a proof of autonomous skill discovery or continual learning superiority. No neural weight changes.
Data record artifacts in the runtime store include licensed source text. Keep store local, do not upload it publicly unless permitted; share only summary.json and controller.jsonl (metadata, requests and model responses) if asked. No dataset is redistributed in ZIP.
## Archived evidence
The recorded live and rule-controller summaries and live request log are in ../results/level4; trained stores are not included. Mock tests validate only the controller protocol.

Consolidated V3 result: ../results/level4/agent_live.json (see root verification and limitations).
