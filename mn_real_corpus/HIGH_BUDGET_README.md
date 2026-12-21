# One high-budget follow-up
Extract this ZIP into Downloads (it creates/updates the existing mn_real_corpus directory, with two new scripts/data files and this readme). Requires the unchanged corpus_v2.py, real_corpus.py, run.py, benchmark.py and montree_data from the completed v2 experiment.

The supplied reference_evaluation.json is the user's actual prior 840 evaluation records. Before calls the script asserts identical corpus size, test IDs and gold labels, nested training examples, and exact reproduction of 240 structured predictions. If assertions fail, send the terminal error instead of continuing.

python -u real_high_budget.py --data montree_data --mode offline

Runs the combined structured learner with 6, 24, 96 and 384 labels on the identical balanced 120-item pilot subset. If 384 improves relative to 24, the optional live experiment changes only the structured proposal's feedback budget (maximum 120 LLM calls, exact cache may reuse matching proposals):

python -u real_high_budget.py --data montree_data --mode pilot --model qwen3:4b

This is an exploratory, post-hoc follow-up on the already examined pilot cases, not independent confirmation. Larger structured budget versus episodic-24 does not hold the number of labels equal. The hybrid384 versus standalone384 comparison measures marginal contribution of Qwen with the same learned proposal, not whether a new LLM can learn 384 raw examples in context. Prior results are historical; prior model digest was not provided. The original v2 script is required, and this follow-up was syntax-checked but not executed end-to-end in the packaging environment. Send offline_summary.json and live summary.json/evaluation.json, if run.
