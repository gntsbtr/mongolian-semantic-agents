# Learning-control evidence (V4)

The gzip archives contain the byte-for-byte original user-run JSON summaries (not modified results). They contain treebank span IDs, derived annotations, predictions, recorded validation outcomes and decisions, but not raw sentence text. Keep dataset terms separate from the MIT software license; verify permission for public redistribution of derived annotations. The previous adaptive summary is the historical source used by the planning run; its original uncompressed SHA-256 is checked in the planning audit.

From the repository root:

    python -m pip install -r requirements.txt
    python verify_all.py

For a fresh planning experiment, use the original MonTree v3 files and unpack adaptive_full.json.gz to a separate local file (or use your existing original run summary); see mn_skill_planning/README.md.

Four genres, three evaluation seeds and 216 training + 288 validation annotations per real policy. Historical archive overhead per genre: 2164, 2170, 2193 and 2172 unique task/span annotation items (literary, newspaper, official, scientific). Historical and evaluation sentence roots are separate within each fold. Test sets are shared across seeds and across the two experiments; these are not independent replications. Oracle outcomes are hindsight diagnostics, not deployable policies; additional annotation access is required.

V5 adds discovery_full.json.gz, the completed error-driven auxiliary skill discovery run. The same source annotations support the meaningful POS skill and derived two-tag membership classifiers. Separate proposal and gate splits are used; the phrase transfer head does not inform skill selection.
