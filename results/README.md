# Saved experiment evidence

| Directory | Scope | Use |
| --- | --- | --- |
| `main/` | 56 runs on 40 tables | Formal shared evaluation |
| `controlled_reference/` | 54 of the same predictions on 40 tables | Earlier judge pool used to measure candidate-pool sensitivity |
| `tail/` | Six control predictions from the main grid and six new quota predictions | Separate 12-record paired evaluation |
| `numerical/` | Six historical numerical variants plus the two early pilot references | Eight-arm shared judging, historical clustering and cosine evidence |
| `pilot/` | Two sampling methods on the same two pilot tables | Early two-method shared evaluation |
| `manual/` | Three prediction cohorts for eight reviewed columns | Separate snapshots, recall bounds, pending predictions, and human–judge agreement |

Prediction records include one row per method and target column, including empty output. Pools that reuse main predictions identify the reused methods and provide the digest of the historical rows. Each evaluation directory records its own candidate sets and verdict maps. Costs keep the per-run phases, model-call counts, elapsed time, sample counts, and reported cache status. The reference metrics are used for regression checks. The evaluation metadata distinguish end-to-end evaluation time from the sum of model request times.

Per-run YAMLs with original settings are archived where available. `@repo/` denotes the original repository root in archival provenance. Files referenced there are historical source identifiers. For executable commands use the top-level reproduction guide. `provenance.json` records source and exported-file SHA-256 digests. The original raw prompts, sample values, response texts, caches and Python objects are stored outside this delivery. Prompt-level counts, cluster IDs, pattern allocation statistics, decision maps, and evidence hashes support review without republishing original table values. Exact raw judge evidence can be reconstructed from the source data, settings, and evaluator for a fresh run.

The 54-run comparison exists to test judge sensitivity. Its predictions match the controlled part of the 56-run evaluation. Historical numerical judge counts and shared judge counts are recorded separately. Missing historical timings or token counts are empty. Corrected weighting measurements have separate column names. The manual archive includes old prediction snapshots so their lineage is clear. The final manual output is derived using the confirmed review CSVs, with no new labeling.

