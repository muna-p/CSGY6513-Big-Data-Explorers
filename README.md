# Modifying and Ablating StraTyper
## Value Sampling, Sampling Budgets, and Numerical Column Representations

**Big Data Explorers** · NYU CS-GY 6513 Big Data · Fall 2026 · Project 9

We study how the values shown to StraTyper during semantic type discovery affect column coverage, label quality, and cost. We compare uniform random, length-stratified, and character-pattern sampling at several budgets, test a low-frequency pattern quota, and examine histogram and magnitude features for numerical columns.

### Experiment design

| Experiment | Scope | Settings |
| --- | --- | --- |
| Controlled sampling | 20 NYC-E and 20 NYC-CG tables, 123,938 rows, 353 columns | Three text samplers, 5/10/20 values per text cluster, seeds 42/21/84, one 0.75 clustering level |
| Native cascade | Same 40 tables | Original length sampling with nominal budget 10 and thresholds 0.99/0.90/0.75, one run per collection |
| Tail quota | Same 40 tables | Standard versus tail-quota character pattern at budget 10, three seeds per collection. Six controls are reused and six predictions are new. |
| Numerical pilot | Two NYC-E class-size tables, 17 columns, 6 numerical | Both, histogram-only, magnitude-only, and legacy weighted at 0.75. Histogram and legacy weighted also run at 0.90. |
| Manual review | Eight columns from the Borough table | Confirmed labels and aliases, pending predictions, recall bounds, and human–judge agreement |

Discovery, annotation, and judging used local Qwen2.5-3B via Ollama. The embedding model was sentence-transformers/all-MiniLM-L6-v2. For each column, the shared evaluator judges the union of proposed labels using common evidence within that evaluation pool. Coverage is annotated columns over target columns, micro precision is accepted labels over judged labels, and hit rate is columns with an accepted label over target columns.

### Offline quick start

From the repository root with Python 3.12:

~~~powershell
python -m pip install -r requirements-offline.txt
python reproduce.py --output artifacts/offline
~~~

The command recomputes the scores from archived predictions and verdicts, checks them against the archived metric rows, and writes tables, a check summary, and the three paper figures. Use `--no-figures` for a standard-library-only replay. Use a fresh output directory for each run. This path needs no dataset ZIPs, model downloads, Ollama, GPU, or cached model responses.

The full experiment workflow in [REPRODUCTION.md](REPRODUCTION.md) covers data acquisition, manifest verification, model and embedding setup, prediction, judging, and plotting. The [results guide](results/README.md) explains the evidence and the five evaluation pools.

### Results in brief

- The native cascade covered 186/353 columns, achieved 40.58% micro precision and a 22.66% hit rate, and used 88,623 prediction tokens. Controlled length at budget 10 used 65,895 tokens on average. These pipelines differ in clustering, sample allocation, and prompt formatting.
- The nine controlled settings span 1.42 percentage points in mean coverage. At budget 5, random and character-pattern sampling reached 28.37% and 27.97% mean precision. Higher budgets increased token use with no consistent quality trend.
- The tail quota changed textual hit rate by −6.90 percentage points on NYC-E and +6.60 on NYC-CG in its own paired evaluation.
- Magnitude-only reached six of six numerical columns in the pilot. The shared judge accepted zero of its six numerical labels.

### Repository map

- `data/manifests/` fixes the archived inputs and checksums. Dataset ZIPs are obtained separately.
- `stratyper-main/` contains the adapted pipeline, upstream README, and configuration templates.
- `run_*.py` and `prepare_*.py` provide experiment and evaluation commands.
- `results/` contains saved evidence, historical settings, and reference metrics.
- `q6_review/` contains the manual review records. `report_support/` and `reproduce.py` rebuild the report outputs.
- `tests/` covers the sampling, evaluation, and manual review contracts.

Separate candidate pools can yield different judgments for the same label. The main, historical controls-only, tail, numerical, and early pilot scores each belong to their own pool. Full reruns can differ with model decoding and the runtime environment. The weighted rows in the paper use archived predictions from the legacy implementation. Corrected weighting is available for new runs and has separately recorded cosine measurements.

### Team and upstream work

- **Rui (Rye) Geng** coordinated the project, implemented per-column character-pattern sampling and shared evaluation, integrated the pipeline, ran the 40-table study and tail ablation, and assembled the report and reproducibility materials.
- **Nomunaa Purevbayar** implemented the three-sampler comparison and fixed per-cluster budget protocol, ran early fixed-budget and budget-sensitivity experiments, and documented their results. See [sampling branch](https://github.com/muna-p/CSGY6513-Big-Data-Explorers/tree/rq1-sampling) and [budget branch](https://github.com/muna-p/CSGY6513-Big-Data-Explorers/tree/rq2-patterns-sample-budgets).
- **Abrar Zaki** implemented numerical feature variants, ran the historical numerical study, and performed manual evaluation and failure analysis. See [numerical branch](https://github.com/muna-p/CSGY6513-Big-Data-Explorers/tree/t4-numerical-cols) and [manual review branch](https://github.com/muna-p/CSGY6513-Big-Data-Explorers/tree/t6-sample-review).

This project extends **StraTyper: Automated Semantic Type Discovery and Multi-Type Annotation for Dataset Collections** by Christos Koutras and Juliana Freire. The [original paper](https://arxiv.org/abs/2602.04004) and [VIDA-NYU repository](https://github.com/VIDA-NYU/stratyper) describe the upstream implementation. See the [upstream README](stratyper-main/README.md) for its authors' instructions. No additional license is asserted for upstream code or dataset archives.

