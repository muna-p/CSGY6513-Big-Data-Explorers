# Reproducing StraTyper experiments

## A. Replay the saved evaluation offline

Run `python reproduce.py --output artifacts/offline` from the repository root. The script checks the hashes of the published evidence, joins column predictions to saved judgments, recomputes metrics, and compares the results against the saved metric files. It writes per-pool scores, seed summaries, the main, numerical, and manual tables, tail deltas, label inventory, and candidate-pool sensitivity under the output directory. With the plotting dependency installed, it writes `textual_by_dataset_budget.pdf`, `tail_textual_paired_deltas_column.pdf`, and `q4_matched_pair_cosine.pdf`.

Run the unit tests with `python -m unittest discover -s tests` after installing the experiment dependencies. The tests use synthetic inputs or mocks and issue no model requests.

## B. Rerun prediction and judging

The commands below create new experiment files in `runs/`. The formal evidence in `results/` is used by the offline path. The full campaign runs 56 prediction settings before shared judging. Budget for the runtime and model calls before starting.

### 1. Python, models, and data

Use Python 3.12 in a fresh virtual environment. The formal 40-table runs used Python 3.12.8 on a laptop with an Intel i7-11800H, about 32 GB RAM, and an RTX 3080 Laptop GPU (8 GB).

~~~powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-experiments.txt
ollama pull qwen2.5:3b
ollama list
python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')"
~~~

Start Ollama if it is stopped. All model requests use the local server at `127.0.0.1:11434`. The last command fills the Hugging Face cache because the expanded runner defaults to offline embedding-model access. On macOS/Linux use `python3.12 -m venv .venv` and `source .venv/bin/activate` in place of the Windows virtual environment commands.

Get the dataset and metadata ZIPs linked by the [upstream README](https://github.com/VIDA-NYU/stratyper#datasets) from the [StraTyper dataset archive](https://drive.google.com/file/d/13h4nXcYq6o_eccmxBJryPvF0qqA3ECAH/view?usp=sharing). Unpack the outer archive so the path below contains `datasets/education.zip`, `datasets/city_government.zip`, and the corresponding two `metadata/` ZIPs. You can use any location for the source ZIPs.

~~~powershell
python prepare_expanded_datasets.py --archives "stratyper_datasets/stratyper_datasets" --scope all
~~~

The manifests select exact archive members, retain every row of each selected table, and specify their staged filenames. The preparation command checks CSV and metadata hashes before writing, then installs exact copies of the subset manifests at the path expected by the campaign. The main subset is frozen, so no reranking or data sampling is needed. The pilot also uses exact archive members. The two original NYC-E class-size tables contain aggregate data, and this workflow obtains them through the same upstream archive. Data are subject to the upstream source and dataset terms. See [NYC Open Data](https://opendata.cityofnewyork.us/) and the [NYC Data Mine terms](https://www.nyc.gov/html/datamine/html/data/terms.html).

### 2. Fixed 40-table runs and main shared evaluation

~~~powershell
python run_expanded_campaign.py preflight --dry-run
python run_expanded_campaign.py preflight
python run_expanded_campaign.py baseline
python run_expanded_campaign.py controlled
python run_expanded_campaign.py sensitivity
python prepare_expanded_q5.py --paper-grid --output runs/q5/expanded/subset-20/with-native-cascade/q5_config.yaml
python run_q5_evaluation.py --config runs/q5/expanded/subset-20/with-native-cascade/q5_config.yaml --output runs/reproduced/main
python plot_q5_results.py --run runs/reproduced/main --output runs/reproduced/main_figures
~~~

Preflight builds embedding caches and clusters without contacting Ollama. Baseline runs only the native cascade on the two fixed collections. Controlled runs budget 10. Sensitivity adds budgets 5 and 20. The single-run entry point also accepts an explicit manifest, sampler, budget, seed, and output directory. Use a separate working copy for a new campaign with the same settings, as completed matching run directories are reused. Q5 requires a new evaluation output directory. Its `--offline` flag prepares aligned evidence and candidate requests for an existing prediction run. Scoring archived verdicts uses `reproduce.py` in Path A.

### 3. Tail quota, early pilot, and numerical variants

~~~powershell
python run_tail_ablation.py
python run_nyce_pilot.py --config config/pilot_length.yaml --skip-judge
python run_nyce_pilot.py --config config/pilot_character_pattern.yaml --skip-judge
python run_q5_evaluation.py --output runs/reproduced/pilot
python experiments/q4_numerical_experiment.py --output-dir runs/reproduced/numerical
~~~

Run tail quota after the two main collections and their Q5 configuration exist. The script reuses the six budget-10 standard character-pattern runs and generates six treatment runs. It judges the 12 records in a separate pool. Running it with `--offline` audits the six controls only.

The early pilot compares length against the per-column Q1 sampler. The Q4 numerical script computes cosine similarities and clustering without model calls. It writes fresh YAMLs to `runs/reproduced/numerical/configs/`. To run one new numerical prediction, pass its generated config to the pilot runner:

~~~powershell
python run_nyce_pilot.py --config ../runs/reproduced/numerical/configs/magnitude_t75.yaml --skip-judge
~~~

The generated Q4 configs use the current implementation. To run a new eight-arm shared evaluation, copy the `datasets`, `sampling`, and `judge` sections from `stratyper-main/config/q5_nyce_pilot.yaml`, include the two pilot prediction directories and six new Q4 directories in `methods`, choose a new `cache_directory`, and pass the YAML to `run_q5_evaluation.py`. The archived configuration in `results/numerical/evaluation_config.yaml` shows the six variant names and settings.

The paper's weighted rows came from weighting before feature standardization. Positive weights largely cancel in that path. The current implementation standardizes and normalizes the histogram and magnitude blocks before applying the weights. The corrected cosines in `results/numerical/pair_similarities.csv` come from an offline feature comparison. Replay the saved historical predictions to reproduce the paper's scores. Only limited configuration and runtime records were recoverable for the historical Q4 runs.

