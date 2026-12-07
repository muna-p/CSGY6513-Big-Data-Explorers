# Task 4 Experiment: Numerical Column Representations (Histogram vs. Magnitude vs. Both)

## Experimental Setup
- **Dataset**: NYC-E two-table pilot (`pilot/nyce_smoke/data/`):
  - `2010-2011_Class_Size_-_Borough_Summary.csv` (658 rows)
  - `2010-2011_Class_Size_-_Citywide_Summary.csv` (154 rows)
- **Numerical columns (6 total, 3 per table)**:
  1. `NUMBER OF STUDENTS / SEATS FILLED`
  2. `NUMBER OF SECTIONS`
  3. `AVERAGE CLASS SIZE`
- **Fixed pipeline settings**: `name_clusters: [0.75]`, `min_cluster_size: 2`, `sampling_type: length`, `number_of_samples_ctd: 10`, `qwen2.5:3b` via local Ollama (`ctd` temp `0.3`, `ccta`/`judge` temp `0.0`), `all-MiniLM-L6-v2` embeddings.
- **Feature modes tested** (`stratyper-main/src/compute_features.py` & `stratyper.py`):
  - `both` (existing StraTyper): raw concatenation `[feats_hist (20d), feats_mag (7d)]` (27d).
  - `histogram`: standardized 20-bin histogram density only (20d).
  - `magnitude`: signed-log percentiles `[5, 25, 50, 75, 95]`, `has_negatives`, and `int_frac` only (7d).
  - `weighted`: block-L2-normalized `[w_hist * norm(feats_hist), w_mag * norm(feats_mag)]` (27d).
- **Reproducibility**: `experiments/q4_numerical_experiment.py`; raw outputs in `runs/q4_numerical/clustering_comparison.json` and `runs/q4_numerical/pipeline_summary.json`.

---

## 1. Clustering & Cosine Similarity Results (inside StraTyper: `StandardScaler` + L2-norm)

In StraTyper (`utils.get_embeddings_index(..., scale=True)` + `sklearn.preprocessing.normalize(..., norm='l2')`), each feature dimension is standardized to zero mean and unit variance across the dataset's numerical columns before L2 normalization and `util.community_detection(..., threshold=0.75, min_community_size=2)`.

| Feature Mode | Dim | Value Communities (`@0.75`) | Combined Clusters (`name@0.75 ∩ value@0.75`) | Same-Column Cross-Table Cosine Similarities (Borough vs. Citywide) | Key Behavior |
| --- | --- | --- | --- | --- | --- |
| `both` (existing) | 27 | **0** | **0** | Students: `0.671`, Sections: `0.446`, Class Size: `0.408` | 20 noisy histogram dims outweigh 7 magnitude dims after `StandardScaler`; all similarities drop below `0.75`. |
| `histogram` | 20 | **1** | **0** | Students: `0.401`, Sections: `0.360`, Class Size: `0.309` | False cross-type merge within Borough (`Students` + `Sections`, sim `0.933`) because both are right-skewed counts; eliminated when intersected with name clusters. |
| `magnitude` | 7 | **3** | **3** | Students: `0.984`, Sections: `0.814`, Class Size: `1.000` | Cleanly recovers all **3** semantic pairs (`Students`, `Sections`, `Class Size`) with negative/low cross-column similarity (`-0.817` to `0.102`). |
| `weighted` (`0.50 / 0.50`) | 27 | **0** | **0** | Students: `0.574`, Sections: `0.632`, Class Size: `0.432` | Pre-scaling block L2-norm is undone by `StandardScaler` per-dimension variance equalization, so 20 histogram dims still dominate 7 magnitude dims. |

---

## 2. End-to-End StraTyper Pipeline & LLM-as-a-Judge Results

| Run Variant | `value_clusters` | Runtime (s) | Numerical Columns Annotated | Discovered Numerical Types | Numerical Annotations | Judge `Hits (NUM)` | Judge `Precision (NUM)` | Overall `Hits` / `Precision` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `both_t75` | `0.75` | 12.04 | **0 / 6** | `[]` | None | `None` | `None` | `0.400` / `0.182` |
| `histogram_t75` | `0.75` | 9.85 | **0 / 6** | `[]` | None | `None` | `None` | `0.600` / `0.550` |
| `magnitude_t75` | `0.75` | 14.36 | **6 / 6** | `['Class Size', 'Integer']` | `AVERAGE CLASS SIZE -> ['Class Size']`; `NUMBER OF STUDENTS / SEATS FILLED -> ['Integer']`; `NUMBER OF SECTIONS -> ['Integer']` | `0.333` | `0.333` | `0.500` / `0.538` |
| `weighted_50_50_t75` | `0.75` | 10.96 | **0 / 6** | `[]` | None | `None` | `None` | `0.300` / `0.150` |
| `histogram_t90` | `0.90` | 9.60 | **0 / 6** | `[]` | None | `None` | `None` | `0.400` / `0.278` |
| `weighted_50_50_t90` | `0.90` | 10.99 | **0 / 6** | `[]` | None | `None` | `None` | `0.400` / `0.182` |

---

## 3. Key Takeaways & Failure Analysis
1. **Why `both` failed on the pilot**: Because `get_embeddings_index` applies `StandardScaler` per dimension, every one of the 20 histogram bins gets equal variance to each of the 7 magnitude features. With only 2 tables of different sizes (658 vs. 154 rows), histogram bin densities vary enough between Borough and Citywide that the 20 histogram dimensions pull all pairwise cosine similarities below `0.75`, resulting in **0/6 numerical columns annotated**.
2. **Histogram-only failure mode**: `histogram` merged two semantically different columns in the same table (`NUMBER OF STUDENTS / SEATS FILLED` and `NUMBER OF SECTIONS`, cosine `0.933`) because both have right-skewed count distributions, while failing to match the same column across tables (`0.309`–`0.401`).
3. **Magnitude-only success & remaining limitation**: `magnitude` recovered all 3 semantic pairs (`0.984`, `0.814`, `1.000`) and enabled `6/6` numerical annotation coverage. However, the judge only accepted `Class Size` (`AVERAGE CLASS SIZE`) and rejected `Integer` for `NUMBER OF STUDENTS / SEATS FILLED` and `NUMBER OF SECTIONS` (`Hits (NUM) = 0.333`), showing that even with clean clustering, `qwen2.5:3b` still produced a generic syntactic label (`Integer`) for the count columns.
