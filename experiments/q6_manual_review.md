# Task 6: Manual Review of Sampled Columns (NYC-E Pilot)

## 1. Stratified Sample & Review Scope
Following Section 5 of `Big_Data_Project9_Proposal.pdf` and `README.md`, we manually reviewed a **stratified sample of 8 columns** from `2010-2011_Class_Size_-_Borough_Summary.csv` covering mixed-type textual columns, structured domain codes, categorical text, a singleton unclustered column, and both count and continuous numerical columns. We compared predictions from the two pilot runs in `runs/nyce_smoke/`:
- **Length baseline** (`original_length`): `sampling_type: length`, `number_of_samples_ctd: 10`, `qwen2.5:3b`
- **Q1 character-pattern** (`character_pattern_b10_s42`): `text_ctd_sampling_type: character_pattern`, `text_ctd_sample_budget: 10`, `ctd_sampling_seed: 42`, `qwen2.5:3b`

*(Note: the 8 Citywide Summary columns are identical in schema and predictions to their Borough Summary counterparts; `NUMBER OF SECTIONS` behaves identically to `NUMBER OF STUDENTS / SEATS FILLED` in both baseline and Q1 runs, receiving `None`.)*

---

## 2. Per-Column Manual Review

| Column (`Borough_Summary`) | Stratum | Ground-Truth Semantic Type(s) | Length Baseline (`original_length`) | Q1 Character-Pattern (`character_pattern_b10_s42`) | Manual Assessment (TP / FP / FN / Redundant) |
| --- | --- | --- | --- | --- | --- |
| `GRADE` | Mixed-type textual (`0K`, `01`–`09`, `0K-09`, `MS Core`) | `Grade Level` (or `Grade`) | `['Grade', 'Course Level', 'Age Group', 'Program Type']` | `['Grade', 'AgeRange', 'CourseLevel', 'ProgramType']` | **TP**: `Grade` (both). **FP**: `Course Level`/`CourseLevel`, `Age Group`/`AgeRange`, `Program Type`/`ProgramType`. **Redundant**: `Course Level` overlaps `Grade`. |
| `CORE COURSE (MS CORE and 9-12 ONLY)` | Multi-value textual (25 course names, e.g., `Integrated Algebra`) | `Course Name` | `['Course Level', 'Program Type']` | `['CourseLevel']` | **Missed (FN)**: `Course Name`. **FP**: `Course Level`/`CourseLevel`, `Program Type` (length). |
| `SERVICE CATEGORY(K-9* ONLY)` | Structured code textual (`12:1`, `12:1:1`, `15:1`, `6:1:1`, `8:1:1`) | `Student-Teacher Ratio` | `['Program Type']` | `['Grade', 'CourseLevel']` | **Missed (FN)**: `Student-Teacher Ratio`. **FP**: `Program Type` (length); `Grade`, `CourseLevel` (char-pattern). |
| `PROGRAM TYPE` | Abbreviated categorical (`GEN ED`, `CTT`, `G&T`, `SPEC ED`) | `Program Type` | `['Program Type']` | `['ProgramType']` | **TP**: `Program Type` / `ProgramType` (both exact). **No FP/FN**. |
| `CORE SUBJECT (MS CORE and 9-12 ONLY)` | Categorical textual (`ENGLISH`, `MATH`, `SCIENCE`, `SOCIAL STUDIES`) | `Academic Subject` | `['Course Level']` | `['CourseLevel']` | **Missed (FN)**: `Academic Subject`. **FP**: `Course Level` / `CourseLevel` (both). |
| `BOROUGH` | Singleton textual (`Brooklyn`, `Queens`, `Manhattan`, `Staten Island`, `Bronx`) | `NYC Borough` | `None` (unclustered) | `None` (unclustered) | **Missed (FN)**: `NYC Borough` (both; `min_cluster_size=2` prevents singleton clustering). |
| `NUMBER OF STUDENTS / SEATS FILLED` | Numerical count (integers `17`–`18,658+`) | `Student Count` / `Enrollment Count` | `None` | `None` | **Missed (FN)**: `Student Count` (both; numerical columns unclustered in `both` mode). |
| `AVERAGE CLASS SIZE` | Numerical continuous (floats `18.6`–`24.8`) | `Average Class Size` | `None` | `None` | **Missed (FN)**: `Average Class Size` (both; numerical columns unclustered in `both` mode). |

---

## 3. Human-Verified Metrics (Computed via `experiments/q6_manual_review.py`)

| Method | Columns Reviewed | Annotated | Hits | Hit Rate | TP | FP | FN | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `original_length` | 8 | 5 | 2 | `0.250` | 2 | 7 | 6 | `0.222` | `0.250` | `0.235` |
| `character_pattern_b10_s42` | 8 | 5 | 2 | `0.250` | 2 | 7 | 6 | `0.222` | `0.250` | `0.235` |

### Remaining 9 Pilot Columns (Complete Coverage Check)
- **8 Citywide Summary mirrors**: Identical predictions and errors to the 8 Borough Summary counterparts (`GRADE`, `PROGRAM TYPE`, `CORE SUBJECT`, `CORE COURSE`, `SERVICE CATEGORY`, plus 3 unannotated numerical columns).
- **1 additional Borough numerical column** (`NUMBER OF SECTIONS`, ground truth `Section Count`): missed (`None`) by both `original_length` and `character_pattern_b10_s42`.

---

## 4. Key Findings & Failure Analysis
1. **Missed labels (6/8 columns in sample; 13/17 across full pilot)**:
   - **Numerical columns (6/6 missed)**: Neither pilot run annotated any numerical column because `both` numerical features fail to form clusters at `value_clusters: 0.75` (see Task 4 results).
   - **Singleton column (`BOROUGH`)**: Appears in only one table, so `min_cluster_size: 2` excludes it from CTD and Stage 2 CCTA has no `Borough` seed type to propagate.
   - **Coarse label collapse (`CORE SUBJECT`, `CORE COURSE`, `SERVICE CATEGORY`)**: `qwen2.5:3b` collapsed distinct educational semantics onto `Course Level` / `Program Type` rather than discovering `Academic Subject`, `Course Name`, or `Student-Teacher Ratio`.
2. **Incorrect & Redundant labels**:
   - `GRADE` received 4 labels (`Grade`, `Course Level`, `Age Group`, `Program Type`), of which 3 are false positives and `Course Level` is semantically redundant/overlapping with `Grade`.
   - `character_pattern_b10_s42` emitted CamelCase formatting (`AgeRange`, `CourseLevel`, `ProgramType`) rather than space-separated names (`Program Type`), creating syntactic variants for the same concept.
3. **LLM-as-a-Judge (`qwen2.5:3b`) vs. Manual Review Discrepancies** (in `runs/nyce_smoke/original_length/logs_judge.jsonl`):
   - **False rejection on `PROGRAM TYPE`**: Both methods predicted the exact ground-truth type (`Program Type` / `ProgramType`), yet the automated judge marked `"program type": "incorrect"` in both tables.
   - **Inconsistent judgment on `GRADE`**: On identical column values, the judge marked `"grade": "correct"` in Borough Summary, but marked `"grade": "incorrect"` and `"age group": "correct"` in Citywide Summary.
