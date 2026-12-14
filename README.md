# ML Screening of Non-Toxic Magnetic Inorganic Oxides

Computational materials science project investigating machine learning for the pre-screening of likely magnetically ordered and non-toxic inorganic oxides from chemical composition (Magpie) and local 3D crystal structure, based on DFT calculations from the **Materials Project** (`DB 2026.09.28`, $E_{\text{hull}} \le 0.10\text{ eV/atom}$, CC BY 4.0).

**Project status:** Stage 1 (notebooks `01`–`04`) is complete and submitted for review. All notebooks execute cleanly top-to-bottom (`Restart & Run All`) on `Python 3.12.9` (`2026-12-13`); tracked artifacts in `datasets/` and `results/` correspond to that run.

---

## Table of Contents

1. [Objective & Key Stage 1 Findings](#1-objective--key-stage-1-findings)
2. [Data Collection & Filtering Funnel (`01_data_collection.ipynb`)](#2-data-collection--filtering-funnel-01_data_collectionipynb)
3. [Compositional Baselines & Strict Splits (`02_magpie_baselines.ipynb`)](#3-compositional-baselines--strict-splits-02_magpie_baselinesipynb)
4. [3D Structure Features & Leakage Diagnostics (`03_structure_leakage.ipynb`)](#4-3d-structure-features--leakage-diagnostics-03_structure_leakageipynb)
5. [OOF Ranking, Top-50 Shortlist, Reference Oxides & Error Analysis (`04_ranking_and_errors.ipynb`)](#5-oof-ranking-top-50-shortlist-reference-oxides--error-analysis-04_ranking_and_errorsipynb)
6. [Scientific Caveats & Limitations](#6-scientific-caveats--limitations)
7. [Repository Structure & Reproducibility](#7-repository-structure--reproducibility)
8. [Stage 2 Roadmap (`05_...`)](#8-stage-2-roadmap-05_)
9. [References](#9-references)

---

## 1. Objective & Key Stage 1 Findings

- **Research question:** Can chemical composition and local crystal geometry be used to prioritize non-toxic inorganic oxides that are likely ferro-/ferrimagnetically ordered (`FM`/`FiM`) for downstream DFT verification and experimental synthesis?
- **Target labels (DFT-computed, Materials Project):**
  - Primary target: `target_ferro` (`FM` + `FiM` = `1` vs. `AFM` + `NM` = `0`).
  - Secondary target (evaluated in `02`): `target_any_magnetic` (`FM` + `FiM` + `AFM` = `1` vs. `NM` = `0`).
  - **Key strict metric:** `ROC-AUC (FM+FiM vs AFM, open-shell)` evaluated strictly on magnetically ordered oxides containing an open $d/f$-shell ion (`n = 7,631`: `6,907 FM+FiM` vs. `724 AFM`).
- **Pre-specified main Stage 1 model:** **`A3 (M + G) + Random Forest`** (`116` active Magpie compositional descriptors + `19` intensive local 3D descriptors, strictly excluding space-group symmetry `S` and extensive unit-cell parameters `E`).

**Summary of Stage 1 results:**
- The model reliably separates `FM+FiM` oxides from non-magnetic (`NM`) ones (`GroupKFold(chemsys)` `ROC-AUC (all) = 0.9419 ± 0.0050`, `PR-AUC = 0.9433 ± 0.0034`, `ROC-AUC (open-shell) = 0.8977 ± 0.0059`), but **separates `FM+FiM` from `AFM` substantially more weakly** (`AUC (FM+FiM vs AFM, open-shell) = 0.7364 ± 0.0097` under `GroupKFold(chemsys)` and `0.6905 ± 0.1237` macro-average under strict `LOEO`).
- Leakage diagnostics (`03`) confirm that **extensive cell geometry (`E`) carries a strong signal for `FM+FiM vs AFM`** (`A7 RF = 0.7442`, `A8 RF = 0.7593` 5-fold mean; triggering `3` of the `6` leakage red flags in `F1` and `F2`), consistent with DFT magnetic supercell artifacts for `AFM` entries in Materials Project. **Symmetry (`S`) also triggers `3` of the `6` leakage red flags** (`A4`, `S` only: `AUC (FM+FiM vs AFM) = 0.6043` 5-fold mean, close to the non-ML baseline `0.6105`; `A5 LR` gain `+0.0405`); accordingly, both `E` and `S` are excluded from the main model.
- In out-of-fold (OOF) ranking (`04`), only **`2/4` pre-specified primary comparisons** are statistically significant (both against `mag_ion_atomic_frac`; nominal 95% CIs from `500` `chemsys`-cluster bootstrap resamples, unadjusted for multiplicity); **`A3 RF` shows no statistically significant `EF@K` advantage over composition-only `A1 RF`**. The strongest non-ML baseline (`mean_GSmagmom`) reaches `EF@10% = 1.71` vs. `1.83` for `A3 RF` (`ΔEF = +0.13 [+0.09, +0.17]`, exploratory). For bottom-$K$ `AFM` detection, `A3 RF` is at random level at `K = 1%` (`EF = 0.97`) with modest enrichment at `K = 5%–20%` (`EF = 1.82 / 2.24 / 2.20` vs. theoretical ceiling `10.5 / 10.0 / 5.0`); `mag_ion_atomic_frac` shows only weak non-monotonic enrichment at `10%–20%` (`EF = 1.38 / 1.35`), while `mean_GSmagmom` and both reversed non-ML baselines stay below random (`EF < 1`) at all four cutoffs (`1%`, `5%`, `10%`, `20%`).
- Retrospective screening of thermodynamically stable phases ($E_{\text{hull}} = 0$) with a label-free paramagnet filter (`R1–R4`) yields a primary non-toxic **`clean`-only Top-50** with `Precision@50 = 0.9400` (`47/50`) and an overall Top-50 with `Precision@50 = 1.0000` (`50/50`, though only `21/50` belong to the `clean` tier). High precision reflects an **interpolation regime** (`92–94%` cross-fold $d$-metal analogs) and a broad tie plateau.

---

## 2. Data Collection & Filtering Funnel (`01_data_collection.ipynb`)

- **Data source:** Materials Project DFT (`mp_db_version = 2026.09.28`, $E_{\text{hull}} \le 0.10\text{ eV/atom}$, `deprecated = False`; licensed under **CC BY 4.0**, Jain et al., 2013).
- **Curation & deduplication pipeline:**
  1. `50,959` MP documents → excluded `3,227` entries with `ordering = Unknown` and `11` elemental phases → **`47,721`** raw records (`datasets/oxides_raw_v0.csv.gz`, local only).
  2. Polymorph deduplication by `reduced_formula` with deterministic sorting by `["energy_above_hull", "material_id"]` → **`31,282`** unique compositions (`datasets/oxides_dataset_v0.csv`, `34` columns).
  3. **Rule-based toxicity filter (no ML):** bans toxic elements (`As, Be, Cd, Hg, Os, Pb, Sb, Se, Te, Tl`) and radioactive elements (`Pm, Tc`, and all $Z \ge 84$); assigns actual Cr oxidation states from 3D structures via `BVAnalyzer` with a conservative `oxi_state_guesses` fallback (threshold $\ge 4.5$; excluded `307 / 1,454`: `172` Cr(VI), `132` Cr(V), `3` unresolved). Non-toxic compositions: **`25,128`** (`80.3%`).
  4. **Soft practicality flags (non-banning):** `CAUTION_ELEMENTS = {"Ni", "Co", "Ba"}` (`Ni, Co` flagged for sensitization/biocompatibility and toxicity concerns; `Ba` flagged for soluble-salt toxicity but retained to keep technologically important barium ferrites such as $\text{BaFe}_{12}\text{O}_{19}$), `SCARCE_ELEMENTS = {"Ru", "Ir"}` (scarcity, cost, and volatile toxic oxides). `element_risk_tier` (`element_practicality_score`): `clean` (`1.00`), `caution_Ni_Co_Ba` (`0.70`), `scarce_Ru_Ir` (`0.50`), `caution_and_scarce` (`0.35`).
  5. Exclusion of non-oxide anions (`NON_OXIDE_ANIONS`: `H, C, N, P, S, F, Cl, Br, I`; silicates and borates retained as complex oxides) and `2` remaining noble-gas oxides (`20` flagged across all `31,282` compositions) → **ML-ready dataset `include_in_ml == True`: `13,048` pure non-toxic oxides** (`5,747` unique `chemsys`, `2,799` thermodynamically stable at $E_{\text{hull}} = 0$).

| Subset within `include_in_ml` (`n = 13,048`) | Count | Notes |
| --- | ---: | --- |
| DFT `ordering`: `FM` / `FiM` / `AFM` / `NM` | `6,186` / `842` / `724` / `5,296` | `target_ferro = 1`: **`7,028`** (`53.86%`) |
| Risk tiers: `clean` / `caution_Ni_Co_Ba` / `scarce_Ru_Ir` / `caution_and_scarce` | `9,279` / `3,274` / `304` / `191` | `clean` accounts for `71.1%` of the ML subset |
| `has_open_shell_ion == True` (open $d/f$ shell) | `9,537` | Valid strictly within `include_in_ml`; `target_ferro = 6,907` (`72.42%`) |
| `open_shell_mag_mask` (`FM+FiM` vs. `AFM`, open-shell) | `7,631` | `FM+FiM = 6,907` (`90.51%`), `AFM = 724` (`9.49%`) |
| `is_label_anomaly == True` (magnetic without open $d/f$ shell) | `121` | `119 FM`, `2 FiM`; flagged and retained for sensitivity analysis |
| Polymorph-ambiguous (`n_distinct_orderings > 1`) | `838` | `559` conflict specifically on `target_ferro` |

- **Column contract (`datasets/column_groups.json`):** partitions all `34` columns into `5` strict groups (`id`, `label_never_feature`, `dft_derived_not_feature`, `symmetry_for_leakage_test`, `scope_and_toxicity_flags`) to prevent label and DFT-derived feature leakage.
- **`ordering = Unknown` loss audit (`results/dropped_unknown_ordering.csv`):** dropped entries lack site-projected magnetic moments (`num_magnetic_sites = 0`). Among pure non-banned oxides, `1,272` formulas were dropped, including `959` stable ($E_{\text{hull}} = 0$) entries: **`657`** are completely absent from `v0` (including `NiO`, `Cr2O3`, `CoO`), and for **`302`** the ground-state polymorph was dropped leaving a metastable polymorph (e.g., $\alpha\text{-Fe}_2\text{O}_3$ `mp-19770` was dropped, leaving `mp-565814` `FM` at $E_{\text{hull}} = 0.071\text{ eV/atom}$).

![Dataset overview and filtering funnel](figures/01_dataset_overview.png)

---

## 3. Compositional Baselines & Strict Splits (`02_magpie_baselines.ipynb`)

- **Features:** `132` Magpie compositional descriptors (`matminer`, Ward et al., 2016, 2018; `0` failed compositions, `0` NaNs), `16` constant features dropped → **`116` active features** (`results/magpie_feature_columns.json`). `MAG_CANDIDATES` (`42` $d/f$-block elements, including `Ag` and `Au`) is verified via `assert` against `has_mag_candidate_element`. `mag_ion_atomic_frac` is **excluded** from feature matrix `X` and used solely as a non-ML baseline.
- **Validation protocols (`RANDOM_STATE = 42`):**
  1. 5-fold `GroupKFold(chemsys)` (fold sizes `[2610, 2610, 2610, 2609, 2609]`).
  2. 5-fold `Element-Cluster` (complete-linkage Jaccard clustering on element sets, `t = 0.85`, `271` clusters, max cluster `2.1%` — moderate distribution shift, weaker than `LOEO`).
  3. `Leave-One-Element-Out (LOEO)` across `9` magnetic metals (`Fe, Mn, Co, Ni, Cr, V, Ti, Cu, Gd`) with `500×` `chemsys`-cluster bootstrap 95% confidence intervals.
- **Models:** 2 non-ML baselines (fixed physical threshold `> 0.0`) + `LogisticRegression(max_iter=1000, class_weight="balanced")` and `RandomForestClassifier(n_estimators=150, class_weight="balanced")` with `SimpleImputer(median)` (and `StandardScaler` for LR) strictly inside `Pipeline`.

| Validation Split | Model (`target_ferro`, `n = 13,048`) | ROC-AUC (all) | ROC-AUC (open-shell) | AUC (FM+FiM vs AFM, open-shell) |
| --- | --- | :---: | :---: | :---: |
| `GroupKFold(chemsys)` | `MagpieData mean GSmagmom` (non-ML) | `0.7445 ± 0.0090` | `0.7038 ± 0.0062` | `0.4954 ± 0.0110` |
| `GroupKFold(chemsys)` | `mag_ion_atomic_frac` (non-ML) | `0.7174 ± 0.0146` | `0.5512 ± 0.0197` | `0.6105 ± 0.0105` |
| `GroupKFold(chemsys)` | Logistic Regression | `0.8568 ± 0.0099` | `0.7755 ± 0.0124` | `0.5576 ± 0.0123` |
| `GroupKFold(chemsys)` | **Random Forest** | **`0.9352 ± 0.0050`** | **`0.8875 ± 0.0046`** | **`0.7105 ± 0.0079`** |
| `Element-Cluster (Jaccard)` | Logistic Regression | `0.8515 ± 0.0139` | `0.7683 ± 0.0180` | `0.5549 ± 0.0319` |
| `Element-Cluster (Jaccard)` | Random Forest | `0.9280 ± 0.0059` | `0.8775 ± 0.0189` | `0.6946 ± 0.0205` |
| `LOEO` (macro across 9 metals, `ddof=1`) | Logistic Regression | `0.6822 ± 0.0917` | `0.6587 ± 0.0780` | `0.6230 ± 0.1227` |
| `LOEO` (macro across 9 metals, `ddof=1`) | Random Forest | `0.7543 ± 0.0619` | `0.7323 ± 0.0394` | `0.6793 ± 0.1140` |

- On the secondary target `target_any_magnetic` (`GroupKFold(chemsys)`): `RF` achieves `0.9727 ± 0.0057` (`open-shell`: `0.9632 ± 0.0086`), `LR` achieves `0.9093 ± 0.0137` (`0.8842 ± 0.0195`).
- Under `LOEO` (RF) on `FM+FiM vs AFM`, 95% CIs for `Ti` (`0.4483 [0.375, 0.507]`) and `Cu` (`0.5660 [0.461, 0.672]`) span `0.5`; `Gd` (`0.6723 [0.526, 0.832]`) is noisy due to only `7` `AFM` entries.
- **Sensitivity check (`results/magpie_sensitivity_check.csv`, 5 slices):** excluding the `121` label anomalies and polymorph-ambiguous compositions (including the 5th slice on `12,489` compositions without `target_ferro`-conflicting polymorphs) shifts `AUC (FM+FiM vs AFM)` by only `-0.0027` to `+0.0025`.

![Compositional baselines and Magpie RF feature importance](figures/02_magpie_baselines.png)
![Split comparison and LOEO across 9 magnetic metals](figures/02_magpie_splits_loeo.png)

---

## 4. 3D Structure Features & Leakage Diagnostics (`03_structure_leakage.ipynb`)

All 3D descriptors are computed from the local structure cache `datasets/structures_v0.json.gz` (`13,048` ordered structures, `0` featurization failures, `pymatgen`, Ong et al., 2013) and evaluated on the identical 5 `fold_chemsys` splits:
- **`M` (`116`):** active Magpie compositional descriptors.
- **`G` (`19` intensive local 3D descriptors):** `density`, `vol_per_atom`, M–O coordination numbers and bond lengths (`mo_cn_*`, `mo_len_*`, `mo_distortion_mean`, cutoff `max_mo_bond = 3.0 Å`), M–M neighbor distances and counts (`mm_dist_min`, `mm_dist_nn_mean`, `mm_count_4p5_mean`, cutoffs `5.0 / 4.5 Å`), bridging oxygen fraction, and M–O–M superexchange angles (`frac_o_bridging`, `mom_angle_*`).
- **`S` (`2`, leakage ablations `A4–A6` only):** `spacegroup_number`, `crystal_system` (one-hot encoded inside `ColumnTransformer`).
- **`E` (`6`, supercell leakage tests `A7–A8` only):** extensive unit-cell parameters (`struct_nsites`, `struct_volume`, `struct_lat_a/b/c`, `struct_n_mag_sites`) recomputed directly from `Structure`.
- Block `O` (ionic radii / Goldschmidt tolerance factor, `A9`) and `target_any_magnetic` for 3D features are intentionally deferred to Stage 2.

### 4.1 Feature-Block Ablations `A1–A8` (`GroupKFold(chemsys)`, `target_ferro`, `results/structure_ablation_summary.csv`)

Values are reported as 5-fold `mean ± std` (`ddof=0`).

| Ablation | Blocks (`n` features) | Model | ROC-AUC (all) | PR-AUC (all) | ROC-AUC (open-shell) | AUC (FM+FiM vs AFM, open-shell) |
| --- | --- | --- | :---: | :---: | :---: | :---: |
| `A1` | `M` (`116`) | LR / RF | `0.8568 ± 0.0099` / `0.9352 ± 0.0050` | `0.8703` / `0.9357` | `0.7755` / `0.8875` | `0.5576 ± 0.0123` / `0.7105 ± 0.0079` |
| `A2` | `G` (`19`) | LR / RF | `0.7621 ± 0.0107` / `0.8867 ± 0.0083` | `0.7562` / `0.8983` | `0.6523` / `0.8204` | `0.5615 ± 0.0245` / `0.6900 ± 0.0138` |
| **`A3` (main)** | **`M+G` (`135`)** | LR / **RF** | `0.8666 ± 0.0097` / **`0.9419 ± 0.0050`** | `0.8772` / **`0.9433`** | `0.7817` / **`0.8977`** | `0.5708 ± 0.0182` / **`0.7364 ± 0.0097`** |
| `A4` *(test `S`)* | `S` (`2`) | LR / RF | `0.6486 ± 0.0106` / `0.6479 ± 0.0093` | `0.6660` / `0.6630` | `0.6522` / `0.6524` | `0.6030 ± 0.0210` / `0.6043 ± 0.0210` |
| `A5` *(test `S`)* | `M+S` (`118`) | LR / RF | `0.8626 ± 0.0097` / `0.9352 ± 0.0044` | `0.8786` / `0.9366` | `0.7901` / `0.8881` | `0.5981 ± 0.0041` / `0.7141 ± 0.0092` |
| `A6` *(test `S`)* | `M+G+S` (`137`) | LR / RF | `0.8708 ± 0.0090` / `0.9413 ± 0.0044` | `0.8823` / `0.9436` | `0.7929` / `0.8969` | `0.5989 ± 0.0090` / `0.7345 ± 0.0070` |
| `A7` *(test `E`)* | `E` (`6`) | LR / RF | `0.7491 ± 0.0135` / `0.8388 ± 0.0057` | `0.7522` / `0.8554` | `0.6210` / `0.7698` | `0.5861 ± 0.0105` / **`0.7442 ± 0.0209`** |
| `A8` *(test `E`)* | `M+E` (`122`) | LR / RF | `0.8617 ± 0.0109` / `0.9428 ± 0.0039` | `0.8774` / `0.9465` | `0.7818` / `0.9032` | `0.5809 ± 0.0112` / **`0.7593 ± 0.0035`** |

> On pooled OOF predictions (`results/oof_structure.csv`), the main **`A3 RF`** model yields `ROC-AUC (all) = 0.9421`, `ROC-AUC (open-shell) = 0.8977`, and `AUC (FM+FiM vs AFM, open-shell) = 0.7356`.

### 4.2 Macro-Averaged `LOEO` Summary (Random Forest, 9 Metals, `results/structure_loeo_summary.csv`)

| Ablation | ROC-AUC (all), mean ± std (`ddof=1`) | PR-AUC (all) | ROC-AUC (open-shell) | AUC (FM+FiM vs AFM, open-shell) |
| --- | :---: | :---: | :---: | :---: |
| `A1 (M)` | `0.7543 ± 0.0619` | `0.9309 ± 0.0461` | `0.7323 ± 0.0394` | `0.6793 ± 0.1140` |
| **`A3 (M+G)`** | **`0.7622 ± 0.0815`** | **`0.9343 ± 0.0483`** | **`0.7397 ± 0.0685`** | **`0.6905 ± 0.1237`** |
| `A5 (M+S)` | `0.7556 ± 0.0702` | `0.9312 ± 0.0469` | `0.7330 ± 0.0498` | `0.6823 ± 0.1178` |
| `A6 (M+G+S)` | `0.7626 ± 0.0896` | `0.9359 ± 0.0451` | `0.7399 ± 0.0766` | `0.6934 ± 0.1235` |

### 4.3 Pre-Specified Leakage Tests (`results/symmetry_leakage_flags.csv`)

Out of `39` checks, **`6` red flags triggered** (`2` in `F1` and `4` in `F2` — `3` for `S` and `3` for `E`):

| Flag | Test Definition | Observed Result | Status |
| --- | --- | --- | --- |
| **`F1`** | Paired fold gain (`mean_delta > max(2·std_ref, 0.01)`) for `A5 vs A1`, `A6 vs A3`, `A8 vs A1` | Triggered on `FM+FiM vs AFM` for **`A5 vs A1 (LR)`** (`+0.0405 > 0.0245`) and **`A8 vs A1 (RF)`** (`+0.0488 > 0.0157`). Not triggered for `RF A5 vs A1` (`+0.0035`) or `RF A6 vs A3` (`-0.0019`). | **2 / 12 triggered (`red_flag`)** |
| **`F2`** | Standalone signal of `A4 (S)` and `A7 (E)` on `FM+FiM vs AFM` (`ci_low > 0.55` or `auc > 0.6105`) | Triggered in all 4 cases: `A4 LR = 0.6017 [0.5776, 0.6245]`, `A4 RF = 0.6027 [0.5785, 0.6258]`, `A7 LR = 0.5845 [0.5607, 0.6114]`, **`A7 RF = 0.7429 [0.7240, 0.7620]`**. | **4 / 4 triggered (`red_flag`)** |
| **`F3`** | Within-crystal-system `A6 − A3` (RF OOF) across 6 systems with `n_afm >= 30` (Hexagonal skipped: `n_afm = 13`) | `Δ` ranges from `-0.0147` (`Cubic`) to `+0.0133` (`Triclinic`); threshold `\|diff\| > 0.05` never reached. | `0 / 6` triggered |
| **`F3b`** | Separate 5-fold `GroupKFold(chemsys)` RF within each crystal system (`A3 − A1`) | `A3` beats `A1` in all 6 systems (`+0.0122` to `+0.0417`); 95% CI strictly `> 0` in `Cubic` (`+0.0417`), `Monoclinic` (`+0.0298`), and `Tetragonal` (`+0.0268`). No degradation, though validation threshold `+0.05` not exceeded. | `0 / 6` `red_flag`, `0 / 6` `validation` |
| **`F4`** | Grouped test-fold permutation importance (`5 folds × 5 repeats`, `results/structure_rf_importance.csv`) | In `A6` (`FM+FiM vs AFM`): `Other_Magpie = 0.2149`, `G = 0.1346`, `GSmagmom = 0.0502`, `S = 0.0085` (rank 4). In `A8`: `Other_Magpie = 0.2509`, `E = 0.0942` (rank 2, `37.6%` of leader), `GSmagmom = 0.0700`. | `0 / 4` triggered |
| **`D1`** | RF trained strictly on binary NaN indicators of Block `G` (`open_shell_mag_mask`) | `AUC (FM+FiM vs AFM) = 0.5228 [0.4985, 0.5468]` (`< 0.55`); `0` featurization errors. | `0 / 1` triggered |

**Why `A8 (M+E)` is rejected as the main model despite higher AUC (`0.7593` vs. `0.7364`):**
- Just `6` extensive unit-cell features (`A7 RF`, with zero composition or bonding information) reach `0.7429` on `FM+FiM vs AFM` (pooled OOF) — higher than `A3 RF` (`0.7356` pooled OOF) — and adding `E` to `M` yields a `+0.0488` jump (`F1`). This aligns with DFT supercell construction artifacts for `AFM` phases in Materials Project rather than transferable magnetic physics.
- Non-triggering of `F4` **does not refute** `F1/F2`: grouped permutation importance is attenuated under feature collinearity, yet `E` already ranks 2nd on `FM+FiM vs AFM` (`0.0942`, `37.6%` of the leading group). Meanwhile, the `A3 − A1` improvement persists within every crystal system (`F3b`, `results/structure_by_crystal_system.csv`) and across `struct_nsites` quartiles.

![3D structure ablations A1–A8](figures/03_structure_ablation.png)
![Symmetry S and extensive cell-geometry E leakage diagnostics](figures/03_symmetry_leakage.png)

---

## 5. OOF Ranking, Top-50 Shortlist, Reference Oxides & Error Analysis (`04_ranking_and_errors.ipynb`)

### 5.1 OOF Ranking & 4 Pre-Specified `primary` Comparisons (`results/ranking_enrichment_summary.csv`)

OOF verification of `oof_rf_A3_ferro` matched `structure_ablation_summary.csv` to within `<= 1.11e-16`. All nominal 95% CIs use `500` `chemsys`-cluster bootstrap resamples (`RANDOM_STATE = 42`), **unadjusted for multiplicity**.

**Outcome of the 4 pre-specified `primary` comparisons (`A3 RF − comparator`):** only **`2/4`** are statistically significant (both against `mag_ion_atomic_frac`; **no statistically significant gain for `A3 RF` over `A1 RF`**):
- `all / top_k_ferro / 10%` vs. `A1 RF`: `ΔEF = +0.0071 [-0.0021, +0.0193]` — **not significant**.
- `all / top_k_ferro / 10%` vs. `mag_ion_atomic_frac`: `ΔEF = +0.4439 [+0.3755, +0.5194]` — **significant**.
- `open_shell_mag_mask / bottom_k_afm / 5%` vs. `A1 RF`: `ΔEF = +0.2759 [-0.1976, +0.5571]` — **not significant**.
- `open_shell_mag_mask / bottom_k_afm / 5%` vs. `mag_ion_atomic_frac`: `ΔEF = +0.9933 [+0.3407, +1.4561]` — **significant**.

| Task & Population (`EF_max`) | Model | EF `[95% CI]` | Precision | Recall | Tied at Cutoff |
| --- | --- | :---: | :---: | :---: | ---: |
| `all / top-10%` (`k = 1,305`, `EF_max = 1.8566`) | **`A3 RF`** | **`1.8338 [1.7762, 1.8992]`** | `0.9877` | `0.1834` | `165` |
| `all / top-10%` | `A1 RF` | `1.8267 [1.7671, 1.8934]` | `0.9839` | `0.1827` | `183` |
| `all / top-10%` | `A3 LR` | `1.7840 [1.7229, 1.8509]` | `0.9609` | `0.1784` | `1` |
| `all / top-10%` | `mean_GSmagmom` | `1.7072 [1.6480, 1.7694]` | `0.9195` | `0.1707` | `29` |
| `all / top-10%` | `mag_ion_atomic_frac` | `1.3899 [1.3239, 1.4576]` | `0.7487` | `0.1390` | `463` |
| `in_magnetic_ion_subset / top-10%` (`k = 954`, `EF_max = 1.3808`) | **`A3 RF`** | **`1.3663 [1.3378, 1.3942]`** | `0.9895` | `0.1367` | `197` |
| `in_magnetic_ion_subset / top-10%` | `A1 RF` | `1.3591 [1.3305, 1.3845]` | `0.9843` | `0.1359` | `178` |
| `open_shell_mag_mask / bottom-1% AFM` (`k = 76`, `EF_max = 10.54`) | **`A3 RF`** | `0.9708 [0.2856, 1.5308]` | `0.0921` | `0.0097` | `8` |
| `open_shell_mag_mask / bottom-5% AFM` (`k = 382`, `EF_max = 10.54`) | **`A3 RF`** | **`1.8211 [1.3337, 2.1945]`** | `0.1728` | `0.0912` | `22` |
| `open_shell_mag_mask / bottom-5% AFM` | `A1 RF` | `1.5451 [1.2390, 1.9768]` | `0.1466` | `0.0773` | `16` |
| `open_shell_mag_mask / bottom-5% AFM` | `A3 LR` | `0.8002 [0.5343, 1.0510]` | `0.0759` | `0.0401` | `1` |
| `open_shell_mag_mask / bottom-5% AFM` | `mean_GSmagmom` *(rev: `0.4139`)* | `0.5518 [0.3254, 0.8502]` | `0.0524` | `0.0276` | **`2,528`** |
| `open_shell_mag_mask / bottom-5% AFM` | `mag_ion_atomic_frac` *(rev: `0.6898`)* | `0.8278 [0.5089, 1.2441]` | `0.0785` | `0.0414` | `38` |
| `open_shell_mag_mask / bottom-10% AFM` (`k = 763`, `EF_max = 10.00`) | **`A3 RF`** | **`2.2379 [1.9129, 2.5676]`** | `0.2123` | `0.2238` | `31` |
| `open_shell_mag_mask / bottom-10% AFM` | `A3 LR` | `0.7460 [0.5601, 0.9580]` | `0.0708` | `0.0746` | `1` |
| `open_shell_mag_mask / bottom-10% AFM` | `mag_ion_atomic_frac` *(rev: `0.5940`)* | `1.3814 [1.1512, 1.6608]` | `0.1311` | `0.1381` | `329` |
| `open_shell_mag_mask / bottom-20% AFM` (`k = 1,526`, `EF_max = 5.00`) | **`A3 RF`** | **`2.2033 [2.0087, 2.4030]`** | `0.2090` | `0.4406` | `45` |
| `open_shell_mag_mask / bottom-20% AFM` | `mag_ion_atomic_frac` *(rev: `0.5733`)* | `1.3538 [1.2080, 1.5702]` | `0.1284` | `0.2707` | `197` |

- Top-$K$ ferro enrichment saturates near the theoretical ceiling on both `all` (`EF_max = 1.8566`; at `K = 50` and `K = 100`, `A3 RF` reaches `Precision = 1.0000` with `225` phases tied at `1.0`) and `in_magnetic_ion_subset` (`EF_max = 1.3808`, `A3 RF EF@10% = 1.3663`). At `all / top-10%`, the exploratory difference `A3 RF − mean_GSmagmom` is `ΔEF = +0.1266 [+0.0932, +0.1714]`.
- **AFM takeaway:** **`A3 RF` is at random level at `K = 1%` (`EF = 0.97`) and achieves modest enrichment at `K = 5%–20%` (`EF = 1.82 / 2.24 / 2.20` vs. theoretical ceilings `10.54 / 10.00 / 5.00`), whereas `A3 LR` performs significantly below random at `bottom-10%` (`0.75 [0.56, 0.96]`). `mag_ion_atomic_frac` shows only weak non-monotonic enrichment at `K = 10%` (`1.38`) and `20%` (`1.35`) (`0.00` at `1%`, `0.83` at `5%`), whereas `mean_GSmagmom` (cutting across a `2,528`-entry tie plateau) and both reversed non-ML baselines (`mean_GSmagmom_rev`, `mag_ion_atomic_frac_rev`) yield `EF < 1` at all four cutoffs (`K = 1%, 5%, 10%, 20%`).**

![OOF enrichment curves EF@K and bottom-K AFM detection](figures/04_ranking_enrichment.png)

### 5.2 Retrospective Top-50 Stable Candidates ($E_{\text{hull}} = 0$) & Paramagnet Filter `R1–R4`

A label-free physical filter against likely paramagnets was applied to all `2,799` thermodynamically stable phases ($E_{\text{hull}} = 0$):
- `R1`: `has_open_shell_ion == True` (`1,078` failed),
- `R2`: `mag_ion_atomic_frac >= 0.10` (`827` failed),
- `R3`: `mm_dist_min` not NaN within `5.0 Å` (`953` failed),
- `R4`: `frac_o_bridging > 0` (`1,202` failed).

In total, `1,498 / 2,799` phases were filtered out (`results/paramagnet_filtered_out.csv`); `1,301` passed → `1,044` unique `chemsys` (of which `595` have `element_risk_tier == "clean"`).

- **Primary shortlist for the non-toxic objective — `clean`-only Top-50 (`results/top50_stable_candidates_clean.csv`):** **`Precision@50 = 0.9400` (`47/50`)** (`45 FM`, `2 FiM`, `3 AFM`, `0 NM`: `NaFe(SiO3)2` `mp-21867`, `Fe2SiO4` `mp-20313`, `NaMnVO4` `mp-1193468`; `18/50` match the `^mp-12\d{5}$` ID heuristic); cross-fold $d$-analog share is **`92.0%`** (median `10.5`); excluding `f-in-core` lanthanides (`MPRelaxSet`) would drop `1/50` candidate below `R2 = 0.10`.
- **Overall Top-50 (`results/top50_stable_candidates.csv`):** `Precision@50 = 1.0000` (`49 FM`, `1 FiM` — `mp-1287594 Ca2CoIrO6`; `0` anomalies, `2` `label_ambiguous`: `mp-761940`, `mp-1287594`), but only **`21/50` are `clean`** (`16` `caution_Ni_Co_Ba`, `11` `caution_and_scarce`, `2` `scarce_Ru_Ir`); `27/50` match the `^mp-12\d{5}$` ID heuristic (a proxy for theoretical DFT-relaxed entries without experimental synthesis confirmation, to be verified via the MP `theoretical` flag in Stage 2). Excluding `f-in-core` lanthanides would drop `0/50` below `R2 = 0.10`.
- **High-scoring stable `AFM` audit (`Li2Mn3CoO8`, `mp-1287701`):** only `1` stable `AFM` phase scores `>= 0.9867` (the Top-50 cutoff) — `mp-1287701` (`score = 0.9933`, `Co-Li-Mn-O`, tier `caution_Ni_Co_Ba`). It passes `R1–R4`, but loses `chemsys` deduplication to `mp-761940` (`Li2MnCo3O8`, `FM`, `score = 1.0000`) in the overall Top-50 and is excluded from the `clean`-only Top-50 by its risk tier.
- **Same post-filter pool (`R1–R4`, deduplicated by `chemsys`):** `A3 RF = 1.00` (`50/50`), `A1 RF = 0.98` (`49/50`, overlap `29/50` — 1-item difference, no significance claimed), `mean_GSmagmom = 0.84` (`42/50`, overlap `7/50`), `mag_ion_atomic_frac = 0.74` (`37/50`, overlap `2/50`).
- **Tie plateau & interpolation regime:** `18` unique `chemsys` are tied at exactly `1.0000` and `52` at `>= 0.9867` (`plateau_precision = 1.0000`). Ordering in the `rank` column inside tied score groups therefore reflects **deterministic random tie-breaking (`RANDOM_STATE = 42`)** rather than true score priority, with exact group width recorded in `score_tied_group_size`. The share of entries with a cross-fold $d$-metal analog rises from `56.4%` (`all_with_d`, median `1.0`) and `75.7%` (`passed_dedup_with_d`, median `4.0`) to **`94.0%`** in Top-50 (median `9.5`) and **`92.0%`** in `clean` Top-50 (median `10.5`); `Precision = 1.00` is therefore **not** a strict out-of-distribution generalization estimate.

Representative `clean`-tier candidates from the `1.0000` top plateau (`results/top50_stable_candidates.csv`):

| `material_id` | Formula | `chemsys` | Crystal System / SG | `oof_rf_A3` | DFT `ordering` (`M/f.u.`) | Cross-Fold $d$-Analogs |
| --- | --- | --- | --- | :---: | :---: | ---: |
| `mp-1220528` | `Nd2VFeO6` | `Fe-Nd-O-V` | Monoclinic (`P2_1/c`) | `1.0000` | `FM` (`7.00`) | `8` |
| `mp-1218069` | `SrPr(FeO3)2` | `Fe-O-Pr-Sr` | Orthorhombic (`Pmn2_1`) | `1.0000` | `FM` (`9.00`) | `33` |
| `mp-510225` | `HoMn2O5` | `Ho-Mn-O` | Orthorhombic (`Pbam`) | `1.0000` | `FM` (`7.00`) | `13` |
| `mp-1227543` | `CaNd2Mn3O9` | `Ca-Mn-Nd-O` | Orthorhombic (`Pnma`) | `1.0000` | `FM` (`11.01`) | `10` |
| `mp-1221879` | `MnFeBiO5` | `Bi-Fe-Mn-O` | Orthorhombic (`Pbam`) | `1.0000` | `FM` (`8.00`) | `2` |
| `mp-1227151` | `CaSmMn2O6` | `Ca-Mn-O-Sm` | Orthorhombic (`Pmn2_1`) | `1.0000` | `FM` (`7.00`) | `38` |

### 5.3 Reference Oxides (Experiment vs. MP DFT) & External `ordering=Unknown` Check

Retraining the 5 `A3 + RF` fold models reproduced `oof_rf_A3_ferro` to within `<= 1.11e-16`; the `M + G` featurization unit test on `n = 20` stratified entries passed to within `5.68e-14`. Experimental magnetic orderings are compiled from Coey (2010) and the CRC Handbook (see [Section 9](#9-references)).

| Oxide (`material_id`) | Role / Block | Experiment | MP DFT | $E_{\text{hull}}$ (eV/at.) | `oof_rf_A3` | Percentile (`all`) | Status / Notes |
| --- | --- | :---: | :---: | ---: | :---: | :---: | --- |
| `Fe3O4` (`mp-19306`) | `ferro_ref` (internal) | `FiM` | `FM` | `0.013` | `1.0000` | `98.3%` | Passes; metastable in `v0`, `label_ambiguous` |
| `MnFe2O4` (`mp-697842`) | `ferro_ref` (internal) | `FiM` | `FM` | `0.085` | `1.0000` | `98.3%` | Passes; `P1`, ground state `mp-18750` dropped (`Unknown`) |
| `NiFe2O4` (`mp-22684`) | `ferro_ref` (internal) | `FiM` | `FiM` | `0.082` | `0.9933` | `96.5%` | Passes internal criterion (tied with external hematite); ground state `mp-35596` dropped (`Unknown`) |
| `CoFe2O4` (`mp-765860`) | `ferro_ref` (internal) | `FiM` | `FM` | `0.055` | `0.9867` | `94.9%` | Passes internal criterion only; metastable in `v0` |
| `BaFe12O19` (`mp-554293`) | `ferro_ref` (internal) | `FiM` | `FM` | `0.055` | `0.9800` | `93.5%` | Passes internal criterion only; `caution_Ni_Co_Ba`, metastable in `v0` |
| `CrO2` (`mp-21395`) | `ferro_ref` (internal) | `FM` | `FiM` | `0.001` | `0.7800` | `64.1%` | **Fails** (`< 90th` pctl.); ground states dropped (`Unknown`) |
| `MgFe2O4` (`mp-608016`) | `discrepancy` (internal) | `FiM` | `AFM` | `0.000` | `0.7733` | `63.4%` | Experiment vs. MP DFT label mismatch |
| `Fe2O3` (`mp-565814`) | `metastable` (internal) | `n/a` | `FM` | `0.071` | `0.9467` | `87.1%` | Ground-state $\alpha\text{-Fe}_2\text{O}_3$ dropped (`Unknown`) |
| `FeO` (`mp-1274279`) | `afm_ref` (internal) | `AFM` | `AFM` | `0.000` | `0.6533` | `54.0%` | Mid-distribution score |
| `MnO` (`mp-1232659`) | `afm_ref` (internal) | `AFM` | `AFM` | `0.000` | `0.6067` | `51.2%` | Mid-distribution score |
| `CoO` (`mp-19079` et al.) | `afm_ref` (dropped) | `AFM` | `Unknown` | `0.000` | `—` | `—` | Absent from `v0` (`ordering=Unknown`), not scored |
| `NiO` (`mp-19009`) | external `Unknown` | `AFM` | `Unknown` | `0.000` | `0.7733` | `63.4%` | Held-out fold excluding `Ni-O` |
| `Cr2O3` (`mp-19399`) | external `Unknown` | `AFM` | `Unknown` | `0.000` | `0.7800` | `64.1%` | Held-out fold excluding `Cr-O` |
| $\alpha\text{-Fe}_2\text{O}_3$ (`mp-19770`) | external `Unknown` | `AFM` *(weak FM > 260 K)* | `Unknown` | `0.000` | **`0.9933`** | **`98.3%`** | Held-out fold excluding `Fe-O`; likely reflects `91.5%` FM+FiM skew among MP Fe oxides |
| `TiO2` (`mp-390`) | external `Unknown` | `NM` | `Unknown` | `0.000` | `0.4000` | `40.9%` | `NM` control |

- **`5/6` vs. `2/6` with external hematite:** `5/6` `ferro_ref` oxides satisfy the pre-specified internal-AFM top-tier criterion (`>= 90th` percentile `0.960` of `all` and strictly above the highest confirmed internal AFM `0.6533`). However, **when external AFM references are included (`max = 0.9933`, hematite $\alpha\text{-Fe}_2\text{O}_3$), only `2/6` (`Fe3O4`, `MnFe2O4`) strictly exceed it and `1/6` (`NiFe2O4` at `0.9933`) is tied** — reference checks therefore do **not** establish `FM` vs. `AFM` discrimination. Moreover, **all `6/6` `ferro_ref` entries in `v0` are metastable ($E_{\text{hull}} > 0$)** — `4` have $E_{\text{hull}} = 0.055\text{–}0.085\text{ eV/atom}$, `3` (`NiFe2O4`, `MnFe2O4`, `CrO2`) lost their ground-state polymorphs to `ordering=Unknown`, and `CoO` is not scored (`ordering=Unknown`).
- **AFM reference takeaway:** both internal (`FeO`, `MnO`) and external (`NiO`, `Cr2O3`) antiferromagnets fall in the mid-range (`0.61–0.78`, `51st–64th` percentiles) rather than the low-score AFM tail, while hematite $\alpha\text{-Fe}_2\text{O}_3$ scores `0.9933` even with the entire `Fe-O` system held out from training — a score that likely reflects the **`91.5%` (`1,562 / 1,707`) `FM+FiM` skew** among open-shell magnetic Fe oxides in MP.

### 5.4 Error Analysis & Descriptive Calibration (`results/error_analysis_cases.csv`, `error_by_mag_element.csv`, `calibration_summary.csv`)

- **Calibration:** `A3 RF` with `class_weight="balanced"` is **uncalibrated**:
  - on `all` (`n = 13,048`): `Brier = 0.0948`, `ECE (10 quantile bins) = 0.0486` (`mean_pred = 0.5200` vs. `base_rate = 0.5386`);
  - on `open_shell_mag_mask` (`n = 7,631`): `Brier = 0.1152`, `ECE = 0.1279` (`mean_pred = 0.7779` vs. `base_rate = 0.9051`).
- **Label anomalies (`121` entries, `is_label_anomaly == True`, all `target_ferro = 1`):** the model strongly discounts these entries — mean score `0.2019` (median `0.1400`, only `10.74% >= 0.5`). Examples in `error_analysis_cases.csv`: `Na11Bi5O16` (`mp-777789`), `Ba9Ge23O57` (`mp-1202498`), `SrBi5O9` (`mp-753357`), all scoring `0.0067`.
- **Polymorph-ambiguous slice (`n_distinct_orderings > 1`):** represents only `782 / 7,631` (`10.2%`) of `open_shell_mag_mask`, yet concentrates **`255 / 724` (`35.2%`) of all `AFM` entries** (`AFM` prevalence `32.6%` vs. `6.8%` outside the slice). Within this slice, `AUC (FM+FiM vs AFM)` drops from `0.7533` to `0.6745` (and overall ROC-AUC from `0.9540` to `0.6917`). Even outside the ambiguous slice, `0.7533` remains modest.
- **Representative failure modes (`error_analysis_cases.csv`):**
  - `afm_false_positive` (`25` cases, scores `0.9400–0.9933`, `11` polymorph-ambiguous): complex `Co/Fe/Mn/Ni` oxides such as `SrCoO3` (`mp-1273854`, `0.9933`, `n_distinct = 2`), `Li2Mn3CoO8` (`mp-1287701`, stable, `0.9933`, `n_distinct = 3`), `Mn2FeO4` (`mp-754642`, `0.9867`, `n_distinct = 3`), and `NaFe(SiO3)2` (`mp-21867`, stable, `0.9667`).
  - `fm_fim_false_negative` (`25` cases, scores `0.0067–0.1133`, `23 FM`, `2 FiM`): primarily $4d/5d/4f$-containing or magnetically dilute phases (`NaSrPrBiO6 mp-1519121` `0.0067`, `Sr2CaNbO6 mp-1208975` `0.0333`, `K3HoSi3O10 mp-726420` `0.0467`, `KTa2O6 mp-1223256` `0.0467`).

**Per-element `FM+FiM vs AFM` breakdown: Pooled OOF (`error_by_mag_element.csv`) vs. Strict `LOEO` (`structure_loeo_summary.csv`)**

> **Important:** "Pooled OOF AUC" (as plotted in panel D of `figures/04_top50_and_errors.png`) is computed over **overlapping `chemsys` subsets** where the element was still seen in other training `chemsys` — it **cannot** be compared directly to the global fold-mean (`0.7364`) or to strict `LOEO`, where the element is completely excluded from training. **`afm_fp_rate = 1 − AFM recall`** is the fraction of true `AFM` entries in each element subset that score above the descriptive global base-rate rank cutoff (`bottom n_afm = 724` / `9.49%`, score threshold `0.4733`, not a calibrated probability threshold) — i.e., true `AFM` phases falsely predicted as `FM+FiM` at that operating point.

| Element | `n_os_mag` (`n_afm`) | Pooled OOF AUC (`A3 RF`) | `afm_fp_rate` (at `n_afm` cutoff) | Strict LOEO AUC (`A3 RF`, 95% CI) | Strict LOEO AUC (`A1 RF`) |
| --- | :---: | :---: | :---: | :---: | :---: |
| `Fe` | `1,707` (`145`) | `0.8515` | `79.3%` | `0.7922 [0.751, 0.831]` | `0.7604` |
| `Mn` | `1,771` (`203`) | `0.8355` | `89.2%` | `0.6950 [0.657, 0.739]` | `0.6680` |
| `Ni` | `872` (`89`) | `0.8170` | `80.9%` | `0.8080 [0.754, 0.856]` | `0.7721` |
| `Co` | `1,023` (`83`) | `0.8166` | `83.1%` | `0.8261 [0.777, 0.870]` | `0.8051` |
| `Cr` | `698` (`104`) | `0.8004` | `76.9%` | `0.7892 [0.747, 0.833]` | `0.7586` |
| `V` | `1,019` (`109`) | `0.7507` | `69.7%` | `0.6637 [0.606, 0.723]` | `0.6631` |
| `Gd` | `262` (`7`) | `0.6725` | `100.0%` | `0.5835 [0.451, 0.721]` | `0.6723` |
| `Cu` | `836` (`34`) | `0.6670` | `61.8%` | `0.5809 [0.479, 0.687]` | `0.5660` |
| `Ti` | `806` (`89`) | `0.6169` | `94.4%` | `0.4763 [0.397, 0.540]` | `0.4483` |

- **Model export for Stage 2 (Cell 8):** the full `A3 + RF` `Pipeline` is trained on all `13,048` rows **with no in-sample scoring** and saved to `results/main_model_a3_rf.joblib` (gitignored) alongside `results/main_model_a3_rf_metadata.json` (tracked in Git).

![Retrospective Top-50, reference oxides, calibration, and per-element errors](figures/04_top50_and_errors.png)

---

## 6. Scientific Caveats & Limitations

1. **DFT-computed labels, not experimental ground truth:** target labels come from Materials Project DFT (`DB 2026.09.28`, `0 K`, ideal bulk crystal; susceptible to VASP FM-initialization bias). Experimental and DFT magnetic orderings can disagree (e.g., `MgFe2O4` `mp-608016`: experimental `FiM`, MP DFT `AFM`).
2. **Strong `FM+FiM` vs. `NM` separation vs. weak `FM+FiM` vs. `AFM` discrimination:** the high overall `ROC-AUC = 0.9419` is driven primarily by distinguishing `FM+FiM` from `NM`; among open-shell magnetic oxides (`AFM` = `9.49%`), `FM+FiM` vs. `AFM` separation remains substantially weaker (`0.7364` in `chemsys`-CV, `0.6905` in `LOEO`, bottom-$K$ `AFM` `EF = 0.97` at `1%` and `1.82 / 2.24 / 2.20` at `5% / 10% / 20%` vs. ceiling `10.5 / 10.0 / 5.0`; with external hematite `0.9933` included, only `2/6` `ferro_ref` strictly exceed all AFM references).
3. **Selection bias from `ordering = Unknown`:** missing site magnetic moments in MP drop `657` stable pure oxides entirely (including `NiO`, `Cr2O3`, `CoO`) and replace the ground state with a metastable polymorph in `302` others (such as $\text{Fe}_2\text{O}_3$). All `6/6` `ferro_ref` entries in `v0` have $E_{\text{hull}} > 0$.
4. **Upper-bound 3D evaluation (`G`) & `MAG_CANDIDATES` scope:** MP structures are jointly relaxed with their magnetic state, so `A3` metrics represent an upper bound; for hypothetical compositions lacking DFT-relaxed structures, only composition-only `A1` (`M`) applies. Additionally, `MAG_CANDIDATES` (`42` elements) includes formally $d^0$ ions (e.g., $\text{Ti}^{4+}, \text{Nb}^{5+}, \text{Ta}^{5+}, \text{W}^{6+}, \text{Mo}^{6+}$) and `f-in-core` lanthanides (`MPRelaxSet`).
5. **Leakage via extensive cell geometry (`E`) and symmetry (`S`):** `F1` and `F2` red flags triggered in `03` for `E` (`A7 RF = 0.7442`, `A8 RF = 0.7593` 5-fold mean) and `S` (`A4 RF = 0.6043`, `A5 LR`). Both `S` and `E` are excluded from the main model `A3`.
6. **Retrospective nature of Top-50 shortlists:** high `Precision@50` (`0.94` for `clean`-only, `1.00` overall) sits on a score tie plateau (`18` `chemsys` at `1.0`, `52` at `>= 0.9867`; intra-plateau `rank` reflects deterministic random tie-breaking with `seed = 42`) within an interpolation regime (`92–94%` cross-fold $d$-analogs), `27/50` overall and `18/50` `clean` candidates match the `mp-12xxxxx` theoretical-structure heuristic, and `A3` does not significantly outperform `A1`.
7. **Uncalibrated scores & error heterogeneity:** `balanced RF` outputs are uncalibrated (`ECE = 0.1279` on `open_shell_mag_mask`), `35.2%` of all `AFM` entries are concentrated in the polymorph-ambiguous slice (`10.2%` of the subset), and pooled per-element AUC is not equivalent to strict `LOEO`.
8. **"Non-toxic" means "passes an element/oxidation-state rule filter":** it does not account for solubility, particle size, dose, bioavailability, or synthesis by-products and is not a toxicological assessment.

---

## 7. Repository Structure & Reproducibility

The `main` branch tracks **`48` files** (~`18.5` MB):

```text
.
├── README.md
├── LICENSE                                  # MIT License (code); Materials Project data under CC BY 4.0
├── requirements.txt                         # 13 direct cross-platform dependencies pinned (==), tested on Python 3.12.9
├── .env.example                             # Template: MP_API_KEY=your_32_char_materials_project_api_key
├── .gitignore
├── datasets/
│   ├── oxides_dataset_v0.csv                # 6.3 MB; 31,282 unique compositions, 34 columns (tracked in Git)
│   ├── column_groups.json                   # Strict 5-group column contract for all 34 columns (tracked in Git)
│   └── external_structures_v0.json.gz       # 2.1 KB; cache of 4 external ordering=Unknown structures (tracked in Git)
├── notebooks/
│   ├── 01_data_collection.ipynb
│   ├── 02_magpie_baselines.ipynb
│   ├── 03_structure_leakage.ipynb
│   └── 04_ranking_and_errors.ipynb
├── figures/                                 # 7 canonical PNGs (300 dpi)
│   ├── 01_dataset_overview.png
│   ├── 02_magpie_baselines.png
│   ├── 02_magpie_splits_loeo.png
│   ├── 03_structure_ablation.png
│   ├── 03_symmetry_leakage.png
│   ├── 04_ranking_enrichment.png
│   └── 04_top50_and_errors.png
└── results/                                 # 29 canonical CSV/JSON artifacts tracked in Git
    ├── data_provenance.json, label_anomalies.csv, cr_fallback_review.csv, dropped_unknown_ordering.csv
    ├── oof_magpie.csv, magpie_baselines_summary.csv, magpie_loeo_summary.csv,
    │   magpie_sensitivity_check.csv, magpie_rf_feature_importance.csv, magpie_feature_columns.json
    ├── oof_structure.csv, structure_ablation_summary.csv, structure_loeo_summary.csv,
    │   symmetry_leakage_flags.csv, structure_by_crystal_system.csv, structure_rf_importance.csv,
    │   structure_nan_report.csv, structure_feature_columns.json
    └── ranking_enrichment_summary.csv, top50_stable_candidates.csv, top50_stable_candidates_clean.csv,
        paramagnet_filtered_out.csv, reference_oxides_evaluation.csv, external_unknown_ordering_eval.csv,
        external_structures_provenance.json, error_analysis_cases.csv, error_by_mag_element.csv,
        calibration_summary.csv, main_model_a3_rf_metadata.json
```

**Local-only artifacts (strictly in `.gitignore`, available via Release `v0.1-stage1` or regenerated by `01`–`04`):**
- `.env` (`MP_API_KEY` secret);
- `datasets/structures_v0.json.gz` (~`19.6` MB cache of `13,048` 3D structures — attached to GitHub Release `v0.1-stage1`; `SHA-256: 6AC346EB378785DE2141B831F4CA228E7B0909EEFF31A89B20C5913D49A8EBFF`);
- `datasets/oxides_raw_v0.csv.gz` (`47,721` raw records prior to polymorph deduplication — generated by `01`; optional, required only for the 5th sensitivity slice in `02` excluding `target_ferro`-conflicting polymorphs);
- `datasets/oxides_features_magpie.csv` (generated by `02`) and `datasets/oxides_features_structure.csv` (generated by `03`);
- `results/main_model_a3_rf.joblib` (`28.89` MB — regenerated by Cell 8 of `04`).

### Reproduction Instructions

1. **Set up environment (tested on `Python 3.12.9`):**
   ```bash
   python -m venv .venv
   source .venv/bin/activate        # Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   ```
2. **Choose a reproduction path (`Restart & Run All` from `notebooks/`):**
   - **Path A (recommended — exact reproduction of `DB 2026.09.28`, no API key required):**
     1. Download `structures_v0.json.gz` from GitHub Release `v0.1-stage1` into `datasets/` (verify `SHA-256: 6AC346EB378785DE2141B831F4CA228E7B0909EEFF31A89B20C5913D49A8EBFF`).
     2. Run `02_magpie_baselines.ipynb` → `03_structure_leakage.ipynb` → `04_ranking_and_errors.ipynb` (`oxides_dataset_v0.csv`, `column_groups.json`, and `external_structures_v0.json.gz` are already tracked in Git; `04` also rebuilds `results/main_model_a3_rf.joblib`).
   - **Path B (full rebuild from the Materials Project API):**
     1. Copy `.env.example` to `.env` and set `MP_API_KEY=<your_32_char_materials_project_api_key>`.
     2. Run `01_data_collection.ipynb` → `02_magpie_baselines.ipynb` → `03_structure_leakage.ipynb` → `04_ranking_and_errors.ipynb`.
     *Note:* `01` queries the **current** Materials Project release, so record counts and metrics may differ from the frozen `DB 2026.09.28` snapshot.

---

## 8. Stage 2 Roadmap (`05_...`)

- **Model benchmarking & tuning:** compare gradient boosting (`LightGBM`, `XGBoost`, `CatBoost`) against `LR` and `RF` strictly inside **nested `GroupKFold`** with probability calibration assessment.
- **Interpretability:** grouped permutation importance and `SHAP` analysis (contrasted with RF Gini importance) focused on descriptors separating `FM+FiM` from `AFM`.
- **Feature & validation extensions:**
  - implement Block **`O`** (ionic radii, oxidation states, Goldschmidt tolerance factor, `A9`) while explicitly handling `ABO3` coverage limits and the `229` `unresolved` entries;
  - targeted scoring of dropped ground-state reference polymorphs (`CoO`, `NiFe2O4`, `MnFe2O4`, `CrO2`);
  - query the MP `theoretical` flag via API to separate experimentally synthesized phases from theoretical `mp-12xxxxx` structures in Top-50;
  - additional sensitivity check excluding `label_ambiguous` (`n_distinct_orderings > 1`).
- **Integration & software engineering:** harmonize a shared descriptor set with the companion piezoelectrics screening track, refactor reusable featurization and validation utilities from notebooks into `src/`, and update `README.md` with Stage 2 results.

---

## 9. References

- Coey, J. M. D. (2010). *Magnetism and Magnetic Materials*. Cambridge University Press.
- *CRC Handbook of Chemistry and Physics*. CRC Press (reference data for experimental magnetic orderings of inorganic oxides, e.g., $\text{MgFe}_2\text{O}_4$ and $\text{TiO}_2$).
- Jain, A., Ong, S. P., Hautier, G., Chen, W., Richards, W. D., Dacek, S., Cholia, S., Gunter, D., Skinner, D., Ceder, G., & Persson, K. A. (2013). Commentary: The Materials Project: A materials genome approach to accelerating materials innovation. *APL Materials*, 1(1), 011002.
- Ong, S. P., Richards, W. D., Jain, A., Hautier, G., Kocher, M., Cholia, S., Gunter, D., Chevrier, V. L., Persson, K. A., & Ceder, G. (2013). Python Materials Genomics (pymatgen): A robust, open-source python library for materials analysis. *Computational Materials Science*, 68, 314–319.
- Ward, L., Agrawal, A., Choudhary, A., & Wolverton, C. (2016). A general-purpose machine learning framework for predicting properties of inorganic materials. *npj Computational Materials*, 2, 16028.
- Ward, L., Dunn, A., Faghaninia, A., Zimmermann, N. E. R., Bajaj, S., Wang, Q., Montoya, J., Chen, J., Bystrom, K., Dylla, M., Chard, K., Asta, M., Persson, K. A., Snyder, G. J., Foster, I., & Jain, A. (2018). Matminer: An open source toolkit for materials data mining. *Computational Materials Science*, 152, 60–69.