# Vehicle-Type Misclassification and Two-/Three-Wheeler Rider Injury Severities (FASS 2018–2025)

Replication package and final submission materials for:

> **The effects of vehicle-type misclassification on two- and three-wheeler rider injury severities: Accounting for temporal instability and cross-site transferability**  
> Fang Wang$^{a,b,*}$, Yiwei Bai$^{a,b}$  
> *Changsha University of Science and Technology, Changsha 410114, China*  
> Target Journal: *Analytic Methods in Accident Research* (AMAR)

---

## Repository Structure

```text
FASS-VRU-Misclassification-AMAR-Final/
├── README.md                                  # Project overview, table mapping, and reproduction guide
├── requirements.txt                           # Python package dependencies
├── .gitignore                                 # Excludes restricted raw FASS crash records and caches
├── data/
│   ├── README_DATA_ACCESS.md                  # Data availability statement & local placement instructions
│   └── FASS_data_dictionary.csv               # De-identified variable schema (no raw case records)
├── code/
│   ├── README_PIPELINE.md                     # End-to-end execution order & module notes
│   ├── stage1_reconstruction/                 # Stage 1 rule-based & LLM-assisted vehicle-type reconstruction
│   └── stage2_modeling/                       # Stage 2 MICE, RPL/RPL-HM, bootstrap, noise, MC, D2, Table 9 & LOSO
├── results/
│   ├── stage1_summary/                        # De-identified Stage 1 cleaning & baseline comparison summaries
│   └── stage2_tables_and_figures/             # Final verified Excel/JSON outputs for Tables 1–10 & Fig. 3
└── docs/
    └── Table9_Code_Audit_and_PMM_Fix_Report.md # Technical audit log for the Table 9 PMM rank-deficiency fix
```

---

## Mapping of Manuscript Tables & Figures to Code and Outputs

| Manuscript Item | Description | Code Script (`code/stage2_modeling/`) | Verified Output (`results/stage2_tables_and_figures/`) |
|---|---|---|---|
| **Tables 1–2** | Sample characteristics, misclassification rates (`84.2%` among 1,330 reconstructed E-2W/E-3W; `N = 2,204`), and site distribution | `step2_6_1c_baseline_tables_and_sensitivity.py` | `Table1_2_Baseline_Audit_and_Sample.xlsx` / `.json` |
| **Table 4** | 200-case double-blind manual audit stratified error matrix (`197/200 = 98.5%`, Macro-F1 `0.9766`, $\kappa = 0.7661$) | `stage1_reconstruction/phase1_merge_annotators.py` | `Table4_Manual_Audit_Stratified_Error.xlsx` |
| **Tables 5–6** | Dual-outcome baseline Random Parameters Logit models (MAIS 3+ `N = 2,155`; Rider Fatality `N = 2,178`) | `step2_5_1_data_and_mice_fixed.py`, `step2_5_3_helmet_and_outcomes.py` | `Table5_6_Dual_Outcome_RPL_Baseline_Models.xlsx` / `.json` |
| **Fig. 3** | Controlled asymmetric noise injection (`0%` to `84.2%`) & paired bootstrap (`B = 200`) | `step2_5_4a_paired_bootstrap.py`, `step2_5_4b_noise_injection.py`, `step2_6_1b_noise_injection_fig3.py` | `Fig3_Noise_Injection_Curve_Data.xlsx`, `Fig3_Bootstrap_and_Noise_Raw_Results.json` |
| **Table 7** | Semi-synthetic Monte Carlo correction strategies (`200` reps; S3 `17.0%` vs. outcome-stratified MI `M3b` `94.5%`) | `step2_6_2_semisynthetic_monte_carlo_table7.py` | `Table7_SemiSynthetic_MonteCarlo_Correction.xlsx` / `.json` |
| **Table 8** | Temporal transferability $D_2$ Wald tests (Li et al., 1991; MAIS 3+ `p = 0.227 / 0.615`; Fatality `p < 0.01`) | `step2_6_4_temporal_stability_and_loso_tables8_10.py` | `Table8_10_Temporal_Stability_and_LOSO.xlsx` / `.json` |
| **Table 9** | Chongqing 2023–2025 cross-period/cross-site external validation (11 controlled specs, common covariate-only MICE `m = 20`) | `step2_5_1_data_and_mice_fixed.py`, `step2_6_4_table9_fixed_recalc.py` | `Table9_Chongqing_External_Validation_Fixed_M0_M4.xlsx` / `.json` |
| **Table 10** | 8-site Leave-One-Site-Out (LOSO) & High/Low-Fatality tier transfer | `step2_6_4_temporal_stability_and_loso_tables8_10.py` | `Table8_10_Temporal_Stability_and_LOSO.xlsx` / `.json` |
| **Table S1 & S1–S5** | Sensitivity analyses (S1–S5 matrix & 201 unknown vehicle-type 6-scenario audit) | `step2_6_1c_baseline_tables_and_sensitivity.py` | `Sensitivity_S1_to_S5_Matrix.xlsx`, `TableS1_Unknown_VehicleType_6Scenarios.xlsx` |

---

## Quick Start (Reproducing the Pipeline)

1. **Install Python dependencies** (Python 3.10+ recommended):
   ```bash
   pip install -r requirements.txt
   ```
2. **Obtain restricted FASS data** (see `data/README_DATA_ACCESS.md`) and place the frozen dataset locally in `data/raw/` (ignored by `.gitignore` to prevent accidental upload).
3. **Run Stage 2 core modeling and fixed Table 9 external validation**:
   ```bash
   cd code/stage2_modeling
   python step2_5_3_helmet_and_outcomes.py
   python step2_6_4_table9_fixed_recalc.py
   ```
   See `code/README_PIPELINE.md` for full script-by-script instructions.

---

## Data Availability & Privacy Notice

In accordance with the manuscript's *Data availability* statement, raw individual crash records from the **China In-Depth Accident Study / FASS** database are subject to privacy, ethical, and institutional access restrictions and are **not** included in this repository. Only the de-identified field dictionary (`data/FASS_data_dictionary.csv`), full analysis code, and aggregated statistical outputs (`results/`) are publicly archived.

---

## Contact

Corresponding author: Fang Wang (`wangfang83715@163.com`).
