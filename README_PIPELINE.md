# Code Execution Pipeline

## Stage 1: Vehicle-Type Reconstruction (`code/stage1_reconstruction/`)
1. `phase1_step1_clean.py` / `phase1_step1b_feature_census.py`: Initial cleaning and pre-crash variable census.
2. `phase1_step2_hardened_clean.py` / `phase1_step2b_merge_and_export.py`: Hardened rule-based cleaning and export.
3. `phase1_local_llm_vru_extractor.py`: Local LLM-assisted extraction from crash narratives.
4. `phase1_upgrade_rules.py` / `phase1_upgrade_merge_and_export.py`: Upgraded deterministic rules and merged 4-class VRU typology.
5. `phase1_merge_annotators.py` / `phase1_upstream_baselines.py`: 200-case double-blind manual audit reconciliation and upstream baseline comparison.

## Stage 2: Econometric Modeling & Validation (`code/stage2_modeling/`)
1. **`step2_5_1_data_and_mice_fixed.py`** *(Core shared module)*: Data preprocessing and leakage-free MICE multiple imputation (`m = 20`), including the PMM rank-deficiency safeguard that drops zero-variance/all-zero predictors on `X_obs` before Bayesian linear regression posterior sampling.
2. **`step2_5_3_helmet_and_outcomes.py`**: Dual-outcome baseline Random Parameters Logit models (MAIS 3+ RPL-1RP and Rider Fatality RPL-HM; Tables 5–6).
3. **`step2_5_4a_paired_bootstrap.py`**: Paired bootstrap (`B = 200`) comparing Reconstructed vs. Raw ARTTEIL coding.
4. **`step2_5_4b_noise_injection.py`** & **`step2_6_1b_noise_injection_fig3.py`**: Controlled asymmetric noise injection (`0%` to `84.2%`) and refined Figure 3 curves.
5. **`step2_6_1c_baseline_tables_and_sensitivity.py`**: Tables 1–2 baseline audit, S1–S5 sensitivity matrix, and Table S1 unknown vehicle-type scenarios.
6. **`step2_6_2_semisynthetic_monte_carlo_table7.py`**: Semi-synthetic Monte Carlo simulation (`200` replications) comparing misclassification correction strategies (Table 7).
7. **`step2_6_4_temporal_stability_and_loso_tables8_10.py`**: Temporal transferability $D_2$ Wald tests (Table 8) and 8-site LOSO / High-Low Fatality tier transfer (Table 10).
8. **`step2_6_4_table9_fixed_recalc.py`**: Final fixed Table 9 Chongqing 2023–2025 cross-period/cross-site external validation (`M0`–`M4`, 11 controlled specifications, common covariate-only MICE `m = 20` + separate-track sensitivity).

> **Note**: `step2_6_4_table9_fixed_recalc.py` imports `step2_5_1_data_and_mice_fixed` and `step2_5_3_helmet_and_outcomes` directly from the same directory (`code/stage2_modeling/`).
