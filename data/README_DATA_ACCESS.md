# Data Access & Privacy Policy

## Restricted Raw Data
The individual-level crash records used in this study originate from the **FASS** in-depth crash investigation database (2010–2025; analytic sample 2018–2025, `N = 2,204`). Due to institutional confidentiality agreements and privacy/ethical restrictions protecting crash-involved individuals, raw case-level files (`01a_FASS冻结主数据集_2010至2025_N2860.csv`, `01b_FASS冻结主数据集_2010至2025_N2860.parquet`, and case-level manual audit sheets containing crash narratives) are **excluded** from this public repository.

## Included Public Schema
- `FASS_data_dictionary.csv`: Complete variable names, coding definitions, and data types for the frozen analytic dataset.

## Local Placement for Authorized Reproduction
Researchers with authorized access to the FASS dataset should place the frozen dataset inside `data/raw/` (which is automatically excluded from Git tracking via `.gitignore`) and update the input path variable at the top of `code/stage2_modeling/step2_5_1_data_and_mice_fixed.py`.
