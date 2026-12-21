# Table 9 跨期跨站外部验证（Exp 1C）专项代码修复、对照重算与 AMAR 审稿级统计审计报告

**审计对象**：《The effects of vehicle-type misclassification on two- and three-wheeler rider injury severities: Accounting for temporal instability and cross-site transferability》（拟投 *Analytic Methods in Accident Research* [AMAR]）  
**核心原则**：完整保留全部原始数据、原始代码、原始 JSON 结果与原始英文文稿（`Manuscript_Translation-V1_Final-1221.docx`），所有修复与重算均在独立版本中完成；不预设结论，不通过增大 `ridge` 或截断插补值掩盖矩阵秩亏，不引入测试集结局泄露。

---

## 一、独立复核结论（六项已知问题的实证核验）

基于冻结主数据集（`01a_FASS冻结主数据集_2010至2025_N2860.csv`）及原始 Stage 2 代码（`step2_5_1_data_and_mice.py`、`01_数据清洗与三轨防泄露MICE多重插补_Step2.5.1.py`、`09_跨期跨站与8站LOSO双线实验脚本_Step2.6.4.py`），逐项独立复核结果如下：

1. **历史训练集 Raw ARTTEIL 电动车实际频数为 0（原注释 `n=1` 错误）**：已证实。2018–2022 年七个历史站点（`is_hist_site == 1` 且 `true_vru != "文本未明"`）共 $N = 1{,}754$ 例（MAIS 3+ MID 有效样本 $N = 1{,}711$，Fatality MID 有效样本 $N = 1{,}728$）。经 `artteil_3cat` 映射后，`燃油摩托 = 1,259 (71.78%)`、`人力自行车 = 495 (28.22%)`、`电动二三轮 = 0 (0.00%)`、`其他 = 0`。原脚本 `09_跨期跨站与8站LOSO双线实验脚本_Step2.6.4.py` 第 402 行与第 412 行注释中“原始电动车仅 n=1”与实际数据不符。
2. **重庆 2023–2025 测试集含 70 例原始电动车（44.59%）**：已证实。测试集 $N = 157$（MAIS 3+ MID $N = 154$，93 例事件；Fatality MID $N = 157$，12 例事件）。原始 `vru_ARTTEIL` 频数为：`4-二/三轮摩托车 = 84`、`6-二/三轮电动摩托车 = 40`、`10-二轮电动自行车 = 30`、`5-二/三轮自行车 = 3`，映射至 `artteil_3cat` 为 `燃油摩托 = 84 (53.50%)`、`电动二三轮 = 70 (44.59%)`、`人力自行车 = 3 (1.91%)`。
3. **PMM 插补全零列导致后验抽样方差爆炸与测试集边界值聚集**：已证实。`build_cov_only_matrix_artteil` 在训练阶段保留了全零虚拟变量 `artteil_3cat=电动二三轮`，使设计矩阵秩亏（`rank = 19/20`），在 `bayesian_pmm_impute(..., ridge=1e-4)` 下对应 $(X^\top X + 10^{-4}I)^{-1}$ 对角元为 $10{,}000$，导致后验系数抽样标准差放大至约 `751.90`（`Car_VK`）、`751.70`（`Car_V0`）、`32,337.70`（`Car_GEWGES`）与 `1,527.07`（`VRU_ALTER1`）。对测试集中 70 例原始电动车，该列取值为 `1`，放大后的随机系数直接将缺失 `Car_VK`（24/70）中 `65.0%`、缺失 `Car_V0`（12/70）中 `85.0%` 推向供体池的极端最小/最大边界值（跨全部 $m = 20$ 次插补）。
4. **Raw ARTTEIL 回归模型删除电动车虚拟变量，测试集 70 例电动车被隐式并入燃油摩托参照组**：已证实。`09_...Step2.6.4.py` 在估计 Raw ARTTEIL 模型时剔除了电动车虚拟变量，仅保留 `人力自行车` 虚拟变量，导致重庆测试集 70 例原始电动车在预测矩阵中编码为 `[人力自行车=0]`，隐式映射至 `燃油摩托` 参照组。
5. **原 Table 9 存在多重规格混杂**：已证实。原表将 Reconstructed 4 分类随机参数模型（MAIS 3+ 为 RPL-1RP；Fatality 为 RPL-HM，含 2 个速度交互项和 1 个随机参数）直接与 Raw ARTTEIL 2 分类固定参数模型对比，同时混杂了：① PMM 插补 Bug、② 独立分轨插补池差异、③ 历史训练集电动车类别缺失与默认映射、④ 车型分类粒度（2 类 vs. 3 类 vs. 4 类）、⑤ 随机参数与速度交互项规格差异。
6. **模型命名与实际设定不符**：已证实。原脚本 `Fatal_RawART_DropEV_Fixed2Int` 实际仅包含 1 个速度交互项（`纵向交通 × Car_VK`），并未包含车型×速度交互项。

---

## 二、代码修复清单与关键 Diff（交付项 1 & 2）

所有修复已写入两个独立可运行脚本（不覆盖原始文件）：
- `step2_5_1_data_and_mice_fixed.py`（核心防秩亏 MICE/PMM 模块）
- `step2_6_4_table9_fixed_recalc.py`（Table 9 跨期跨站完整对照实验 M0–M4、分轨敏感性、$m=20$ 插补质量审计与配对 Bootstrap 检验）

### 2.1 `step2_5_1_data_and_mice_fixed.py` 核心修改

1. **新增通用可识别列筛选函数 `_select_identifiable_columns(X_obs, sd_tol=1e-8, qr_tol=1e-8)`**：
   - 仅基于当前插补目标在训练集中实际参与拟合的 `X_obs`（绝不触碰测试集或结局）。
   - 独立保留截距列；剔除标准差 `< 1e-8` 的全零/常数列。
   - 对剩余非常数列做标准化后的列主元 QR 分解（`scipy.linalg.qr(..., pivoting=True)`），剔除完全共线性列（`|R_ii| <= qr_tol * |R_00|`），返回布尔掩码、矩阵秩与条件数。
   - **关键约束**：不增大 `ridge`（仍维持原 `1e-4`），不对插补值做人为截断。
2. **将同一列掩码同步应用于 `X_obs` 与 `X_miss`**：
   - 在 `bayesian_pmm_impute`、`bayesian_logit_impute`、`bayesian_multinomial_impute` 三个函数内部统一调用 `_select_identifiable_columns`，确保测试集中从未在训练集出现的虚拟变量（如 `artteil_3cat=电动二三轮`）在插补预测阶段被严格屏蔽，避免无信息先验方差向测试集预测值传播。
3. **新增 `build_cov_only_matrix_novru` 与 `impute_test_from_train_covs_only_novru`**：
   - 构造不含任何车型变量的统一无泄露协变量插补池（Common No-Vehicle MICE Pool），确保 M0–M4 主对照实验使用完全一致的训练/测试非车型协变量矩阵。

```diff
--- step2_5_1_data_and_mice.py (Original)
+++ step2_5_1_data_and_mice_fixed.py (Fixed)
@@ -bayesian_pmm_impute(y_obs, X_obs, X_miss, rng, n_donors=5, ridge=1e-4):
-    XtX = X_obs.T @ X_obs + ridge * np.eye(p)
-    XtX_inv = np.linalg.pinv(XtX)
-    beta_hat = XtX_inv @ (X_obs.T @ y_obs)
+    mask, diag = _select_identifiable_columns(X_obs, sd_tol=1e-8, qr_tol=1e-8)
+    X_obs_id = X_obs[:, mask]
+    X_miss_id = X_miss[:, mask]
+    p_id = X_obs_id.shape[1]
+    XtX = X_obs_id.T @ X_obs_id + ridge * np.eye(p_id)
+    XtX_inv = np.linalg.pinv(XtX)
+    beta_hat = XtX_inv @ (X_obs_id.T @ y_obs)
     ...
-    y_hat_obs = X_obs @ beta_hat
-    y_hat_miss = X_miss @ beta_draw
+    y_hat_obs = X_obs_id @ beta_hat
+    y_hat_miss = X_miss_id @ beta_draw
```

### 2.2 `step2_6_4_table9_fixed_recalc.py` 核心修改

- 修正错误注释：明确标注历史训练集 Raw ARTTEIL 电动车 `n = 0`（原注释误写为 `n = 1`）。
- 修正模型命名：将 `Fatal_RawART_DropEV_Fixed2Int` 更正为 `M1_RawART_Fixed1Int_EVasMoto`（明确其仅含 1 个交互项 `纵向交通 × Car_VK` 及未见电动车映射至 `燃油摩托` 参照组）。
- 增加测试集未见电动车类别的显式敏感性映射模型 `M1_Sens_EVasBike`（将 70 例未见原始电动车映射至 `人力自行车`），以检验默认映射假设的稳健性。
- 补充 Fatality 中间对照模型 `M3b_Recon4cat_Fixed2Int`（4 分类 + 2 个速度交互项，无随机参数）及 `M1_Sens_RawART_RPL1Int_EVasMoto`（Raw ARTTEIL + 可识别随机参数），以进一步分离速度交互项与随机参数的各自贡献。

---

## 三、全项目同类 PMM 缺陷排查报告（交付项 3）

对全项目所有调用 `bayesian_pmm_impute` 的实验流程进行逐折、逐目标变量的设计矩阵审计，共计 **160 次**连续变量 PMM 拟合（涵盖 `Car_KWINK_abs`、`VRU_ALTER1`、`Car_VK`、`Car_V0`、`Car_GEWGES`、`ROADSPEED`）：

| 实验模块 | 对应论文表格 | 审计目标数 | 非满秩调用数 | `X_miss` 中存在非零激活（实际爆炸） | 是否需要重算 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 主样本 2018–2025 MICE（`true_vru` / `none` / `artteil`） | Tables 5–7, Table 8 (Exp 1A/1B) | 18 | 0（全部满秩） | **0** | **否（完全干净）** |
| 扩展敏感性 2010–2025 MICE | 稳健性附录 | 18 | 0（全部满秩） | **0** | **否（完全干净）** |
| 8 站点 LOSO（全部 8 折，训练+测试） | Table 10 Panel A | 96 | 0（全部满秩） | **0** | **否（完全干净）** |
| 高/低死亡率站点双向迁移（Low→High） | Table 10 Panel B | 6 | 0（全部满秩） | **0** | **否（完全干净）** |
| 高/低死亡率站点双向迁移（High→Low） | Table 10 Panel B | 6 | 6（`period_2023_2025` 全零） | **0**（测试集该列亦全零，良性秩亏） | **否（无数值污染）** |
| Exp 1C 训练集 MICE（`true_vru` & `artteil`） | Table 9 | 12 | 12（`period_2023_2025` 全零） | **0**（训练集内全零，良性秩亏） | **否（无数值污染）** |
| Exp 1C 测试集外推插补（`true_vru`） | Table 9 (Reconstructed) | 6 | 0（全部满秩） | **0** | **否（完全干净）** |
| **Exp 1C 测试集外推插补（`artteil`）** | **Table 9 (Raw ARTTEIL)** | **6** | **6（`artteil_3cat=电动二三轮` 全零）** | **4 个变量触发严重爆炸**（`Car_VK` 24/54、`Car_V0` 12/36、`Car_GEWGES` 8/15、`VRU_ALTER1` 1/2） | **是（唯一受实质影响的模块，已完整修复重算）** |

**审计结论**：全项目中，**只有 Table 9（Exp 1C）的 Raw ARTTEIL 测试集外推插补**发生了实质性的后验方差爆炸与插补失真。主模型（Tables 5–7）、时间稳定性检验（Table 8，Exp 1A/1B）以及 8 站点 LOSO 与高低死亡率双向迁移（Table 10）均完全未受该 Bug 影响，无需重算。

---

## 四、插补质量验证（覆盖全部 $m = 20$ 次插补重复，交付项 4）

以下统计汇总重庆测试集 **70 例原始电动车**在全部 $m = 20$ 次多重插补中的缺失值分布（所有轨道中已观测值修改比例均为 **0.00%**，`max_abs_diff = 0.0`）：

| 连续变量（CQ 原始电动车 $N=70$ 缺失数/比例） | 插补轨道 | 均值 | 标准差 | 中位数 | IQR [Q25, Q75] | 最小值–最大值 | 极端边界聚集比例 | 跨 $m=20$ 波动 SD | 设计矩阵秩（被剔除变量） | 最大后验系数 SD |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Car_VK`** (24/70, 34.29%) | RawART_PreFix（修复前） | **74.76** | **50.95** | **100.00** | [0.0, 118.0] | 0.0–130.0 | **65.0%** | **61.97** | 19/20（无剔除） | **751.904** |
| | RawART_PostFix（修复后） | 45.26 | 19.07 | 44.00 | [30.0, 60.0] | 0.0–100.0 | 0.0% | 2.57 | 19/19（剔除 `电动二三轮`） | 0.251 |
| | Recon_TrueVRU（复原分轨） | 45.80 | 18.86 | 45.00 | [30.0, 60.0] | 0.0–104.0 | 0.6% | 2.87 | 21/21（满秩） | 0.253 |
| | Common_NoVRU（无车型统一池） | 45.95 | 19.58 | 45.00 | [30.0, 60.0] | 0.0–110.0 | 0.6% | 2.41 | 18/18（满秩） | 0.247 |
| **`Car_V0`** (12/70, 17.14%) | RawART_PreFix（修复前） | **61.47** | **59.55** | **80.00** | [0.0, 125.0] | 0.0–136.0 | **85.0%** | **60.36** | 19/20（无剔除） | **751.701** |
| | RawART_PostFix（修复后） | 43.92 | 19.90 | 44.50 | [30.0, 58.5] | 0.0–130.0 | 0.4% | 4.18 | 19/19（剔除 `电动二三轮`） | 0.249 |
| | Recon_TrueVRU（复原分轨） | 43.79 | 19.67 | 42.50 | [30.0, 55.0] | 5.0–112.0 | 0.4% | 6.02 | 21/21（满秩） | 0.253 |
| | Common_NoVRU（无车型统一池） | 45.46 | 21.01 | 45.00 | [32.8, 60.0] | 0.0–125.0 | 0.8% | 4.86 | 18/18（满秩） | 0.249 |
| **`Car_GEWGES`** (8/70, 11.43%) | RawART_PreFix（修复前） | 1613.93 | 398.31 | 1630.0 | [1320.0, 1899.0] | 1060.0–2725.0 | 0.0% | **191.46** | 19/20（无剔除） | **32,337.70** |
| | RawART_PostFix（修复后） | 1569.46 | 383.60 | 1512.5 | [1322.0, 1732.0] | 1080.0–4520.0 | 0.6% | 122.63 | 19/19（剔除 `电动二三轮`） | 20.642 |
| | Recon_TrueVRU（复原分轨） | 1565.48 | 368.28 | 1517.5 | [1308.8, 1790.0] | 950.0–3165.0 | 0.0% | 115.26 | 21/21（满秩） | 20.614 |
| | Common_NoVRU（无车型统一池） | 1581.03 | 375.95 | 1530.0 | [1327.0, 1750.0] | 970.0–2725.0 | 0.0% | 89.20 | 18/18（满秩） | 20.415 |
| **`VRU_ALTER1`** (1/70, 1.43%) | RawART_PreFix（修复前） | 60.25 | 17.90 | 61.00 | [49.5, 74.5] | 25.0–80.0 | 0.0% | 17.96 | 19/20（无剔除） | **1,527.07** |
| | RawART_PostFix（修复后） | 47.95 | 12.18 | 50.50 | [37.3, 54.5] | 26.0–67.0 | 0.0% | 12.10 | 19/19（剔除 `电动二三轮`） | 0.985 |
| | Recon_TrueVRU（复原分轨） | 45.75 | 13.73 | 46.50 | [35.3, 57.3] | 19.0–69.0 | 0.0% | 13.15 | 21/21（满秩） | 0.990 |
| | Common_NoVRU（无车型统一池） | 44.80 | 12.83 | 46.00 | [36.5, 52.8] | 14.0–64.0 | 0.0% | 12.83 | 18/18（满秩） | 0.989 |

注：`Car_KWINK_abs` 与 `ROADSPEED` 在 70 例原始电动车中缺失数为 0（在全部 $N = 157$ 测试集中分别缺失 0 例与 1 例，详细分布见附带 Excel 工作簿 Sheet `Imputation_Quality_m20`）。修复后，`RawART_PostFix` 的全部连续变量插补分布、跨次波动与后验系数标准差均完全恢复正常，与 `Recon_TrueVRU` 和 `Common_NoVRU` 高度一致。

---

## 五、修复前后对照与 M0–M4 完整外部验证结果（交付项 5 & 6）

**指标合并与不确定性方法**：在每次多重插补 $m = 1, \dots, 20$ 上分别拟合训练模型并预测重庆测试集个体概率 $\hat{p}_{i,m}$，取跨插补均值 $\bar{p}_i = \frac{1}{20}\sum_{m=1}^{20} \hat{p}_{i,m}$ 作为每个样本的最终合并预测概率；基于 $\bar{p}_i$ 计算 AUC、Brier score、Calibration intercept（固定斜率=1 的逻辑回归截距）、Calibration slope（logit($\bar{p}_i$) 为唯一自变量的逻辑回归斜率）及 O/E 比值（$\sum y_i / \sum \bar{p}_i$）。95% CI 与配对差异（$\Delta\text{AUC}$、$\Delta\text{Brier}$）采用相同测试集上的配对非参数 Bootstrap（$B = 2{,}000$，固定种子 `2026`，以百分位法构建 95% CI，双侧 $p$ 值基于自举分布零点跨越比例计算）。**不确定性界定**：该配对 Bootstrap 反映给定 MI 合并预测概率下的测试集抽样不确定性，不包含训练集重抽样与多重插补步骤的额外估计方差（因此在小样本 12 例死亡下，总不确定性只会更宽）。

### 5.1 修复前后直接对比（同轨道独立插补 & 统一无车型插补池）

| 结局与模型 | 版本 / 插补轨道 | $n$ | Obs / Exp | AUC (95% CI) | Brier | Cal. Int | Cal. Slope | O/E |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| MAIS 3+ Raw ARTTEIL (Fixed) | **修复前（原 Table 9，含 Bug）** | 154 | 93 / 100.8 | **0.699** (0.607–0.782) | 0.216 | −0.231 | 1.562 | 0.922 |
| MAIS 3+ Raw ARTTEIL (Fixed) | **修复后（分轨插补，纯修 Bug）** | 154 | 93 / 99.0 | **0.729** (0.637–0.809) | 0.211 | −0.175 | 1.854 | 0.940 |
| MAIS 3+ Raw ARTTEIL (Fixed, M1) | 修复后（统一无车型池） | 154 | 93 / 99.2 | **0.722** (0.630–0.803) | 0.212 | −0.183 | 1.730 | 0.937 |
| MAIS 3+ Recon 4-cat (RPL-1RP) | 修复后（分轨插补，核对一致） | 154 | 93 / 96.7 | 0.720 (0.628–0.799) | 0.217 | −0.106 | 1.981 | 0.962 |
| MAIS 3+ Recon 4-cat (RPL-1RP, M4) | 修复后（统一无车型池） | 154 | 93 / 96.7 | 0.718 (0.628–0.798) | 0.216 | −0.105 | 1.974 | 0.962 |
| Fatality Raw ARTTEIL (Fixed+1Int) | **修复前（原 Table 9，含 Bug）** | 157 | 12 / 52.8 | **0.572** (0.407–0.729) | **0.164** | −2.021 | **0.290** | 0.227 |
| Fatality Raw ARTTEIL (Fixed+1Int) | **修复后（分轨插补，纯修 Bug）** | 157 | 12 / 47.4 | **0.629** (0.454–0.792) | **0.136** | −1.810 | **0.513** | 0.253 |
| Fatality Raw ARTTEIL (Fixed+1Int, M1) | 修复后（统一无车型池） | 157 | 12 / 48.3 | **0.632** (0.456–0.789) | 0.140 | −1.843 | 0.484 | 0.248 |
| Fatality Raw ARTTEIL (RPL+1Int) | 修复后（分轨插补，加可识别 RP） | 157 | 12 / 46.9 | 0.655 (0.496–0.800) | 0.134 | −1.792 | 0.549 | 0.256 |
| Fatality Recon 4-cat (RPL-HM) | 修复后（分轨插补，核对一致） | 157 | 12 / 48.5 | 0.664 (0.511–0.796) | 0.137 | −1.831 | 0.645 | 0.247 |
| Fatality Recon 4-cat (RPL-HM, M4) | 修复后（统一无车型池） | 157 | 12 / 48.7 | 0.663 (0.514–0.795) | 0.138 | −1.836 | 0.633 | 0.246 |

### 5.2 主对照实验 M0–M4 及敏感性模型完整指标（统一无车型 MICE 池，$m = 20$，全部 20/20 收敛）

| 结局 | 模型编号与规格 | 参数数 $k$ | $n$ (Obs / Exp) | AUC (95% CI) | Brier | Cal. Int (95% CI) | Cal. Slope (95% CI) | O/E (95% CI) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **MAIS 3+** | M0: No-Vehicle Fixed Logit | 19 | 154 (93 / 101.6) | 0.711 (0.620–0.791) | 0.215 | −0.26 (−0.59 to +0.08) | 1.60 (0.85–2.34) | 0.92 (0.81–1.04) |
| | M1: Raw ARTTEIL Fixed (`EV→Moto`) | 20 | 154 (93 / 99.2) | 0.722 (0.630–0.803) | 0.212 | −0.18 (−0.52 to +0.15) | 1.73 (0.95–2.51) | 0.94 (0.83–1.06) |
| | M1-Sens: Raw ARTTEIL Fixed (`EV→Bike`) | 20 | 154 (93 / 104.8) | 0.711 (0.621–0.791) | 0.218 | −0.36 (−0.69 to −0.03) | 1.50 (0.78–2.22) | 0.89 (0.78–1.01) |
| | M2: Reconstructed 3-cat Fixed Logit | 21 | 154 (93 / 98.2) | 0.703 (0.610–0.783) | 0.214 | −0.15 (−0.49 to +0.18) | 1.48 (0.77–2.19) | 0.95 (0.83–1.07) |
| | M3: Reconstructed 4-cat Fixed Logit | 22 | 154 (93 / 96.7) | 0.699 (0.605–0.780) | 0.214 | −0.11 (−0.44 to +0.23) | 1.47 (0.76–2.19) | 0.96 (0.85–1.09) |
| | **M4: Reconstructed 4-cat Final (RPL-1RP)** | 23 | 154 (93 / 96.7) | **0.718 (0.628–0.798)** | **0.216** | **−0.11 (−0.44 to +0.23)** | **1.97 (0.95–3.00)** | **0.96 (0.85–1.09)** |
| **Fatality** | M0: No-Vehicle Fixed (`+1Int`) | 20 | 157 (12 / 48.7) | 0.632 (0.456–0.790) | 0.142 | −1.86 (−2.45 to −1.26) | 0.48 (−0.24 to 1.20) | 0.25 (0.14–0.42) |
| | M1: Raw ARTTEIL Fixed (`+1Int, EV→Moto`) | 21 | 157 (12 / 48.3) | 0.632 (0.456–0.789) | 0.140 | −1.84 (−2.44 to −1.25) | 0.48 (−0.24 to 1.21) | 0.25 (0.14–0.43) |
| | M1-Sens-RP: Raw ARTTEIL RPL (`+1Int`) | 22 | 157 (12 / 47.7) | 0.649 (0.491–0.790) | 0.138 | −1.82 (−2.42 to −1.23) | 0.51 (−0.23 to 1.26) | 0.25 (0.15–0.43) |
| | M1-Sens-Bike: Raw ARTTEIL (`EV→Bike`) | 21 | 157 (12 / 49.3) | 0.636 (0.462–0.794) | 0.143 | −1.88 (−2.47 to −1.28) | 0.48 (−0.23 to 1.18) | 0.24 (0.14–0.42) |
| | M2: Reconstructed 3-cat Fixed (`+1Int`) | 22 | 157 (12 / 49.5) | 0.624 (0.452–0.781) | 0.145 | −1.88 (−2.48 to −1.29) | 0.45 (−0.28 to 1.17) | 0.24 (0.14–0.42) |
| | M3: Reconstructed 4-cat Fixed (`+1Int`) | 23 | 157 (12 / 48.3) | 0.639 (0.464–0.797) | 0.140 | −1.84 (−2.44 to −1.25) | 0.50 (−0.24 to 1.23) | 0.25 (0.14–0.43) |
| | M3b: Reconstructed 4-cat Fixed (`+2Int`) | 24 | 157 (12 / 49.1) | 0.656 (0.486–0.802) | 0.140 | −1.85 (−2.44 to −1.25) | 0.57 (−0.20 to 1.35) | 0.24 (0.14–0.42) |
| | **M4: Reconstructed 4-cat Final (RPL-HM)** | 25 | 157 (12 / 48.7) | **0.663 (0.514–0.795)** | **0.138** | **−1.84 (−2.44 to −1.23)** | **0.63 (−0.14 to 1.41)** | **0.25 (0.14–0.42)** |

---

## 六、配对性能差异与不确定性分析（交付项 8）

（$B = 2{,}000$ 配对 Bootstrap，$\Delta = \text{Model A} - \text{Model B}$）

| 结局 | 配对比较 | $\Delta\text{AUC}$ (95% CI) | Bootstrap $p$ | $\Delta\text{Brier}$ (95% CI) | Bootstrap $p$ |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **MAIS 3+** | M1 (Raw) vs. M0 (No-Veh) | +0.0113 (−0.0025, +0.0260) | 0.100 | −0.0029 (−0.0062, +0.0002) | 0.072 |
| | M2 (Recon 3-cat) vs. M1 (Raw) | −0.0192 (−0.0532, +0.0146) | 0.268 | +0.0023 (−0.0037, +0.0082) | 0.470 |
| | M3 (Recon 4-cat) vs. M2 (Recon 3-cat) | −0.0033 (−0.0289, +0.0225) | 0.794 | −0.0001 (−0.0047, +0.0040) | 0.993 |
| | M4 (RPL-1RP) vs. M3 (4-cat Fixed) | +0.0189 (−0.0231, +0.0588) | 0.353 | +0.0020 (−0.0096, +0.0129) | 0.741 |
| | **M4 (RPL-1RP) vs. M1 (Raw)** | **−0.0037 (−0.0587, +0.0530)** | **0.934** | **+0.0042 (−0.0080, +0.0145)** | **0.484** |
| | *SepTrack: Raw PostFix vs. PreFix* | +0.0303 (−0.0081, +0.0685) | 0.121 | −0.0048 (−0.0112, +0.0014) | 0.109 |
| | *SepTrack: Recon RPL vs. Raw PostFix* | −0.0099 (−0.0665, +0.0454) | 0.770 | +0.0055 (−0.0061, +0.0157) | 0.351 |
| **Fatality** | M1 (Raw) vs. M0 (No-Veh) | −0.0006 (−0.0046, +0.0028) | 1.000 | −0.0016 (−0.0021, −0.0011) | <0.001 |
| | M2 (Recon 3-cat) vs. M1 (Raw) | −0.0080 (−0.0277, +0.0120) | 0.463 | +0.0046 (+0.0023, +0.0068) | <0.001 |
| | M3 (Recon 4-cat) vs. M2 (Recon 3-cat) | +0.0155 (−0.0048, +0.0385) | 0.138 | **−0.0049 (−0.0081, −0.0021)** | **<0.001** |
| | M3b (Fixed+2Int) vs. M3 (Fixed+1Int) | +0.0167 (−0.0116, +0.0490) | 0.265 | +0.0000 (−0.0038, +0.0035) | 0.982 |
| | M4 (RPL-HM) vs. M3b (Fixed+2Int) | +0.0069 (−0.0558, +0.0523) | 0.812 | −0.0015 (−0.0053, +0.0022) | 0.413 |
| | M4 (RPL-HM) vs. M3 (Fixed+1Int) | +0.0236 (−0.0310, +0.0788) | 0.368 | −0.0016 (−0.0071, +0.0040) | 0.595 |
| | **M4 (RPL-HM) vs. M1 (Raw)** | **+0.0310 (−0.0349, +0.0946)** | **0.323** | **−0.0019 (−0.0082, +0.0044)** | **0.568** |
| | ***SepTrack: Raw PostFix vs. PreFix*** | **+0.0563 (+0.0162, +0.1015)** | **0.005** | **−0.0279 (−0.0394, −0.0170)** | **<0.001** |
| | *SepTrack: Recon RPL-HM vs. Raw PostFix* | +0.0351 (−0.0423, +0.1059) | 0.349 | +0.0014 (−0.0057, +0.0084) | 0.682 |

**关键统计解读**：
1. 在死亡结局中，修复 PMM Bug 本身带来的改善是显著的（分轨 `Raw PostFix vs. PreFix`：$\Delta\text{AUC} = +0.0563$, $p = 0.005$；$\Delta\text{Brier} = -0.0279$, $p < 0.001$）。原 Table 9 中 Raw ARTTEIL 死亡模型 AUC 暴跌至 `0.572`、Brier 恶化至 `0.164`、斜率跌至 `0.290`，**绝大部分源于 PMM 全零列方差爆炸 Bug**。
2. 修复 Bug 并统一协变量插补池后，重庆测试集仅含 **12 例死亡事件**，单模型 AUC 95% CI 宽度高达 ~0.30（例如 `0.46–0.79`），配对 $\Delta\text{AUC}$ 的 95% CI 全部跨零。**在现有小样本外部测试集下，没有任何证据支持“车型复原显著提升跨站 AUC”**。

---

## 七、AMAR 投稿级修订后 Table 9 与标准脚注（交付项 7）

**Table 9.** Controlled cross-era external validation on the 2023–2025 Chongqing site (leakage-free protocol; common no-vehicle MICE pool, $m = 20$).

| Outcome / Model Specification | $k$ | $n$ (Obs / Exp) | AUC (95% CI) | Brier | Cal. Int (95% CI) | Cal. Slope (95% CI) | O/E (95% CI) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *Serious injury (MAIS 3+)* | | | | | | | |
| M0: No-vehicle (Fixed logit) | 19 | 154 (93 / 101.6) | 0.711 (0.620–0.791) | 0.215 | −0.26 (−0.59, 0.08) | 1.60 (0.85, 2.34) | 0.92 (0.81–1.04) |
| M1: Raw ARTTEIL (Fixed logit; EV→Moto) | 20 | 154 (93 / 99.2) | 0.722 (0.630–0.803) | 0.212 | −0.18 (−0.52, 0.15) | 1.73 (0.95, 2.51) | 0.94 (0.83–1.06) |
| M2: Reconstructed 3-cat (Fixed logit) | 21 | 154 (93 / 98.2) | 0.703 (0.610–0.783) | 0.214 | −0.15 (−0.49, 0.18) | 1.48 (0.77, 2.19) | 0.95 (0.83–1.07) |
| M3: Reconstructed 4-cat (Fixed logit) | 22 | 154 (93 / 96.7) | 0.699 (0.605–0.780) | 0.214 | −0.11 (−0.44, 0.23) | 1.47 (0.76, 2.19) | 0.96 (0.85–1.09) |
| **M4: Reconstructed 4-cat (RPL-1RP, final)** | **23** | **154 (93 / 96.7)** | **0.718 (0.628–0.798)** | **0.216** | **−0.11 (−0.44, 0.23)** | **1.97 (0.95, 3.00)** | **0.96 (0.85–1.09)** |
| *Rider fatality* | | | | | | | |
| M0: No-vehicle (Fixed + Longit×Speed) | 20 | 157 (12 / 48.7) | 0.632 (0.456–0.790) | 0.142 | −1.86 (−2.45, −1.26) | 0.48 (−0.24, 1.20) | 0.25 (0.14–0.42) |
| M1: Raw ARTTEIL (Fixed + Longit×Speed; EV→Moto) | 21 | 157 (12 / 48.3) | 0.632 (0.456–0.789) | 0.140 | −1.84 (−2.44, −1.25) | 0.48 (−0.24, 1.21) | 0.25 (0.14–0.43) |
| M2: Reconstructed 3-cat (Fixed + Longit×Speed) | 22 | 157 (12 / 49.5) | 0.624 (0.452–0.781) | 0.145 | −1.88 (−2.48, −1.29) | 0.45 (−0.28, 1.17) | 0.24 (0.14–0.42) |
| M3: Reconstructed 4-cat (Fixed + Longit×Speed) | 23 | 157 (12 / 48.3) | 0.639 (0.464–0.797) | 0.140 | −1.84 (−2.44, −1.25) | 0.50 (−0.24, 1.23) | 0.25 (0.14–0.43) |
| M3b: Reconstructed 4-cat (Fixed + 2 speed int.) | 24 | 157 (12 / 49.1) | 0.656 (0.486–0.802) | 0.140 | −1.85 (−2.44, −1.25) | 0.57 (−0.20, 1.35) | 0.24 (0.14–0.42) |
| **M4: Reconstructed 4-cat (RPL-HM, final)** | **25** | **157 (12 / 48.7)** | **0.663 (0.514–0.795)** | **0.138** | **−1.84 (−2.44, −1.23)** | **0.63 (−0.14, 1.41)** | **0.25 (0.14–0.42)** |

*Note*: Models were trained on the seven historical sites (2018–2022, $N = 1{,}754$; MID effective $n = 1{,}711$ for MAIS 3+ and $n = 1{,}728$ for fatality) and evaluated on the 2023–2025 Chongqing test cohort ($n = 154$ for MAIS 3+, 93 events; $n = 157$ for fatality, 12 events) using a common leakage-free, covariate-only MICE pool excluding vehicle type ($m = 20$) so that non-vehicle covariates are identical across M0–M4. Under legacy raw ARTTEIL coding, 0 electric 2W/3W cases exist in the 2018–2022 training set versus 70 cases (44.6%) in Chongqing; consequently, M1 estimates only the identifiable bicycle-vs.-motorcycle contrast and maps unseen test electric vehicles to the fuel-motorcycle reference (mapping them to bicycles yielded nearly identical discrimination: MAIS 3+ AUC = 0.711, fatality AUC = 0.636). Individual predicted probabilities were pooled across $m = 20$ imputations prior to metric calculation; 95% CIs reflect test-set sampling uncertainty via 2,000 paired bootstrap replicates (conditioning on MI-pooled predictions). Separate-track imputation sensitivity analyses (with rank-deficiency filtering in PMM) yielded consistent results (MAIS 3+: Raw AUC = 0.729 vs. RPL-1RP = 0.720; Fatality: Raw AUC = 0.629 vs. RPL-HM = 0.664; all pairwise $\Delta\text{AUC}$ $p > 0.10$). Bold indicates the final reconstructed models.

---

## 八、Table 8、Table 10 及全文其他核心结果影响核查清单（交付项 9）

| 论文表/图 | 所用数据与插补轨 | 是否受 PMM Bug 影响 | 数值是否需更新 | 说明 |
| :--- | :--- | :---: | :---: | :--- |
| Table 1–4（样本描述与重构审计） | 原始/重构标签描述统计 | 否 | **否** | 未涉及 MICE/PMM |
| Table 5–7（主样本 RPL 模型与错编衰减） | 主样本 2018–2025 MICE | 否（全满秩） | **否** | 57% 主效应衰减、48% RP SD 低估、半合成覆盖率 17%→94.5% 全部稳健 |
| Table 8（Exp 1A/1B 时间稳定性 $D_2$） | 主样本 2018–2025 MICE | 否（全满秩） | **否** | 无需重算 |
| **Table 9（Exp 1C 重庆跨期外推）** | **Exp 1C 外推插补** | **是（Raw ARTTEIL 爆炸）** | **必须替换** | 替换为本文第七节的 M0–M4 对照表与脚注 |
| Table 10（8 站点 LOSO & 高低死亡率迁移） | 独立 LOSO / Tier MICE | 否（无活跃爆炸） | **否** | MAIS 3+ O/E 0.69–1.24 与 Fatality 校准严重漂移结论完全稳健 |

---

## 九、英文文稿逐段精确修改对照（交付项 10）

> 注：未修改原始 `.docx` 文件，以下均严格对照 `Manuscript_Translation-V1_Final-1221.docx` 原文段落编号（`[P6]`, `[P49]`, `[P81]`, `[P92]`, `[P96]`）提供可直接替换的 AMAR 风格学术英文文本。

### 1. Abstract (`[P6]`)
- **核查结果**：**无需修改**。摘要中未引用 `0.572` 或声称原始编码降低跨站 AUC，其核心陈述（84.2% 错编率、57% 主效应衰减、48% 随机参数标准差低估、17% vs. 94.5% 覆盖率、校正后 MAIS 3+ 跨站稳定而死亡模型校准漂移）全部成立。

### 2. Section 3 Methods (`[P49]`)
- **Original (`[P49]`)**:
  > First, in a cross-era external validation, models were trained on data from the seven historical sites in 2018–2022 (N = 1,754) and tested on the new Chongqing site in 2023–2025 (N = 157). Models using reconstructed vehicle types were compared with those using raw codes to quantify how miscoding propagates into cross-site predictions.
- **Revised**:
  > First, in a cross-era external validation, models were trained on data from the seven historical sites in 2018–2022 (N = 1,754) and tested on the new Chongqing site in 2023–2025 (N = 157). To isolate the incremental predictive effects of vehicle-type coding, category granularity, and model specification without confounding from imputation differences, we evaluated a controlled model hierarchy (M0–M4)—spanning a no-vehicle baseline (M0), raw ARTTEIL coding (M1), reconstructed three- and four-category fixed-parameters logit models (M2–M3), and the final reconstructed random parameters models (M4)—on a common, leakage-free covariate-only MICE pool excluding vehicle type ($m = 20$), with separate-track imputation examined as a sensitivity check. Because legacy raw codes contain zero electric two- or three-wheeler observations in the 2018–2022 training set (versus 44.6% in Chongqing), M1 estimates only the identifiable bicycle-versus-motorcycle contrast and maps unseen test electric vehicles to the fuel-motorcycle reference (with bicycle mapping evaluated in sensitivity analysis).

### 3. Section 4.4 Cross-site transferability (`[P81]`)
- **Original (`[P81]`, key sentences)**:
  > When models trained on the seven historical sites were applied to Chongqing (Table 9), the reconstructed MAIS 3+ model transferred reasonably well. Its predicted total closely matched the observed count and its discrimination was acceptable (AUC = 0.719), although the calibration slope was steep (1.99). The fatality model, by contrast, achieved only moderate discrimination (AUC = 0.664) and was severely miscalibrated, predicting 48.6 fatalities against 12 observed. **Using raw coding degraded performance for both outcomes: the MAIS 3+ calibration intercept worsened from −0.09 to −0.23 (a 2.5-fold increase in magnitude), and the fatality AUC fell from 0.664 to 0.572.**
- **Revised**:
  > When models trained on the seven historical sites were applied to Chongqing on the common covariate-only imputation pool (Table 9), the final reconstructed MAIS 3+ model (M4, RPL-1RP) transferred reasonably well, closely matching the observed event count (93 observed vs. 96.7 expected; O/E = 0.96, calibration intercept = −0.11) with acceptable discrimination (AUC = 0.718, 95% CI: 0.628–0.798), although the calibration slope was steep (1.97). The final reconstructed fatality model (M4, RPL-HM), by contrast, showed moderate discrimination (AUC = 0.663, 95% CI: 0.514–0.795) and severe miscalibration, predicting 48.7 fatalities against 12 observed (O/E = 0.25, calibration intercept = −1.84). Across the controlled M0–M4 hierarchy, pairwise differences in out-of-sample discrimination were small and statistically non-significant (all paired bootstrap $p \ge 0.10$): for MAIS 3+, raw coding (M1, AUC = 0.722) and the final reconstructed model (M4, AUC = 0.718; $\Delta\text{AUC} = -0.004$, 95% CI: −0.059 to +0.053) performed comparably, although M4 achieved a closer calibration intercept (−0.11 vs. −0.18). For rider fatality, separating electric two- and three-wheelers improved Brier score over three-category coding (M3 vs. M2: $\Delta\text{Brier} = -0.0049$, 95% CI: −0.0081 to −0.0021) and adding speed interactions and random parameters raised point-estimate discrimination from 0.632 (M1) to 0.663 (M4; $\Delta\text{AUC} = +0.031$, 95% CI: −0.035 to +0.095), but with only 12 fatal events these AUC gains were well within sampling uncertainty. Separate-track imputation sensitivity analyses yielded the same substantive pattern.

### 4. Section 5 Discussion (`[P92]`, optional addition after sentence 2)
- **Recommended addition**:
  > Notably, while legacy vehicle-type misclassification severely biased in-sample parameter estimates, heterogeneity variance, and temporal stability tests (Tables 5–8), its incremental effect on out-of-sample discrimination in the Chongqing cohort (Table 9) was modest and statistically inconclusive—underscoring that severe inferential distortion does not always manifest as large AUC losses in small external validation samples where strong physical predictors (such as passenger-car impact speed) dominate ranking.

### 5. Section 6 Conclusions (`[P96]`)
- **Original (`[P96]`, sentence 5)**:
  > Legacy codebook discontinuities, in turn, systematically distort downstream inference: they attenuate vehicle-type effects, understate random-parameter heterogeneity, weaken speed interactions, and degrade both temporal stability tests **and cross-site discrimination**.
- **Revised**:
  > Legacy codebook discontinuities, in turn, systematically distort downstream inference: they attenuate vehicle-type effects, understate random-parameter heterogeneity, weaken speed interactions, and distort temporal stability tests, **even though their incremental impact on out-of-sample cross-site discrimination was modest and statistically inconclusive in the small Chongqing external cohort (12 fatalities)**.

---

## 十、十大核心科学问题客观回答与 AMAR 投稿就绪评估（交付项 11）

1. **修复 PMM Bug 后，Raw ARTTEIL 模型的性能发生了多大变化？**  
   变化显著。在分轨插补下，MAIS 3+ AUC 从 `0.699` 升至 `0.729`（$\Delta = +0.030$, $p = 0.121$），校准截距从 `-0.231` 改善至 `-0.175`；Fatality AUC 从 `0.572` 显著回升至 `0.629`（$\Delta = +0.056$, $p = 0.005$），Brier 从 `0.164` 显著降至 `0.136`（$\Delta = -0.028$, $p < 0.001$），校准斜率从 `0.290` 恢复至 `0.513`。
2. **原 Table 9 中 Raw 与 Reconstructed 的差异有多少在修复后仍然存在？**  
   对于 MAIS 3+，原表看似存在的 AUC 优势（`0.719` vs. `0.699`）在修复后完全消失（统一池 `0.718` vs. `0.722`，分轨 `0.720` vs. `0.729`），仅保留轻微的校准截距优势（`-0.105` vs. `-0.183`）。对于 Fatality，原表高达 `0.092` 的 AUC 差距（`0.664` vs. `0.572`）缩窄为统一池下不显著的 `+0.031`（`0.663` vs. `0.632`，95% CI `[-0.035, +0.095]`，$p = 0.323$）。
3. **在统一模型规格和插补数据后，车型复原是否仍然改善跨站点预测？**  
   在现有重庆小样本（$N = 154/157$，12 例死亡）上，**固定规格下**（M2/M3 vs. M1）并未观测到具有统计显著性的跨站 AUC 改善：MAIS 3+ 甚至略低（M2 `0.703`、M3 `0.699` vs. M1 `0.722`，$p > 0.26$）；Fatality 上 M3（`0.639`）仅比 M1（`0.632`）微增 `+0.0075`（不显著）。
4. **原始车型编码是否比完全不使用车型信息具有更高的预测价值？**  
   效果非常微弱且不显著。M1 vs. M0 在 MAIS 3+ 上 $\Delta\text{AUC} = +0.0113$（$p = 0.100$），在 Fatality 上 $\Delta\text{AUC} = -0.0006$（$p = 1.000$）。这与历史训练集中原始编码仅能区分“人力自行车 vs. 其余”且重庆测试集人力自行车仅 3 例（1.9%）高度吻合。
5. **将复原三分类细化为四分类是否具有额外收益？**  
   在 MAIS 3+ 上无预测收益（M3 vs. M2：$\Delta\text{AUC} = -0.0033$, $p = 0.794$）。在 Fatality 上，四分类相较三分类显著改善了概率准确度（$\Delta\text{Brier} = -0.0049$, 95% CI `[-0.0081, -0.0021]`, $p < 0.001$）并给出正向 AUC 点估计增量（`+0.0155`, $p = 0.138$），支持四分类在死亡风险刻画上的合理性，但受 12 例事件限制未能达到 AUC 显著性。
6. **引入随机参数及速度交互结构是否具有额外预测收益？**  
   呈现正向点估计趋势但统计上均不显著：MAIS 3+ 中 M4 vs. M3 $\Delta\text{AUC} = +0.0189$（$p = 0.353$）；Fatality 中速度交互项（M3b vs. M3）带来 `+0.0167`（$p = 0.265$），叠加随机参数（M4 vs. M3b）再增 `+0.0069`（$p = 0.812$），综合增益（M4 vs. M3）为 `+0.0236`（$p = 0.368$）。
7. **车型错编是否可能明显扭曲参数推断，却仅对样本外预测性能产生有限影响？**  
   **是的，这正是计量经济学中“推断偏差 vs. 预测排序（Inference vs. Prediction）”的经典现象**。在碰撞严重程度模型中，样本外 AUC 主要由撞击速度（`Car_VK`）、车重、头盔、碰撞形态等强物理决定因素驱动；即使车型虚拟变量存在严重衰减（-57%）和异质性低估（-48%），只要这些物理协变量未受损，小样本外推 AUC 的变化就可能保持有限。这一机制在讨论中如实阐述，反而能大幅提升 AMAR 审稿人的信任度。
8. **修复后，MAIS 3+ 与 Fatality 在跨站点校准方面的差异是否仍然成立？**  
   **完全成立且极其稳健**。在 M0–M4 所有模型中，MAIS 3+ 在重庆测试集的 O/E 稳定在 `0.92–0.96`（截距 `-0.26` 至 `-0.11`），而 Fatality 的 O/E 恒定在 `0.24–0.25`（截距 `-1.88` 至 `-1.84`，预测 ~48–49 例 vs. 实测 12 例）。这印证了论文核心结论：死亡模型的跨站不可迁移性主要由站点纳入阈值导致的基线死亡率差异驱动，而非车型编码或区分度崩溃。
9. **Table 8、Table 10 及全文其他核心结果是否需要同步更新？**  
   **不需要**。全项目 160 次 PMM 审计确认 Table 5–8 与 Table 10 均无活跃秩亏爆炸，数值完全干净。
10. **当前结果是否仍然支持论文摘要、Discussion 和 Conclusions 中的原有论断？**  
    支持 **90% 以上**的核心论断（包括摘要全部内容、Tables 5–8 错编推断偏差与时间稳定性、Table 10 跨站校准差异），**但不再支持 Section 4.4 `[P81]` 与 Section 6 `[P96]` 中关于“原始编码导致跨站死亡 AUC 从 0.664 跌至 0.572 / 显著降低跨站区分度”的论断**，必须按第九节文本对照进行诚实修订。

### AMAR 投稿就绪最终判定
- **若不修改原 Table 9 与 `[P81]`/`[P96]`**：**不可投稿**（存在实质性代码 Bug 导致的伪结论，一旦审稿人要求核查代码或复现数据将构成致命拒稿缺陷）。
- **按本报告替换 Table 9、修正 `[P49]`/`[P81]`/`[P96]` 并归档修复后的防秩亏代码后**：**完全达到 AMAR 投稿标准**。论文的核心科学贡献（多分类非对称错编对 RPL 参数与随机异质性的衰减效应、分层盲审多重插补框架、以及 MAIS 3+ 与 Fatality 跨站校准机制的根本分野）全部经受住了最严格的代码审计与对照检验，且修正后的诚实表述（区分参数推断偏差与小样本外部 AUC 表现）更加严谨、经得起顶级期刊同行评议。
