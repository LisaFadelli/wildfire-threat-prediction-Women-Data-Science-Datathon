# 🔥 Wildfire Threat Prediction — WiDS Global Datathon 2026

> **Can we predict which wildfires will threaten communities — and how quickly — using only the first 5 hours of data after ignition?**

This project tackles that question as part of the [WiDS Worldwide Global Datathon 2026](https://www.kaggle.com/competitions/WiDSWorldWide_GlobalDathon26) on Kaggle, framing it as a **survival analysis problem** rather than a standard classification task.

> ⚙️ *This project is actively evolving. Additional models, advanced feature engineering, and ensemble strategies are planned to further improve prediction accuracy. See the roadmap at the bottom of this page.*

---

## 🌍 Real-World Problem

When a wildfire ignites, emergency managers face an urgent question: which communities need to evacuate — and how soon? Waiting hours for more data is not an option. This model provides calibrated risk probabilities within the first 5 hours of ignition, enabling faster and more targeted evacuation decisions.

**Three research questions drive the work:**
1. Which fires will reach populated areas?
2. How quickly will they get there?
3. Which communities should prepare first?

---

## 🎯 Task Definition

**Input:** 35 features captured in the first 5 hours post-ignition (t₀ to t₀+5h) — fire size, growth rate, distance to evacuation zones, spread direction, and data quality flags.

**Output:** For each fire in the test set, predict the probability of hitting an evacuation zone at four horizons:

| Column | Horizon | Metric Weight |
|--------|---------|--------------|
| `prob_12h` | 12 hours | — |
| `prob_24h` | 24 hours | 30% |
| `prob_48h` | 48 hours | **40% (highest)** |
| `prob_72h` | 72 hours | 30% |

**Why survival analysis?** Two fires can have the same outcome (hit or not hit) but very different timings. Standard classifiers ignore the timing entirely. Survival models learn from both — including **censored** observations (fires that never hit within 72h but were safely observed for 61+ hours). Discarding censored fires would lose 69% of the training data and introduce bias.

---

## 📊 Dataset

| Split | Rows | Columns |
|-------|------|---------|
| Train | 221 | 37 (35 features + 2 targets) |
| Test  | 95  | 32 (35 features − redundant pairs) |

**Targets:**
- `event` — 1 if fire hit evac zone within 72h, 0 if censored
- `time_to_hit_hours` — actual hit time (event=1) or last observed time (event=0)

**Class balance:** 31% hit (69 fires) / 69% censored (152 fires)

---

## 🔬 Methodology

### 1. Exploratory Data Analysis

A structured EDA covering four dimensions:

**Target analysis**
- Kaplan-Meier survival curves (global and stratified)
- Hit vs censored median comparison — mean and median both analysed to separate outlier-driven effects from structural signals

**Feature distributions**
- Skewness mapping: 10 features with |skew| > 10 requiring log transformation
- Zero-inflation analysis: 89% of growth and movement features are structurally zero when `low_temporal_resolution = 1` (single perimeter observation — movement cannot be computed, not that the fire didn't move)
- Temporal features: ignition hour and month distributions

**Feature → target relationships**
- Correlation analysis with `event` and `time_to_hit_hours` separately
- Distance deep dive: fires beyond ~32km **never** hit within 72h — a hard non-linear threshold

**Feature → feature relationships**
- Correlation heatmap
- 5 near-perfectly correlated pairs identified (|corr| ≥ 0.9) and resolved

**Key EDA findings:**

| Finding | Value |
|---------|-------|
| Median distance — hit fires | **2.4 km** |
| Median distance — censored fires | **129 km** |
| P(hit by 48h) — fires < 8km away | **95%** |
| P(hit by 48h) — fires > 32km away | **0%** |
| P(hit by 48h) — active data quality | **63%** |
| P(hit by 48h) — poor data quality | **20%** |
| Median time-to-hit (when fires DO hit) | **4 hours** |

---

### 2. Data Cleaning

Dropped one member from each redundant correlated pair:

| Dropped | Kept | Correlation |
|---------|------|------------|
| `relative_growth_0_5h` | `area_growth_rel_0_5h` | 1.00 |
| `projected_advance_m` | `dist_change_ci_0_5h` | 1.00 |
| `area_growth_rate_ha_per_h` | `area_growth_abs_0_5h` | 0.991 |
| `radial_growth_m` | `centroid_displacement_m` | 0.989 |
| `radial_growth_rate_m_per_h` | `centroid_speed_m_per_h` | 0.989 |

---

### 3. Feature Engineering

All features motivated by specific EDA findings:

| Feature | Type | Motivation |
|---------|------|-----------|
| `is_active` | binary flag | 73% of fires have structural zeros in growth — distinguishes "unknown" from "zero growth" |
| `active_x_growing` | interaction | Active fires that are also growing show highest hit rates |
| `zone_critical` | binary flag | Distance < 5km — highest urgency zone |
| `zone_warning` | binary flag | Distance 5–10km — elevated risk zone |
| `safe_zone` | binary flag | Distance ≥ 10km — consistent with Q3/Q4 zero hit rate |
| `fire_urgency` | composite | `num_perimeters × closing_speed` — combines observation richness with movement |
| `log_area_to_dist_ratio` | log ratio | Normalised fire size relative to proximity |
| `hour_sin` / `hour_cos` | cyclical | Preserves circular nature of hour (hour 23 is close to hour 0) |
| `month_sin` / `month_cos` | cyclical | Preserves circular nature of month |

---

### 4. Model: Random Survival Forest

**Why RSF over Cox PH:**
Cox Proportional Hazards assumes that survival curves for different subgroups are proportional (they should never cross). The stratified KM curves showed clearly that Q1 and Q2 distance groups have fundamentally different curve shapes — violating this assumption. RSF makes no distributional assumptions and captures the non-linear distance threshold naturally through tree splits.

**Configuration:**

```python
RandomSurvivalForest(
    n_estimators=100,
    min_samples_leaf=5,   # prevents overfitting on small dataset (~177 train rows per fold)
    max_features='sqrt',  # √35 ≈ 6 features per split — introduces tree diversity
    random_state=42
)
```

**Validation strategy:** Stratified 5-fold cross-validation, stratifying on `event` to preserve the 31/69 class split in every fold.

---

### 5. Evaluation

**Competition metric:**
```
Hybrid Score = 0.3 × C-index + 0.7 × (1 − Weighted Brier Score)
Weighted Brier = 0.3 × Brier@24h + 0.4 × Brier@48h + 0.3 × Brier@72h
```

| Metric | Meaning |
|--------|---------|
| **C-index** | Ranking quality — does the model correctly identify which fires are more urgent? (0.5 = random, 1.0 = perfect) |
| **Brier Score** | Calibration quality — are predicted probabilities accurate, not just well-ranked? |

**Cross-validation results:**

| Metric | Mean | Std |
|--------|------|-----|
| C-index | — | — |
| Weighted Brier | — | — |
| **Hybrid Score** | — | — |

*Results will be updated after Kaggle submission.*

---

### 6. Submission Pipeline

```
Fit RSF on full train set
    ↓
Predict survival function S(t) for each test fire
    ↓
P(hit by t) = 1 − S(t) at t = 12h, 24h, 48h, 72h
    ↓
Validation checks: monotonicity, bounds, sanity
    ↓
submission.csv
```

**Pre-submission checks:**
- ✅ Monotonicity: P(12h) ≤ P(24h) ≤ P(48h) ≤ P(72h) for every fire
- ✅ Bounds: all probabilities in (0, 1)
- ✅ Sanity: mean P(hit by 48h) ≈ 31% (consistent with training event rate)

---

## 🛠️ Tech Stack

| Tool | Purpose |
|------|---------|
| `pandas` / `numpy` | Data manipulation |
| `matplotlib` / `seaborn` | Visualisation |
| `lifelines` | Kaplan-Meier survival curves |
| `scikit-survival` | Random Survival Forest, C-index, Brier score |
| `scikit-learn` | Stratified cross-validation |

---

## 📁 Repository Structure

```
├── europeteam-rst-version-1.ipynb   # Full pipeline notebook
├── submission.csv                    # Kaggle submission file
└── README.md                         # This file
```

---

## 🗺️ Roadmap

This project will continue to evolve. Planned improvements include:

- [ ] **Hyperparameter tuning** — grid search over `n_estimators`, `min_samples_leaf`, `max_features`
- [ ] **Additional models** — XGBoost AFT (Accelerated Failure Time) as a complementary survival model
- [ ] **Ensemble / blending** — combine RSF and XGBoost AFT survival curves for better calibration
- [ ] **Advanced feature engineering** — deeper interaction features between distance, growth, and data quality
- [ ] **Probability calibration** — Platt scaling on P(hit by 48h) to improve Brier score
- [ ] **Feature importance analysis** — SHAP values to understand which features drive predictions most

---

## 👩‍💻 Author

Built as part of the WiDS Worldwide Global Datathon 2026.  
Feedback and suggestions welcome via GitHub Issues.
