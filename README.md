# Predicting Red Wine Quality with Statistical Learning
**UCI Red Wine Quality Dataset · MSc Machine Learning · ISIK University · 2025**

| | |
|---|---|
| **Team** | Jafar (Resampling & Subset Selection) · Emil (Shrinkage & Dimensionality Reduction) |
| **Dataset** | UCI Red Wine Quality — 1 599 samples, 11 physicochemical features, target: quality (3–8) |
| **Task** | Regression (ordinal target treated as continuous) |
| **Best Test MSE** | 0.4112 · Best Test R² = 0.351 |

## 1 · Motivation

The central research question is: **can 11 physicochemical measurements (acidity, sulfur dioxide, alcohol content, etc.) of Portuguese *Vinho Verde* red wine predict expert quality scores reliably and automatically?**

The dataset presents three concrete modelling challenges: (1) **multicollinearity** among features (fixed acidity, citric acid, and density are strongly correlated); (2) a **low signal-to-noise ratio** — the best single predictor, alcohol, has |r| = 0.476, and full OLS achieves R² ≈ 0.36; and (3) **class imbalance** — scores 5 and 6 represent 82 % of all observations, while scores 3 and 8 together account for fewer than 2 %.

## 2 · Methods

### 2.1 Resampling
We fit univariate polynomial regression on the best single feature (alcohol) for degrees 1–10 and estimated out-of-sample error using three cross-validation schemes — **K=5-Fold**, **K=10-Fold**, and **Leave-One-Out CV (LOOCV)** on a 200-sample subset — and **Bootstrap OOB** (B=150 resamples). K-Fold balances bias and variance in the error estimate; LOOCV is nearly unbiased but exhibits high estimator variance when training sets share n−1 samples.

![](image.png)

### 2.2 Best-Subset Selection
An exhaustive search over all **2¹¹ = 2 048 subsets** of 11 predictors was conducted. For each size k = 1 … 11, the best subset was selected by minimising five criteria: **Mallows' Cₚ**, **AIC**, **BIC**, **Adjusted R²**, and **5-Fold CV MSE**. BIC applies the heaviest complexity penalty (log n factor); Cp and AIC use a factor of 2.

![](image-1.png)

### 2.3 Shrinkage: Ridge and Lasso
**Ridge regression** (L2 penalty) shrinks all coefficients continuously toward zero but never to exactly zero. **Lasso** (L1 penalty) simultaneously shrinks and performs automatic variable selection. Optimal regularisation parameters were found via 5-fold cross-validation: `RidgeCV` over 100 log-spaced λ ∈ [10⁻⁴, 10⁴] and `LassoCV` over 60 values ∈ [10⁻⁴, 10]. A **Bias-Variance decomposition** was computed via bootstrap (B=50, 20 λ values) to visualise the tradeoff explicitly.

![](image-2.png)

### 2.4 Dimensionality Reduction: PCR and PLS
**Principal Component Regression (PCR)** first projects features into PCA space (unsupervised — maximises explained variance) then regresses on the top k components. **Partial Least Squares (PLS)** computes latent components that maximise covariance with the response (supervised). Component count for both methods was tuned by 5-fold CV over k = 1 … 11.

![](image-3.png)

## 3 · Experiments & Results

### 3.1 Baseline
A **full OLS linear regression** on all 11 standardised features serves as the primary baseline.
> **Baseline: Test MSE = 0.4112, Test R² = 0.351, Train R² = 0.361**

The negligible gap between train and test R² (0.010) indicates minimal overfitting for the linear model.

### 3.2 Resampling — MSE vs Polynomial Degree

| Degree | K=5 | K=10 | LOOCV | Bootstrap |
|-------:|--------:|--------:|--------:|----------:|
| 1 | 0.5053 | 0.5050 | 0.5088 | 0.5060 |
| **3** ★ | **0.5019** | **0.5024** | 0.5184 | **0.5033** |
| 5 | 0.5150 | 0.5193 | **0.4991** | 0.5169 |
| 7 | 0.6271 | 0.7571 | 0.5098 | 0.7136 |
| 9 | 11.052 | 7.900 | 1.186 | 5.644 |

★ = optimal for that method

**K=5, K=10, and Bootstrap unanimously identify degree 3 as optimal.** LOOCV selects degree 5 — a known pathology: when n−1 training sets are nearly identical, the LOOCV error estimator has inflated variance and can misidentify the optimum. Beyond degree 7, K-fold MSE explodes due to polynomial collinearity; Bootstrap similarly collapses at degree 10 (MSE = 18.6). **Conclusion: prefer K=5 or K=10 CV for this dataset.**

### 3.3 Best-Subset Selection

| k | Cₚ | AIC | BIC | Adj R² | CV MSE | Optimal for |
|--:|------:|--------:|--------:|-------:|-------:|------------|
| 5 | 22.48 | 3172.77 | 3205.03 | 0.3495 | 0.4284 | — |
| **6** | 10.38 | 3160.70 | **3198.34** | 0.3548 | 0.4260 | **BIC** |
| **7** | **6.68** | **3156.98** | 3200.00 | 0.3567 | **0.4248** | **Cₚ, AIC, CV** |
| **8** | 7.55 | 3157.84 | 3206.23 | **0.3567** | 0.4267 | **Adj R²** |
| 11 | 12.00 | 3162.28 | 3226.80 | 0.3561 | 0.4288 | — |

**Majority vote (Cₚ, AIC, 5-CV) selects k = 7.** BIC's heavier log-n penalty favours k = 6; Adjusted R² marginally prefers k = 8 but is essentially flat from k = 7 onward (Δ = 0.0001). The three features **consistently absent** from subsets up to k = 7 are *fixed acidity*, *residual sugar*, and *density* — redundant given the remaining predictors. This is independently confirmed by Lasso (Section 3.4). **Recommendation: 7-predictor model.**

### 3.4 Shrinkage

| Model | Opt λ | Test MSE | Test R² | Non-zero coefs |
|-------|------:|---------:|--------:|---------------:|
| OLS | — | 0.4112 | 0.3514 | 11 / 11 |
| **Ridge** | **79.25** | **0.4114** | **0.3511** | 11 / 11 |
| Lasso | 0.0089 | 0.4135 | 0.3478 | 8 / 11 |

**Ridge zeroes nothing** (L2 geometry never produces sparsity) but shrinks all coefficients toward zero. The **large optimal λ = 79.25 is diagnostic**: it reflects the multicollinearity identified earlier — all coefficients require simultaneous shrinkage for variance reduction. Bias-Variance analysis confirms Ridge reduces estimator variance from ~0.006 to ~0.002 as λ increases from 0.01 to 1000, but irreducible bias rises beyond λ ≈ 90, making λ ≈ 89 the empirical optimum.

**Lasso at λ = 0.0089 zeroes exactly three features**: `fixed acidity`, `residual sugar`, `density` — matching the subset selection result precisely. Despite this sparsity, Lasso's test MSE (0.4135) is **slightly worse** than OLS. This is a **negative result**: Lasso over-regularises at the CV-optimal λ, because the excluded features carry residual signal even though they are partially redundant.

The dominant features across all models are **alcohol** (β ≈ +0.31) and **volatile acidity** (β ≈ −0.19), consistent with known oenological principles.

### 3.5 Dimensionality Reduction: PCR vs PLS

| Method | Opt k | CV MSE | vs OLS baseline |
|--------|------:|-------:|----------------:|
| OLS (baseline) | 11 | 0.4288 | — |
| PCR | 10 | 0.4284 | −0.09 % |
| **PLS** | **7** | **0.4284** | −0.09 % |

**PCR requires 10 of 11 components** to match OLS — PCA's unsupervised variance maximisation is misaligned with the response. The first 9 PCs explain 97.8 % of feature variance yet the 10th PC (explaining only 1.6 % of feature variance) is still predictively relevant. **PLS achieves the same CV-MSE in only 7 components** (36 % fewer), confirming that its supervised projection — maximising feature-response covariance — is far more sample-efficient for this task.

PC1 (28.2 % variance) represents the **acidity/density axis**: high loadings on fixed acidity (+0.49), citric acid (+0.46), and negative loading on pH (−0.44). PC2 (17.5 %) is the **sulfur dioxide axis**: strong positive loadings on free SO₂ (+0.51) and total SO₂ (+0.57), negative on alcohol (−0.39). Neither PC alone is highly correlated with quality; their predictive value only emerges in combination.

### 3.6 Final Model Comparison

| Model | Test MSE | Test R² | Train R² | Overfit Gap |
|-------|----------:|--------:|--------:|------------:|
| OLS (all 11) | **0.4112** | **0.3514** | 0.3612 | 0.0098 |
| Ridge (λ=79.25) | 0.4114 | 0.3511 | 0.3598 | 0.0087 |
| Lasso (λ=0.0089) | 0.4135 | 0.3478 | 0.3589 | 0.0111 |
| PCR (k=10) | **0.4112** | **0.3514** | 0.3607 | 0.0094 |
| PLS (k=7) | 0.4113 | 0.3513 | 0.3611 | 0.0098 |

All five models produce essentially identical test performance (MSE range: 0.0023). No method substantially outperforms full OLS. Ridge and PLS offer marginal parsimony benefits; Lasso produces the most interpretable sparse model at a small accuracy cost.

## 4 · Error Analysis & Limitations

**Ceiling at R² ≈ 0.36.** The consistent R² ceiling across all linear models indicates that the relationship between physicochemical features and quality is substantially nonlinear, or that important covariates (grape variety, vintage, producer) are absent from the dataset. Nonlinear models (Random Forest, Gradient Boosting) are expected to unlock meaningfully higher performance.

**Ordinal target mismatch.** Treating the discrete quality score (3–8) as a continuous variable ignores its ordinal structure. An ordinal logistic regression or threshold-based approach could better exploit the natural ordering.

**Class imbalance.** Scores 5 and 6 constitute 82 % of observations. MSE as an evaluation metric is dominated by errors on these majority classes. Per-class performance (especially for rare scores 3 and 8) is likely poor and masked by aggregate MSE.

**LOOCV pathology.** LOOCV consistently disagrees with K-fold CV in the polynomial degree experiment. This is attributable to the high variance of the LOOCV estimator when n−1 training sets are nearly identical — a well-documented phenomenon for smooth loss functions.

## 5 · Team Contributions

**Jafar** led Sections 1a–b, 2a and 2b. He designed and implemented all cross-validation experiments (`poly_cv()`) and Bootstrap OOB estimation (`bootstrap_mse()`), conducted exhaustive best-subset search (`subset_metrics()`), and identified the degree-3 polynomial optimum and the LOOCV high-variance pathology. He justified the 7-predictor recommendation via majority-vote across Cₚ, AIC, and CV criteria. *Exam scope: CV bias-variance tradeoff, Cₚ derivation, BIC vs AIC penalty, why LOOCV is unreliable here.*

**Emil** led Section 2c. He built the PCR and PLS pipelines, tuned component count by CV, and interpreted PCA loadings (PC1: acidity axis; PC2: sulfur axis). He identified the three Lasso-zeroed features and explained why PLS outperforms PCR in component efficiency. *Exam scope: L1 vs L2 geometry, Ridge never-zero property, PCA objective vs PLS supervision, interpretation of the large Ridge λ.*
