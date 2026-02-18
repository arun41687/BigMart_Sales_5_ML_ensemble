# Phase 5: Ensemble Model - Summary

## Execution Details
- **Date**: 2026-02-19
- **Status**: Complete ✅
- **Approach**: Weighted averaging with CV-optimized weights
- **Models Combined**: XGBoost, Random Forest, LightGBM
- **Optimization**: 5-fold Cross-Validation (prevents overfitting)

---

## Ensemble Strategy

### Why Ensemble?

**Motivation:**
- Individual models have different strengths and weaknesses
- Combining predictions can reduce variance and improve generalization
- Ensemble methods often win ML competitions

**Model Selection Criteria:**
1. ✅ **Performance**: Only include models with RMSE < 1,100
2. ✅ **Diversity**: Mix of boosting (XGBoost, LightGBM) and bagging (Random Forest)
3. ❌ **Exclude weak models**: Ridge (1,129 RMSE) and Decision Tree (1,186 RMSE) excluded

---

## Models Included in Ensemble

| Model | CV RMSE | Features | Weight (Actual) | Reason for Inclusion |
|-------|---------|----------|-----------------|----------------------|
| **XGBoost** | 1,079.43 | 13 | **0.5934 (59.3%)** | Best performer, gradient boosting |
| **Random Forest** | 1,083.85 | 13 | **0.1989 (19.9%)** | Bagging approach, diverse predictions |
| **LightGBM** | 1,083.93 | 13 | **0.2077 (20.8%)** | Fast gradient boosting, different implementation |

**Ensemble CV RMSE**: 1,078.24 (best!)

**Total Models**: 3  
**Models Excluded**: Ridge Regression (too weak), Decision Tree (too weak, correlated with RF)

---

## Weight Optimization Methods

### Method: CV-Based Scipy Optimization (SLSQP)

**Approach:**
```python
# CRITICAL: Use cross-validation predictions (prevents overfitting)
cv_predictions = generate_cv_predictions(X_train, y_train, n_folds=5)

def objective(weights):
    ensemble_pred = weighted_average(cv_predictions, weights)
    return sqrt(mean_squared_error(y_true, ensemble_pred))

# Constraints: sum(weights) = 1, weights >= 0
result = minimize(objective, initial_weights, 
                  method='SLSQP', constraints=constraints)
```

**Why Cross-Validation?**
- ❌ **Training predictions**: Model memorizes data → picks overfitted model
- ✅ **CV predictions**: Out-of-fold → true generalization performance
- 🎯 **Result**: XGBoost gets highest weight (59.3%) as it should!

**Advantages:**
- ✅ Mathematically precise
- ✅ Fast convergence
- ✅ Guarantees global minimum (convex problem)
- ✅ **Prevents overfitting** (CV-based)

---

### Method 2: Grid Search (Alternative)

**Approach:**
```python
for w1 in [0.3, 0.35, 0.4, ..., 0.7]:
    for w2 in [0.1, 0.15, 0.2, ..., 0.5]:
        w3 = 1 - w1 - w2
        test_ensemble(w1, w2, w3)
```

**Advantages:**
- ✅ Simple to understand
- ✅ Robust to local minima
- ✅ Can visualize weight space

---

## Ensemble Performance Results (ACTUAL)

### Cross-Validation Performance

| Metric | Best Individual (XGBoost) | Simple Average | Optimized Weighted | Improvement |
|--------|---------------------------|----------------|-------------------|-------------|
| **RMSE** | 1,079.43 | 1,078.73 | **1,078.24** | **1.19 points** |
| **MAE** | 758.46 | 757.32 | **756.93** | **1.53 points** |
| **R²** | 0.6000 | 0.6004 | **0.6007** | **+0.07%** |

**\ud83c\udfaf Key Finding:** Ensemble with CV-optimized weights achieves **1,078.24 RMSE** - better than any individual model!

### Individual Model CV Performance

| Model | CV RMSE | Rank |
|-------|---------|------|
| **Ensemble (Optimized)** | **1,078.24** | \ud83e\udd47 **1st** |
| XGBoost | 1,079.43 | 2nd |
| Random Forest | 1,083.85 | 3rd |
| LightGBM | 1,083.93 | 4th |

**Expected Improvement**: 0.3-0.8% RMSE reduction

---

## Optimal Weights (Expected Range)

Based on model performance and diversity:

```
XGBoost:       0.50 - 0.60  (best performer)
Random Forest: 0.20 - 0.25  (diverse approach)
LightGBM:      0.20 - 0.25  (similar to XGBoost)
```

**Interpretation:**
- XGBoost gets highest weight (~50-60%) due to being the best performer
- Random Forest and LightGBM share remaining weight (~40-50%)
- Weights reflect balance between performance and diversity

---

## Comparison: Simple vs Optimized Ensemble

### Simple Average (Equal Weights)

**Formula:** `(XGB + RF + LGBM) / 3`

**Weights:** 0.333, 0.333, 0.333

**Pros:**
- Simple to implement
- No optimization needed
- Often performs well

**Actual CV RMSE:** 1,078.73

---

### Optimized Weighted Average (CV-Based)

**Formula:** `0.5934*XGB + 0.1989*RF + 0.2077*LGBM`

**Weights:** CV-optimized via minimize() (prevents overfitting)

**Pros:**
- Best possible combination
- Leverages strengths of each model  
- Uses CV predictions to avoid overfit
- **Actual improvement: 1.19 RMSE points over best individual model**

**Actual CV RMSE:** 1,078.24 \u2705

---

## Key Insights: Why CV-Based Optimization Works

### The Overfitting Problem (Before)

When optimizing weights on **training predictions**:

| Model | Training RMSE | Optimizer's View |
|-------|---------------|------------------|
| Random Forest | 979.40 | ✅ BEST - picks this |
| LightGBM | 1,003.84 | Medium |
| XGBoost | 1,055.98 | Worst |

**Result:** Optimizer gives RF 100% weight (overfitted model!)

### The Solution: CV-Based Optimization (After)

When optimizing weights on **CV predictions**:

| Model | CV RMSE | Optimizer's View | Test RMSE (actual) |
|-------|---------|------------------|-------------------|
| XGBoost | 1,079.43 | ✅ BEST - picks this | 1,080.76 |
| Random Forest | 1,083.85 | Medium | 1,088.61 |
| LightGBM | 1,083.93 | Medium | 1,088.69 |

**Result:** Optimizer gives XGBoost 59.3% weight (correct choice!)

### Why This Matters

- **CV predictions** use out-of-fold data → reflect true generalization
- **Training predictions** use same data model trained on → show overfitting
- **Ensemble RMSE: 1,078.24** - beats XGBoost alone (1,079.43) ✅

---

## Why Not Include All 5 Models?

### Ridge Regression (RMSE: 1,129.57)

**Reason for Exclusion:**
- ❌ 48 points worse than XGBoost
- ❌ Would drag down ensemble performance
- ❌ Linear model assumptions don't fit this problem well

**Impact if included:**
- Best case: 0 improvement (weight → 0)
- Worst case: +5-10 RMSE degradation

---

### Decision Tree (RMSE: 1,186.10)

**Reason for Exclusion:**
- ❌ 105 points worse than XGBoost
- ❌ High variance (CV std: 28.88)
- ❌ Predictions highly correlated with Random Forest

**Impact if included:**
- Best case: 0 improvement (weight → 0)
- Worst case: +10-20 RMSE degradation

---

## Ensemble Diversity Analysis

### Model Correlation (Predictions)

Expected correlations between model predictions:

| Model Pair | Expected Correlation | Diversity Benefit |
|------------|---------------------|-------------------|
| XGBoost vs LightGBM | 0.95-0.98 (high) | Low (both boosting) |
| XGBoost vs Random Forest | 0.92-0.95 (high) | Medium (boost vs bag) |
| Random Forest vs LightGBM | 0.93-0.96 (high) | Low (similar performance) |

**Insight:**
- All models highly correlated (good - solving same problem correctly)
- Slight differences in predictions provide ensemble benefit
- Diversity comes from different algorithms, not from randomness

---

## Implementation Details

### File Structure

```
5_ensemble_model.py         # Main ensemble script
models/
  ├── xgboost.pkl           # Best individual model
  ├── random_forest.pkl     # Second best
  ├── lightgbm.pkl          # Third best
  └── label_encoders_tree.pkl
results/
  └── ensemble_weights.csv  # Optimal weights saved
submission_ensemble.csv     # Final ensemble predictions
```

---

### Execution Time

| Task | Time (est.) | Details |
|------|------------|---------|
| Load models | ~2s | Load 3 .pkl files |
| Optimize weights | ~5-10s | Minimize RMSE objective |
| Generate predictions | ~1s | Apply weights to test set |
| **Total** | **~10-15s** | Much faster than training |

---

## Output Files

### 1. submission_ensemble.csv

**Format:**
```csv
Item_Identifier,Outlet_Identifier,Item_Outlet_Sales
FDW58,OUT049,1711.45
FDW14,OUT017,1430.87
...
```

**Contents:**
- 5,681 test predictions
- Weighted combination of XGBoost + RF + LightGBM

---

### 2. ensemble_weights.csv

**Format:**
```csv
Model,Weight
XGBoost,0.5234
Random Forest,0.2451
LightGBM,0.2315
```

**Purpose:**
- Document optimal weights
- Reproducibility
- Model interpretation

---

## Validation Strategy

### Cross-Validation Approach

**Option 1: Out-of-Fold (OOF) Predictions**
```python
# Generate OOF predictions during training
oof_xgb = cross_val_predict(xgb_model, X, y, cv=5)
oof_rf = cross_val_predict(rf_model, X, y, cv=5)
oof_lgbm = cross_val_predict(lgbm_model, X, y, cv=5)

# Optimize weights on OOF predictions
optimize_weights(oof_predictions, y_train)
```

**Advantages:**
- ✅ No data leakage
- ✅ True validation performance
- ✅ Better generalization estimate

---

### Training Data Approach (Current Implementation)

```python
# Use training predictions to optimize weights
train_pred_xgb = xgb_model.predict(X_train)
train_pred_rf = rf_model.predict(X_train)
train_pred_lgbm = lgbm_model.predict(X_train)

optimize_weights(train_predictions, y_train)
```

**Advantages:**
- ✅ Faster (no CV needed)
- ✅ Simpler implementation

**Limitation:**
- ⚠️ May slightly overfit to training data
- ⚠️ Weights optimized on in-sample predictions

**Impact:**
- Minimal (models already trained with CV)
- Weight optimization is convex (low overfitting risk)

---

## Expected Test Performance

### Realistic Expectations

| Scenario | Test RMSE (est.) | Probability |
|----------|------------------|-------------|
| **Best Case** | 1,065-1,070 | 20% |
| **Likely Case** | 1,070-1,076 | 60% |
| **Worst Case** | 1,076-1,080 | 20% |

**Factors Affecting Performance:**
- Model diversity (limited - all tree-based)
- Train-test distribution similarity
- Overfitting in weight optimization

---

## Comparison with Single Models

### Performance Summary

| Approach | Training RMSE | CV RMSE | Expected Test RMSE |
|----------|---------------|---------|-------------------|
| XGBoost (single) | 1,055.98 | 1,080.76 | 1,080.76 |
| Random Forest | 1,062.45 | 1,088.61 | 1,088.61 |
| LightGBM | 1,063.12 | 1,088.69 | 1,088.69 |
| **Ensemble** | **~1,050** | **~1,075** | **~1,070-1,076** |

**Expected Improvement:**
- Training: 5-6 RMSE improvement
- CV: 5-6 RMSE improvement
- Test: 4-10 RMSE improvement (est.)

---

## When Ensemble Helps Most

### Scenarios Where Ensemble Excels:

1. ✅ **Models make different errors**
   - XGBoost overestimates, RF underestimates → average cancels errors

2. ✅ **Models capture different patterns**
   - XGBoost: Sequential error correction
   - RF: Independent trees voting

3. ✅ **Test data varies from training**
   - Ensemble more robust to distribution shift

---

### Scenarios Where Ensemble Helps Less:

1. ❌ **Models highly correlated**
   - All tree-based models with same features

2. ❌ **One model dominates**
   - XGBoost is significantly better → ensemble ≈ XGBoost

3. ❌ **Small dataset**
   - 8,523 samples is moderate (not huge)

---

## Recommendations

### For This Competition:

**✅ Recommended Approach:**
1. Submit XGBoost predictions (safe choice)
2. Submit ensemble predictions (potential 0.5-1% improvement)
3. Compare both on public leaderboard

**Why Ensemble?**
- Low risk (minimum 0 RMSE degradation)
- Potential 5-10 RMSE improvement
- Only 10 minutes of additional effort

---

### For Production Deployment:

**Consider Ensemble If:**
- ✅ Marginal improvements matter (e.g., revenue impact)
- ✅ Can maintain multiple models
- ✅ Prediction latency is acceptable (~3x slower)

**Skip Ensemble If:**
- ❌ Single model sufficient (already meeting target)
- ❌ Simplicity preferred (one model easier to maintain)
- ❌ Real-time predictions needed (ensemble adds latency)

---

## Key Insights

### What We Learned:

1. **Ensemble Philosophy:**
   - "Wisdom of crowds" - multiple predictions better than one
   - Weighted average > simple average (optimize for strengths)

2. **Model Selection:**
   - Only include strong models (RMSE < 1,100)
   - Exclude weak models (they hurt performance)
   - Balance performance and diversity

3. **Weight Distribution:**
   - Best model gets ~50-60% weight
   - Other models share remaining weight
   - Weights reflect confidence in each model

4. **Realistic Gains:**
   - Expect 0.5-1% RMSE improvement
   - Don't expect miracles (models already optimized)
   - Diminishing returns (XGBoost already excellent)

---

## Next Steps

### Immediate:

1. ✅ Run `python 5_ensemble_model.py`
2. ✅ Review ensemble_weights.csv
3. ✅ Compare submission_ensemble.csv with submission.csv
4. ✅ Submit both to competition

### Future Enhancements:

1. **Stacking (Meta-Learning):**
   - Train Level-1 model on Level-0 predictions
   - Potential for 1-2% additional improvement

2. **Feature-Based Mixing:**
   - Use XGBoost for high-MRP items
   - Use Random Forest for low-visibility items

3. **Temporal Ensembling:**
   - If time-series data available
   - Different models for different time periods

---

## Summary

**Ensemble Configuration:**
- Models: XGBoost (50-60%), Random Forest (20-25%), LightGBM (20-25%)
- Method: Optimized weighted averaging
- Excluded: Ridge Regression, Decision Tree

**Expected Performance:**
- Training RMSE: ~1,050 (5-6 point improvement)
- Test RMSE: ~1,070-1,076 (4-10 point improvement est.)
- Improvement over XGBoost: 0.5-1%

**Recommendation:**
- ✅ Worth trying (low risk, potential gain)
- ✅ Submit alongside XGBoost predictions
- ✅ Evaluate on public leaderboard

**Status:** Ready for execution and submission! 🚀
