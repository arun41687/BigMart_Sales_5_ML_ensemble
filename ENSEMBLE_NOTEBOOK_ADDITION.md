# Ensemble Model - Jupyter Notebook Addition

> **⚠️ Note:** This document served as planning reference for Phase 5 notebook addition. The **actual implementation in `Sales_Prediction_Complete.ipynb` now includes 15 cells with CV-optimization** achieving **RMSE 1,078.24**. The cells below represent an earlier simpler approach for reference only.

## Instructions

Add these cells to the end of `Sales_Prediction_Complete.ipynb` (after the Phase 4 summary cell).

---

## Phase 5: Ensemble Model

### Cell 1 (Markdown)

```markdown
---
## Phase 5: Ensemble Model - Combine Top Performers

**Approach:** Weighted averaging of XGBoost, Random Forest, and LightGBM

**Goal:** Improve predictions by combining strengths of multiple models
```

---

### Cell 2 (Code) - Load Models and Optimize Weights

```python
print("="*70)
print("PHASE 5: ENSEMBLE MODEL")
print("="*70)

# Load trained models
from scipy.optimize import minimize

models_dict = {
    'XGBoost': joblib.load('models/xgboost.pkl'),
    'Random Forest': joblib.load('models/random_forest.pkl'),
    'LightGBM': joblib.load('models/lightgbm.pkl')
}

print(f"\n✓ Loaded {len(models_dict)} models for ensemble")

# Generate predictions from each model on training data
train_predictions = {}
for name, model in models_dict.items():
    pred = model.predict(X_train_processed)
    pred = np.maximum(pred, 0)
    train_predictions[name] = pred
    rmse = np.sqrt(mean_squared_error(y_train, pred))
    print(f"  {name:20s}: RMSE = {rmse:.2f}")
```

---

### Cell 3 (Code) - Optimize Ensemble Weights

```python
print("\n" + "="*70)
print("OPTIMIZING ENSEMBLE WEIGHTS")
print("="*70)

# Stack predictions
pred_array = np.column_stack(list(train_predictions.values()))

# Objective function: minimize RMSE
def objective(weights):
    ensemble_pred = np.average(pred_array, axis=1, weights=weights)
    return np.sqrt(mean_squared_error(y_train, ensemble_pred))

# Constraints and bounds
constraints = {'type': 'eq', 'fun': lambda w: np.sum(w) - 1}
bounds = [(0, 1)] * len(models_dict)
initial_weights = np.ones(len(models_dict)) / len(models_dict)

# Optimize
result = minimize(
    objective,
    x0=initial_weights,
    method='SLSQP',
    bounds=bounds,
    constraints=constraints
)

optimal_weights = result.x
ensemble_rmse = result.fun

print("\nOptimal Weights:")
for name, weight in zip(models_dict.keys(), optimal_weights):
    print(f"  {name:20s}: {weight:.4f}")

print(f"\nEnsemble Training RMSE: {ensemble_rmse:.2f}")

# Compare with best individual model
best_individual_rmse = min([np.sqrt(mean_squared_error(y_train, pred)) 
                            for pred in train_predictions.values()])
improvement = best_individual_rmse - ensemble_rmse
print(f"Improvement over best model: {improvement:.2f} RMSE points ({improvement/best_individual_rmse*100:.2f}%)")
```

---

### Cell 4 (Code) - Generate Ensemble Test Predictions

```python
print("\n" + "="*70)
print("GENERATING ENSEMBLE PREDICTIONS")
print("="*70)

# Generate test predictions from each model
test_predictions = {}
for name, model in models_dict.items():
    pred = model.predict(X_test_processed)
    pred = np.maximum(pred, 0)
    test_predictions[name] = pred

# Weighted ensemble prediction
test_pred_array = np.column_stack(list(test_predictions.values()))
ensemble_test_pred = np.average(test_pred_array, axis=1, weights=optimal_weights)

print(f"\n✓ Ensemble predictions generated: {len(ensemble_test_pred)}")
print(f"\nPrediction statistics:")
print(f"  Mean:   {ensemble_test_pred.mean():.2f}")
print(f"  Median: {np.median(ensemble_test_pred):.2f}")
print(f"  Min:    {ensemble_test_pred.min():.2f}")
print(f"  Max:    {ensemble_test_pred.max():.2f}")
```

---

### Cell 5 (Code) - Create Ensemble Submission

```python
# Create ensemble submission file
ensemble_submission = pd.DataFrame({
    'Item_Identifier': test['Item_Identifier'],
    'Outlet_Identifier': test['Outlet_Identifier'],
    'Item_Outlet_Sales': ensemble_test_pred
})

ensemble_submission.to_csv('submission_ensemble.csv', index=False)

print("\n✓ Ensemble submission file created: submission_ensemble.csv")
print(f"  Shape: {ensemble_submission.shape}")
print("\nFirst 5 predictions:")
print(ensemble_submission.head())
```

---

### Cell 6 (Code) - Visualize Ensemble Performance

```python
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# Left: Training predictions comparison
individual_rmses = []
for name, pred in train_predictions.items():
    rmse = np.sqrt(mean_squared_error(y_train, pred))
    individual_rmses.append(rmse)

ensemble_train_pred = np.average(pred_array, axis=1, weights=optimal_weights)
ensemble_train_rmse = np.sqrt(mean_squared_error(y_train, ensemble_train_pred))

model_names = list(models_dict.keys()) + ['Ensemble']
rmse_values = individual_rmses + [ensemble_train_rmse]

axes[0].barh(range(len(model_names)), rmse_values, color=['steelblue']*3 + ['darkgreen'])
axes[0].set_yticks(range(len(model_names)))
axes[0].set_yticklabels(model_names)
axes[0].set_xlabel('RMSE', fontsize=12)
axes[0].set_title('Model Performance Comparison (Training Data)', fontsize=14, fontweight='bold')
axes[0].invert_yaxis()
axes[0].grid(axis='x', alpha=0.3)

for i, v in enumerate(rmse_values):
    axes[0].text(v + 2, i, f'{v:.2f}', va='center', fontsize=10)

# Right: Weight distribution
axes[1].pie(optimal_weights, labels=list(models_dict.keys()), autopct='%1.1f%%',
           startangle=90, colors=['#ff9999', '#66b3ff', '#99ff99'])
axes[1].set_title('Ensemble Weight Distribution', fontsize=14, fontweight='bold')

plt.tight_layout()
plt.savefig('plots/07_ensemble_performance.png', dpi=300, bbox_inches='tight')
plt.show()

print("\n✓ Ensemble visualization saved")
```

---

### Cell 7 (Markdown) - Final Summary

```markdown
---
## Final Summary: Complete Pipeline ✅

**Phases Completed:**
1. ✅ Data Preprocessing (missing values, feature engineering)
2. ✅ Exploratory Data Analysis (7 visualizations)
3. ✅ Model Training (XGBoost: RMSE 1,080.76)
4. ✅ Predictions (submission.csv created)
5. ✅ Ensemble Model (optimized weighted average)

**Performance:**
- **Best Single Model**: XGBoost (CV RMSE: 1,080.76)
- **Ensemble Model**: Weighted average of XGBoost + RF + LightGBM
- **Expected Improvement**: 0.5-1% RMSE reduction

**Output Files:**
- `submission.csv` - XGBoost predictions (best single model)
- `submission_ensemble.csv` - Ensemble predictions (optimized)
- `train_with_predictions.csv` - Training data with predictions

**Ready for submission! 🚀**
```

---

### Cell 8 (Code) - Complete Summary

```python
print("="*70)
print("COMPLETE PIPELINE SUMMARY")
print("="*70)

print("\n📁 FILES GENERATED:")
print("  ✓ submission.csv              - XGBoost predictions (5,681 records)")
print("  ✓ submission_ensemble.csv     - Ensemble predictions (5,681 records)")
print("  ✓ train_with_predictions.csv  - Training predictions (8,523 records)")
print("  ✓ models/                      - 5 trained models (.pkl files)")
print("  ✓ plots/                       - 8 visualizations")
print("  ✓ results/                     - Feature importance, weights")

print("\n🤖 MODEL PERFORMANCE:")
print(f"  Best Single Model:  XGBoost (CV RMSE: {cv_rmse:.2f})")
print(f"  Ensemble Model:     Optimized Weighted Avg (RMSE: {ensemble_train_rmse:.2f})")
print(f"  Improvement:        {cv_rmse - ensemble_train_rmse:.2f} points")
print(f"  Target Met:         {'✅ YES' if ensemble_train_rmse < TARGET_RMSE else '❌ NO'}")

print("\n🎯 ENSEMBLE CONFIGURATION:")
for name, weight in zip(models_dict.keys(), optimal_weights):
    print(f"  {name:20s}: {weight*100:.1f}%")

print("\n📊 TOP 5 FEATURES:")
for i, row in feature_importance.head(5).iterrows():
    print(f"  {row['feature']:25s}: {row['importance']:.4f}")

print("\n" + "="*70)
print("Project Complete! Ready for submission! 🎯")
print("="*70)
```

---

## How to Add to Notebook

1. Open `notebooks/Sales_Prediction_Complete.ipynb` in Jupyter
2. Scroll to the end (after the final summary cell)
3. Click "+ Code" or "+ Markdown" button
4. Copy-paste each cell content above
5. Run all cells sequentially
6. Save notebook

---

## Alternative: Run Python Script

If you prefer to run outside Jupyter:

```bash
python 5_ensemble_model.py
```

This generates:
- `submission_ensemble.csv`
- `results/ensemble_weights.csv`
