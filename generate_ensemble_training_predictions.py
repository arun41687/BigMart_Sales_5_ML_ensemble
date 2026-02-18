"""
Generate Ensemble CV Predictions for Training Data
===================================================
Adds Ensemble CV predictions to train_with_predictions.csv
for comparison between Actual, XGBoost, and Ensemble CV results.
"""

import pandas as pd
import numpy as np
import joblib
from pathlib import Path
from sklearn.model_selection import cross_val_predict, KFold
from utils import load_config

def load_trained_models():
    """Load the three trained models"""
    models_dir = Path('models')
    
    models = {
        'XGBoost': joblib.load(models_dir / 'xgboost.pkl'),
        'Random Forest': joblib.load(models_dir / 'random_forest.pkl'),
        'LightGBM': joblib.load(models_dir / 'lightgbm.pkl')
    }
    
    print("Models loaded successfully:")
    for name in models.keys():
        print(f"  - {name}")
    
    return models

def generate_cv_predictions(models, X_train, y_train, n_folds=5):
    """Generate cross-validation predictions for each model"""
    print(f"\nGenerating {n_folds}-fold CV predictions...")
    
    cv_predictions = {}
    kfold = KFold(n_splits=n_folds, shuffle=True, random_state=42)
    
    for name, model in models.items():
        print(f"  {name}...", end=" ")
        cv_pred = cross_val_predict(model, X_train, y_train, cv=kfold)
        cv_pred = np.maximum(cv_pred, 0)  # Ensure non-negative
        cv_predictions[name] = cv_pred
        print("Done")
    
    return cv_predictions

def create_ensemble_predictions(cv_predictions, optimal_weights):
    """Create weighted ensemble from CV predictions"""
    pred_array = np.column_stack([
        cv_predictions['XGBoost'],
        cv_predictions['Random Forest'],
        cv_predictions['LightGBM']
    ])
    
    ensemble_pred = np.average(pred_array, axis=1, weights=optimal_weights)
    return ensemble_pred

def main():
    print("="*70)
    print("GENERATING ENSEMBLE CV TRAINING PREDICTIONS")
    print("="*70)
    
    # Load configuration
    config = load_config()
    
    # Step 1: Load processed training data
    print("\nLoading processed training data...")
    X_train = pd.read_csv('processed_X_train.csv')
    y_train = pd.read_csv('processed_y_train.csv').values.ravel()
    
    # Prepare features (same as Phase 3)
    exclude_cols = ['Item_Identifier', 'Outlet_Identifier', 'Item_Type', 
                   'Outlet_Establishment_Year', 'Item_MRP_Category', 'Item_Outlet_Sales']
    
    if 'Outlet_Median_Sales' in X_train.columns:
        exclude_cols.append('Outlet_Median_Sales')
    
    X_train_processed = X_train.drop(columns=[col for col in exclude_cols if col in X_train.columns])
    
    # Label encode categorical features
    label_encoders = joblib.load('models/label_encoders_tree.pkl')
    cat_cols = X_train_processed.select_dtypes(include=['object', 'category']).columns.tolist()
    
    for col in cat_cols:
        if col in label_encoders:
            X_train_processed[col] = label_encoders[col].transform(X_train_processed[col].astype(str))
    
    print(f"Training features shape: {X_train_processed.shape}")
    
    # Step 2: Load trained models
    print("\nLoading trained models...")
    models = load_trained_models()
    
    # Step 3: Generate CV predictions
    cv_predictions = generate_cv_predictions(models, X_train_processed, y_train)
    
    # Step 4: Create ensemble predictions with optimal weights
    print("\nCreating ensemble predictions with optimal weights...")
    optimal_weights = [0.5933988689455615, 0.1988554671565738, 0.20774566389786475]
    
    print("Optimal weights:")
    print(f"  XGBoost:       {optimal_weights[0]:.4f} ({optimal_weights[0]*100:.1f}%)")
    print(f"  Random Forest: {optimal_weights[1]:.4f} ({optimal_weights[1]*100:.1f}%)")
    print(f"  LightGBM:      {optimal_weights[2]:.4f} ({optimal_weights[2]*100:.1f}%)")
    
    ensemble_cv_pred = create_ensemble_predictions(cv_predictions, optimal_weights)
    
    # Step 5: Load existing train_with_predictions.csv
    print("\nLoading existing train_with_predictions.csv...")
    train_with_pred = pd.read_csv('train_with_predictions.csv')
    
    # Step 6: Add ensemble CV predictions
    print("Adding Ensemble CV predictions...")
    train_with_pred['Ensemble_CV_pred'] = ensemble_cv_pred
    
    # Calculate ensemble metrics
    train_with_pred['Ensemble_Residual'] = train_with_pred['Item_Outlet_Sales'] - ensemble_cv_pred
    train_with_pred['Ensemble_Absolute_Error'] = np.abs(train_with_pred['Ensemble_Residual'])
    train_with_pred['Ensemble_Percentage_Error'] = (
        train_with_pred['Ensemble_Absolute_Error'] / train_with_pred['Item_Outlet_Sales'] * 100
    )
    
    # Step 7: Save to new file
    output_file = 'train_with_predictions_ensemble.csv'
    train_with_pred.to_csv(output_file, index=False)
    
    print(f"\n[OK] Saved: {output_file}")
    print(f"  Shape: {train_with_pred.shape}")
    print(f"  Total rows: {len(train_with_pred)}")
    
    # Step 8: Performance comparison
    print("\n" + "="*70)
    print("PERFORMANCE COMPARISON")
    print("="*70)
    
    from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
    
    actual = train_with_pred['Item_Outlet_Sales']
    xgb_pred = train_with_pred['Item_Outlet_Sales_pred']
    ensemble_pred = train_with_pred['Ensemble_CV_pred']
    
    print("\nXGBoost (from train_with_predictions.csv):")
    xgb_rmse = np.sqrt(mean_squared_error(actual, xgb_pred))
    xgb_mae = mean_absolute_error(actual, xgb_pred)
    xgb_r2 = r2_score(actual, xgb_pred)
    print(f"  RMSE: {xgb_rmse:.2f}")
    print(f"  MAE:  {xgb_mae:.2f}")
    print(f"  R²:   {xgb_r2:.4f}")
    
    print("\nEnsemble CV:")
    ens_rmse = np.sqrt(mean_squared_error(actual, ensemble_pred))
    ens_mae = mean_absolute_error(actual, ensemble_pred)
    ens_r2 = r2_score(actual, ensemble_pred)
    print(f"  RMSE: {ens_rmse:.2f}")
    print(f"  MAE:  {ens_mae:.2f}")
    print(f"  R²:   {ens_r2:.4f}")
    
    print("\nImprovement:")
    rmse_improvement = xgb_rmse - ens_rmse
    print(f"  RMSE: {rmse_improvement:+.2f} points ({rmse_improvement/xgb_rmse*100:+.2f}%)")
    
    print("\nColumns in train_with_predictions_ensemble.csv:")
    for col in train_with_pred.columns:
        print(f"  - {col}")
    
    print("\n" + "="*70)
    print("COMPLETE!")
    print("="*70)
    print(f"\nOutput: {output_file}")
    print("You can now compare:")
    print("  - Item_Outlet_Sales (Actual)")
    print("  - Item_Outlet_Sales_pred (XGBoost)")
    print("  - Ensemble_CV_pred (Ensemble)")

if __name__ == "__main__":
    main()
