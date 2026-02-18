"""
Phase 5: Ensemble Model - Combine Multiple ML Models
====================================================
Creates an ensemble by combining predictions from top-performing models:
- XGBoost (RMSE: 1,080.76)
- Random Forest (RMSE: 1,088.61)
- LightGBM (RMSE: 1,088.69)

Approach: Weighted averaging with CV-optimized weights (prevents overfitting)
"""

import pandas as pd
import numpy as np
import joblib
import time
from pathlib import Path
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import cross_val_predict, KFold
from scipy.optimize import minimize
from utils import load_config

class EnsembleModel:
    """Ensemble model combining multiple base models"""
    
    def __init__(self, config):
        self.config = config
        self.models = {}
        self.optimal_weights = None
        
    def load_models(self):
        """Load trained models from Phase 3"""
        print("="*70)
        print("LOADING TRAINED MODELS")
        print("="*70)
        
        models_dir = Path(self.config['output']['models_dir'])
        
        # Load top 3 tree-based models
        model_files = {
            'XGBoost': 'xgboost.pkl',
            'Random Forest': 'random_forest.pkl',
            'LightGBM': 'lightgbm.pkl'
        }
        
        for name, filename in model_files.items():
            model_path = models_dir / filename
            if model_path.exists():
                self.models[name] = joblib.load(model_path)
                print(f"[OK] Loaded: {name}")
            else:
                print(f"[MISSING] Missing: {name}")
        
        print(f"\nTotal models loaded: {len(self.models)}")
        return len(self.models) > 0
    
    def generate_base_predictions(self, X):
        """Generate predictions from each base model"""
        predictions = {}
        
        for name, model in self.models.items():
            pred = model.predict(X)
            pred = np.maximum(pred, 0)  # Ensure non-negative
            predictions[name] = pred
        
        return predictions
    
    def simple_average(self, predictions):
        """Simple average of all model predictions"""
        pred_array = np.column_stack(list(predictions.values()))
        return pred_array.mean(axis=1)
    
    def weighted_average(self, predictions, weights):
        """Weighted average with specified weights"""
        pred_array = np.column_stack(list(predictions.values()))
        return np.average(pred_array, axis=1, weights=weights)
    
    def generate_cv_predictions(self, X_train, y_train, n_folds=5):
        """Generate cross-validation predictions to avoid overfitting"""
        print(f"\nGenerating {n_folds}-fold cross-validation predictions...")
        
        cv_predictions = {}
        kfold = KFold(n_splits=n_folds, shuffle=True, random_state=42)
        
        for name, model in self.models.items():
            print(f"  CV predictions for {name}...", end=" ")
            cv_pred = cross_val_predict(model, X_train, y_train, cv=kfold)
            cv_pred = np.maximum(cv_pred, 0)  # Ensure non-negative
            cv_predictions[name] = cv_pred
            
            # Calculate CV RMSE for this model
            cv_rmse = np.sqrt(mean_squared_error(y_train, cv_pred))
            print(f"CV RMSE = {cv_rmse:.2f}")
        
        return cv_predictions
    
    def optimize_weights(self, X_train, y_train, use_cv=True):
        """Find optimal weights using cross-validation predictions"""
        print("\n" + "="*70)
        print("OPTIMIZING ENSEMBLE WEIGHTS")
        print("="*70)
        
        # Generate predictions from each model
        if use_cv:
            print("\nUsing Cross-Validation predictions (prevents overfitting)")
            train_predictions = self.generate_cv_predictions(X_train, y_train)
        else:
            print("\nUsing direct training predictions (may overfit)")
            train_predictions = self.generate_base_predictions(X_train)
        
        def objective(weights):
            """RMSE objective function to minimize"""
            ensemble_pred = self.weighted_average(train_predictions, weights)
            return np.sqrt(mean_squared_error(y_train, ensemble_pred))
        
        # Constraints: weights sum to 1, all non-negative
        constraints = {'type': 'eq', 'fun': lambda w: np.sum(w) - 1}
        bounds = [(0, 1)] * len(self.models)
        
        # Initial guess: equal weights
        initial_weights = np.ones(len(self.models)) / len(self.models)
        
        print(f"\nOptimizing weights for {len(self.models)} models...")
        print(f"Initial weights (equal): {dict(zip(self.models.keys(), initial_weights))}")
        
        # Optimize
        result = minimize(
            objective,
            x0=initial_weights,
            method='SLSQP',
            bounds=bounds,
            constraints=constraints,
            options={'maxiter': 1000}
        )
        
        if result.success:
            self.optimal_weights = result.x
            optimal_rmse = result.fun
            
            print(f"\n[OK] Optimization successful!")
            print(f"\nOptimal weights:")
            for name, weight in zip(self.models.keys(), self.optimal_weights):
                print(f"  {name:20s}: {weight:.4f} ({weight*100:.1f}%)")
            
            print(f"\nOptimized Ensemble RMSE (CV): {optimal_rmse:.2f}")
            
            return True
        else:
            print(f"\n[ERROR] Optimization failed: {result.message}")
            self.optimal_weights = initial_weights
            return False
    
    def grid_search_weights(self, X_train, y_train):
        """Grid search for optimal weights (alternative to optimization)"""
        print("\n" + "="*70)
        print("GRID SEARCH FOR OPTIMAL WEIGHTS")
        print("="*70)
        
        train_predictions = self.generate_base_predictions(X_train)
        model_names = list(self.models.keys())
        
        best_rmse = float('inf')
        best_weights = None
        
        # Grid search for 3 models
        print(f"\nSearching weight combinations...")
        iterations = 0
        
        for w1 in np.arange(0.3, 0.8, 0.05):  # First model (XGBoost)
            for w2 in np.arange(0.1, 0.5, 0.05):  # Second model (RF)
                w3 = 1.0 - w1 - w2  # Third model (LightGBM)
                
                if w3 < 0 or w3 > 1:
                    continue
                
                weights = np.array([w1, w2, w3])
                ensemble_pred = self.weighted_average(train_predictions, weights)
                rmse = np.sqrt(mean_squared_error(y_train, ensemble_pred))
                
                iterations += 1
                
                if rmse < best_rmse:
                    best_rmse = rmse
                    best_weights = weights
        
        print(f"[OK] Tested {iterations} weight combinations")
        print(f"\nBest weights found:")
        for name, weight in zip(model_names, best_weights):
            print(f"  {name:20s}: {weight:.4f}")
        
        print(f"\nBest Ensemble RMSE: {best_rmse:.2f}")
        
        self.optimal_weights = best_weights
        return True
    
    def evaluate_ensemble(self, X_train, y_train, use_cv=True):
        """Evaluate ensemble performance on training data"""
        print("\n" + "="*70)
        print("ENSEMBLE PERFORMANCE EVALUATION")
        print("="*70)
        
        # Generate predictions
        if use_cv:
            print("\nUsing CV predictions for evaluation...")
            train_predictions = self.generate_cv_predictions(X_train, y_train)
        else:
            train_predictions = self.generate_base_predictions(X_train)
        
        # Simple average
        simple_avg_pred = self.simple_average(train_predictions)
        simple_rmse = np.sqrt(mean_squared_error(y_train, simple_avg_pred))
        simple_mae = mean_absolute_error(y_train, simple_avg_pred)
        simple_r2 = r2_score(y_train, simple_avg_pred)
        
        # Weighted average (optimized)
        weighted_pred = self.weighted_average(train_predictions, self.optimal_weights)
        weighted_rmse = np.sqrt(mean_squared_error(y_train, weighted_pred))
        weighted_mae = mean_absolute_error(y_train, weighted_pred)
        weighted_r2 = r2_score(y_train, weighted_pred)
        
        # Individual model performance
        individual_rmse = {}
        for name, pred in train_predictions.items():
            rmse = np.sqrt(mean_squared_error(y_train, pred))
            individual_rmse[name] = rmse
        
        print("\n" + "-"*70)
        print("INDIVIDUAL MODEL PERFORMANCE (Cross-Validation)")
        print("-"*70)
        for name, rmse in sorted(individual_rmse.items(), key=lambda x: x[1]):
            print(f"{name:20s}: RMSE = {rmse:.2f}")
        
        print("\n" + "-"*70)
        print("ENSEMBLE PERFORMANCE (Cross-Validation)")
        print("-"*70)
        print(f"\nSimple Average:")
        print(f"  RMSE: {simple_rmse:.2f}")
        print(f"  MAE:  {simple_mae:.2f}")
        print(f"  R²:   {simple_r2:.4f}")
        
        print(f"\nWeighted Average (Optimized):")
        print(f"  RMSE: {weighted_rmse:.2f}")
        print(f"  MAE:  {weighted_mae:.2f}")
        print(f"  R²:   {weighted_r2:.4f}")
        
        # Improvement over best individual model
        best_individual_rmse = min(individual_rmse.values())
        improvement = best_individual_rmse - weighted_rmse
        improvement_pct = (improvement / best_individual_rmse) * 100
        
        print(f"\n" + "-"*70)
        print("IMPROVEMENT ANALYSIS")
        print("-"*70)
        print(f"Best Individual Model RMSE: {best_individual_rmse:.2f}")
        print(f"Optimized Ensemble RMSE:    {weighted_rmse:.2f}")
        print(f"Improvement:                 {improvement:.2f} ({improvement_pct:.2f}%)")
        
        return {
            'simple_avg': {'rmse': simple_rmse, 'mae': simple_mae, 'r2': simple_r2},
            'weighted_avg': {'rmse': weighted_rmse, 'mae': weighted_mae, 'r2': weighted_r2},
            'individual': individual_rmse,
            'improvement': improvement
        }
    
    def generate_test_predictions(self, X_test):
        """Generate ensemble predictions for test data"""
        print("\n" + "="*70)
        print("GENERATING ENSEMBLE TEST PREDICTIONS")
        print("="*70)
        
        # Generate predictions from each model
        test_predictions = self.generate_base_predictions(X_test)
        
        # Weighted ensemble prediction
        ensemble_pred = self.weighted_average(test_predictions, self.optimal_weights)
        
        print(f"\nEnsemble predictions generated: {len(ensemble_pred)}")
        print(f"\nPrediction statistics:")
        print(f"  Mean:   {ensemble_pred.mean():.2f}")
        print(f"  Median: {np.median(ensemble_pred):.2f}")
        print(f"  Std:    {ensemble_pred.std():.2f}")
        print(f"  Min:    {ensemble_pred.min():.2f}")
        print(f"  Max:    {ensemble_pred.max():.2f}")
        
        return ensemble_pred, test_predictions
    
    def save_ensemble_weights(self, filename='ensemble_weights.csv'):
        """Save optimal weights to file"""
        weights_df = pd.DataFrame({
            'Model': list(self.models.keys()),
            'Weight': self.optimal_weights
        })
        
        output_path = Path(self.config['output']['results_dir']) / filename
        weights_df.to_csv(output_path, index=False)
        print(f"\n[OK] Ensemble weights saved: {output_path}")


def main():
    """Main execution function"""
    print("="*70)
    print("PHASE 5: ENSEMBLE MODEL TRAINING AND PREDICTION")
    print("="*70)
    print(f"\nApproach: Weighted averaging with CV-optimized weights")
    print(f"Models: XGBoost, Random Forest, LightGBM")
    print(f"Optimization: 5-fold Cross-Validation (prevents overfitting)\n")
    
    start_time = time.time()
    
    # Load configuration
    config = load_config()
    
    # Initialize ensemble
    ensemble = EnsembleModel(config)
    
    # Step 1: Load trained models
    if not ensemble.load_models():
        print("\n[ERROR] Could not load models. Run Phase 3 first.")
        return
    
    # Step 2: Load processed training data
    print("\n" + "="*70)
    print("LOADING PROCESSED DATA")
    print("="*70)
    
    X_train = pd.read_csv('processed_X_train.csv')
    y_train = pd.read_csv('processed_y_train.csv').values.ravel()
    X_test = pd.read_csv('processed_X_test.csv')
    
    # Prepare features (same as Phase 3)
    exclude_cols = ['Item_Identifier', 'Outlet_Identifier', 'Item_Type', 
                   'Outlet_Establishment_Year', 'Item_MRP_Category', 'Item_Outlet_Sales']
    
    if 'Outlet_Median_Sales' in X_train.columns:
        exclude_cols.append('Outlet_Median_Sales')
    
    X_train_processed = X_train.drop(columns=[col for col in exclude_cols if col in X_train.columns])
    X_test_processed = X_test.drop(columns=[col for col in exclude_cols if col in X_test.columns])
    
    # Label encode categorical features
    label_encoders = joblib.load('models/label_encoders_tree.pkl')
    cat_cols = X_train_processed.select_dtypes(include=['object', 'category']).columns.tolist()
    
    for col in cat_cols:
        if col in label_encoders:
            X_train_processed[col] = label_encoders[col].transform(X_train_processed[col].astype(str))
            X_test_processed[col] = label_encoders[col].transform(X_test_processed[col].astype(str))
    
    print(f"[OK] Training features shape: {X_train_processed.shape}")
    print(f"[OK] Test features shape: {X_test_processed.shape}")
    
    # Step 3: Optimize weights using cross-validation (prevents overfitting)
    ensemble.optimize_weights(X_train_processed, y_train, use_cv=True)
    
    # Step 4: Evaluate ensemble using cross-validation
    results = ensemble.evaluate_ensemble(X_train_processed, y_train, use_cv=True)
    
    # Step 5: Generate test predictions
    ensemble_test_pred, individual_test_pred = ensemble.generate_test_predictions(X_test_processed)
    
    # Step 6: Create submission file
    print("\n" + "="*70)
    print("CREATING ENSEMBLE SUBMISSION FILE")
    print("="*70)
    
    # Load original test data for identifiers
    test_original = pd.read_csv(config['data']['test_file'])
    
    submission = pd.DataFrame({
        'Item_Identifier': test_original['Item_Identifier'],
        'Outlet_Identifier': test_original['Outlet_Identifier'],
        'Item_Outlet_Sales': ensemble_test_pred
    })
    
    submission.to_csv('submission_ensemble.csv', index=False)
    print(f"[OK] Ensemble submission file created: submission_ensemble.csv")
    print(f"  Shape: {submission.shape}")
    print(f"\nFirst 5 predictions:")
    print(submission.head())
    
    # Step 7: Save ensemble weights
    ensemble.save_ensemble_weights()
    
    # Step 8: Summary
    elapsed_time = time.time() - start_time
    
    print("\n" + "="*70)
    print("PHASE 5 COMPLETE - ENSEMBLE MODEL")
    print("="*70)
    print(f"\nEnsemble Configuration:")
    print(f"  Models combined: {len(ensemble.models)}")
    print(f"  Weighting method: CV-optimized (5-fold)")
    
    print(f"\nOptimal Weights:")
    for name, weight in zip(ensemble.models.keys(), ensemble.optimal_weights):
        print(f"  {name:20s}: {weight:.4f}")
    
    print(f"\nPerformance (Cross-Validation):")
    print(f"  RMSE: {results['weighted_avg']['rmse']:.2f}")
    print(f"  MAE:  {results['weighted_avg']['mae']:.2f}")
    print(f"  R²:   {results['weighted_avg']['r2']:.4f}")
    
    print(f"\nImprovement over best individual model:")
    print(f"  RMSE reduction: {results['improvement']:.2f} points")
    
    print(f"\nExecution time: {elapsed_time:.2f}s")
    
    print(f"\nOutput files:")
    print(f"  [OUT] submission_ensemble.csv")
    print(f"  [OUT] results/ensemble_weights.csv")
    
    print("\n" + "="*70)
    print("Ensemble ready for submission! 🎯")
    print("="*70)


if __name__ == "__main__":
    main()
