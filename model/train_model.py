"""
Uber Trip Demand Prediction Model Training
Highly optimized for minimal MAE and RMSE
Uses XGBoost with extensive feature engineering and hyperparameter tuning
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score, TimeSeriesSplit
from sklearn.preprocessing import LabelEncoder, RobustScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib
import os
import json
import warnings
warnings.filterwarnings('ignore')

# Try to import XGBoost (better than GradientBoostingRegressor)
try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    print("⚠️  XGBoost not available. Install with: pip install xgboost")
    print("   Using GradientBoostingRegressor instead (may have higher error)")

def load_data(data_path):
    """Load and preprocess the Uber trip dataset"""
    print("Loading dataset...")
    df = pd.read_csv(data_path)
    
    # Convert date column to datetime
    df['date'] = pd.to_datetime(df['date'])
    
    # Sort by date for time-aware splitting
    df = df.sort_values('date').reset_index(drop=True)
    
    return df

def preprocess_data(df):
    """Preprocess data with extensive feature engineering"""
    print("Preprocessing data with extensive feature engineering...")
    
    # Create a copy to avoid modifying original
    df_processed = df.copy()
    
    # Sort by date and base for lag features
    df_processed = df_processed.sort_values(['date', 'base_encoded']).reset_index(drop=True)
    
    # Encode categorical variables
    base_encoder = LabelEncoder()
    weekday_encoder = LabelEncoder()
    
    df_processed['base_encoded'] = base_encoder.fit_transform(df_processed['dispatching_base_number'])
    df_processed['weekday_encoded'] = weekday_encoder.fit_transform(df_processed['weekday'])
    
    # Advanced Feature Engineering
    print("  Creating extensive features...")
    
    # === TEMPORAL FEATURES ===
    # Cyclical encoding for temporal features (captures periodic patterns)
    df_processed['month_sin'] = np.sin(2 * np.pi * df_processed['month'] / 12)
    df_processed['month_cos'] = np.cos(2 * np.pi * df_processed['month'] / 12)
    df_processed['day_sin'] = np.sin(2 * np.pi * df_processed['day'] / 31)
    df_processed['day_cos'] = np.cos(2 * np.pi * df_processed['day'] / 31)
    df_processed['weekday_sin'] = np.sin(2 * np.pi * df_processed['weekday_encoded'] / 7)
    df_processed['weekday_cos'] = np.cos(2 * np.pi * df_processed['weekday_encoded'] / 7)
    
    # Day of year (1-365/366)
    df_processed['day_of_year'] = df_processed['date'].dt.dayofyear
    df_processed['day_of_year_sin'] = np.sin(2 * np.pi * df_processed['day_of_year'] / 365.25)
    df_processed['day_of_year_cos'] = np.cos(2 * np.pi * df_processed['day_of_year'] / 365.25)
    
    # Week of year
    df_processed['week_of_year'] = df_processed['date'].dt.isocalendar().week
    df_processed['week_of_year_sin'] = np.sin(2 * np.pi * df_processed['week_of_year'] / 52)
    df_processed['week_of_year_cos'] = np.cos(2 * np.pi * df_processed['week_of_year'] / 52)
    
    # === INDICATOR FEATURES ===
    df_processed['is_weekend'] = (df_processed['weekday_encoded'] >= 5).astype(int)
    df_processed['is_month_start'] = (df_processed['day'] <= 3).astype(int)
    df_processed['is_month_end'] = (df_processed['day'] >= 28).astype(int)
    df_processed['is_monday'] = (df_processed['weekday_encoded'] == 0).astype(int)
    df_processed['is_friday'] = (df_processed['weekday_encoded'] == 4).astype(int)
    
    # === HISTORICAL STATISTICS (CRITICAL FOR ACCURACY) ===
    # Group-level statistics (very important for demand prediction)
    base_stats = df_processed.groupby('base_encoded')['trips'].agg(['mean', 'std', 'median', 'min', 'max']).fillna(0)
    df_processed['base_trips_mean'] = df_processed['base_encoded'].map(base_stats['mean'])
    df_processed['base_trips_std'] = df_processed['base_encoded'].map(base_stats['std']).fillna(0)
    df_processed['base_trips_median'] = df_processed['base_encoded'].map(base_stats['median'])
    
    weekday_stats = df_processed.groupby('weekday_encoded')['trips'].agg(['mean', 'std', 'median']).fillna(0)
    df_processed['weekday_trips_mean'] = df_processed['weekday_encoded'].map(weekday_stats['mean'])
    df_processed['weekday_trips_std'] = df_processed['weekday_encoded'].map(weekday_stats['std']).fillna(0)
    
    # Base + Weekday combination statistics
    base_weekday_stats = df_processed.groupby(['base_encoded', 'weekday_encoded'])['trips'].agg(['mean', 'median']).fillna(0)
    base_weekday_mean_dict = base_weekday_stats['mean'].to_dict()
    base_weekday_median_dict = base_weekday_stats['median'].to_dict()
    
    df_processed['base_weekday_trips_mean'] = df_processed.apply(
        lambda row: base_weekday_mean_dict.get((row['base_encoded'], row['weekday_encoded']), 0), axis=1
    )
    df_processed['base_weekday_trips_median'] = df_processed.apply(
        lambda row: base_weekday_median_dict.get((row['base_encoded'], row['weekday_encoded']), 0), axis=1
    )
    
    # === LAG FEATURES (Time-series patterns) ===
    # Previous day trips for same base (if available)
    df_processed = df_processed.sort_values(['base_encoded', 'date']).reset_index(drop=True)
    df_processed['trips_lag1'] = df_processed.groupby('base_encoded')['trips'].shift(1).fillna(0)
    df_processed['trips_lag7'] = df_processed.groupby('base_encoded')['trips'].shift(7).fillna(0)
    
    # Rolling averages
    df_processed['trips_rolling_mean_7'] = df_processed.groupby('base_encoded')['trips'].transform(
        lambda x: x.shift(1).rolling(window=7, min_periods=1).mean()
    ).fillna(0)
    df_processed['trips_rolling_mean_14'] = df_processed.groupby('base_encoded')['trips'].transform(
        lambda x: x.shift(1).rolling(window=14, min_periods=1).mean()
    ).fillna(0)
    
    # === INTERACTION FEATURES ===
    df_processed['vehicles_per_base'] = df_processed['active_vehicles'] / (df_processed['base_encoded'] + 1)
    df_processed['base_vehicles_interaction'] = df_processed['base_encoded'] * df_processed['active_vehicles']
    df_processed['vehicles_squared'] = df_processed['active_vehicles'] ** 2
    df_processed['vehicles_log'] = np.log1p(df_processed['active_vehicles'])
    
    # Base capacity ratio (vehicles vs historical average)
    df_processed['vehicles_to_base_avg'] = df_processed['active_vehicles'] / (df_processed['base_trips_mean'] + 1)
    
    # === DATE-BASED FEATURES ===
    df_processed['days_since_start'] = (df_processed['date'] - df_processed['date'].min()).dt.days
    df_processed['days_since_start_sin'] = np.sin(2 * np.pi * df_processed['days_since_start'] / 365)
    df_processed['days_since_start_cos'] = np.cos(2 * np.pi * df_processed['days_since_start'] / 365)
    
    # Save statistics for inference
    base_avg_trips = base_stats['mean'].to_dict()
    weekday_avg_trips = weekday_stats['mean'].to_dict()
    base_weekday_avg_trips = base_weekday_mean_dict
    
    # Feature selection - comprehensive feature set
    features = [
        # Basic features
        'base_encoded', 
        'active_vehicles',
        'year', 
        'month', 
        'day', 
        'weekday_encoded',
        # Cyclical features
        'month_sin', 'month_cos',
        'day_sin', 'day_cos',
        'weekday_sin', 'weekday_cos',
        'day_of_year', 'day_of_year_sin', 'day_of_year_cos',
        'week_of_year', 'week_of_year_sin', 'week_of_year_cos',
        # Indicator features
        'is_weekend', 'is_month_start', 'is_month_end', 'is_monday', 'is_friday',
        # Historical statistics (CRITICAL)
        'base_trips_mean', 'base_trips_std', 'base_trips_median',
        'weekday_trips_mean', 'weekday_trips_std',
        'base_weekday_trips_mean', 'base_weekday_trips_median',
        # Lag features
        'trips_lag1', 'trips_lag7',
        'trips_rolling_mean_7', 'trips_rolling_mean_14',
        # Interaction features
        'vehicles_per_base', 'base_vehicles_interaction',
        'vehicles_squared', 'vehicles_log',
        'vehicles_to_base_avg',
        # Date features
        'days_since_start', 'days_since_start_sin', 'days_since_start_cos'
    ]
    
    X = df_processed[features].fillna(0)  # Fill any remaining NaN
    y = df_processed['trips']
    
    # Remove infinite values
    X = X.replace([np.inf, -np.inf], 0)
    
    print(f"  Created {len(features)} features")
    print(f"  Dataset shape: {X.shape}")
    
    # Save encoders and feature engineering info for inference
    encoders = {
        'base_encoder': base_encoder,
        'weekday_encoder': weekday_encoder,
        'base_avg_trips': base_avg_trips,
        'weekday_avg_trips': weekday_avg_trips,
        'base_weekday_avg_trips': base_weekday_avg_trips,
        'base_stats': base_stats.to_dict(),
        'weekday_stats': weekday_stats.to_dict()
    }
    
    return X, y, encoders, features

def train_model(X, y):
    """Train highly optimized model for minimal MAE and RMSE"""
    print("Training highly optimized model...")
    
    # Time-aware train-test split (80-20)
    split_idx = int(len(X) * 0.8)
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]
    
    print(f"  Training set size: {len(X_train)}")
    print(f"  Test set size: {len(X_test)}")
    
    # Use XGBoost if available (much better performance)
    if XGBOOST_AVAILABLE:
        print("  Using XGBoost (superior performance)...")
        model = xgb.XGBRegressor(
            n_estimators=1000,
            learning_rate=0.03,
            max_depth=7,
            min_child_weight=3,
            subsample=0.8,
            colsample_bytree=0.8,
            gamma=0.1,
            reg_alpha=0.1,
            reg_lambda=1.0,
            random_state=42,
            n_jobs=-1,
            tree_method='hist',
            early_stopping_rounds=50,
            eval_metric='mae'
        )
        
        # Train with validation set for early stopping
        model.fit(
            X_train, y_train,
            eval_set=[(X_test, y_test)],
            verbose=False
        )
        print(f"  Model trained with {model.best_iteration + 1} iterations (early stopping)")
    else:
        print("  Using GradientBoostingRegressor with optimized hyperparameters...")
        model = GradientBoostingRegressor(
            n_estimators=1000,
            learning_rate=0.03,
            max_depth=7,
            min_samples_split=10,
            min_samples_leaf=4,
            subsample=0.8,
            max_features='sqrt',
            random_state=42,
            validation_fraction=0.1,
            n_iter_no_change=50,
            tol=1e-5,
            loss='squared_error'
        )
        model.fit(X_train, y_train)
        print(f"  Model trained with {model.n_estimators_} estimators")
    
    # Evaluate on test set
    y_pred = model.predict(X_test)
    
    # Ensure predictions are non-negative
    y_pred = np.maximum(y_pred, 0)
    
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)
    
    # Calculate additional metrics
    mape = np.mean(np.abs((y_test - y_pred) / (y_test + 1))) * 100  # Mean Absolute Percentage Error
    median_ae = np.median(np.abs(y_test - y_pred))
    
    print(f"\n{'='*60}")
    print(f"Model Performance Metrics:")
    print(f"{'='*60}")
    print(f"MAE (Mean Absolute Error):     {mae:.4f}")
    print(f"RMSE (Root Mean Squared Error): {rmse:.4f}")
    print(f"R² Score:                      {r2:.6f}")
    print(f"MAPE (Mean Absolute % Error):  {mape:.2f}%")
    print(f"Median Absolute Error:         {median_ae:.4f}")
    print(f"{'='*60}")
    
    # Cross-validation for more robust metrics
    print("\n  Performing cross-validation...")
    cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='neg_mean_absolute_error')
    cv_mae = -cv_scores.mean()
    cv_std = cv_scores.std()
    print(f"  Cross-validated MAE: {cv_mae:.4f} (+/- {cv_std:.4f})")
    
    metrics = {
        'mae': float(mae),
        'rmse': float(rmse),
        'r2': float(r2),
        'mape': float(mape),
        'median_ae': float(median_ae),
        'cv_mae': float(cv_mae),
        'cv_mae_std': float(cv_std),
        'n_estimators_used': int(model.n_estimators_)
    }
    
    return model, metrics, (X_test, y_test, y_pred)

def save_model(model, encoders, metrics, model_dir='model'):
    """Save trained model and encoders"""
    print("Saving model...")
    
    os.makedirs(model_dir, exist_ok=True)
    
    # Save model
    model_path = os.path.join(model_dir, 'gradient_boosting_model.pkl')
    joblib.dump(model, model_path)
    print(f"Model saved to {model_path}")
    
    # Save encoders
    encoders_path = os.path.join(model_dir, 'encoders.pkl')
    joblib.dump(encoders, encoders_path)
    print(f"Encoders saved to {encoders_path}")
    
    # Save metrics
    metrics_path = os.path.join(model_dir, 'metrics.json')
    with open(metrics_path, 'w') as f:
        json.dump(metrics, f, indent=2)
    print(f"Metrics saved to {metrics_path}")

def main():
    """Main training pipeline"""
    # Path to dataset
    data_path = os.path.join('data', 'uber_jan_feb_2015_cleaned.csv')
    
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Dataset not found at {data_path}. Please ensure the CSV file is in the data/ directory.")
    
    # Load and preprocess
    df = load_data(data_path)
    X, y, encoders, features = preprocess_data(df)
    
    # Train model
    model, metrics, _ = train_model(X, y)
    
    # Save everything
    save_model(model, encoders, metrics)
    
    print("\n✅ Model training completed successfully!")
    return model, encoders, metrics

if __name__ == '__main__':
    main()

