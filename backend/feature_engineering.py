"""
Feature Engineering Helper for Predictions
Creates all features matching the training pipeline
"""

import numpy as np
import pandas as pd

def create_features(base_encoded, active_vehicles, year, month, day, weekday_encoded, 
                   date_obj, encoders, df_historical=None):
    """
    Create all features for prediction matching training pipeline
    
    Args:
        base_encoded: Encoded base number
        active_vehicles: Number of active vehicles
        year, month, day: Date components
        weekday_encoded: Encoded weekday
        date_obj: Pandas datetime object
        encoders: Dictionary with encoders and statistics
        df_historical: Optional historical dataframe for lag features
    
    Returns:
        numpy array of features in correct order
    """
    features_list = []
    
    # === BASIC FEATURES ===
    features_list.extend([base_encoded, active_vehicles, year, month, day, weekday_encoded])
    
    # === CYCLICAL FEATURES ===
    month_sin = np.sin(2 * np.pi * month / 12)
    month_cos = np.cos(2 * np.pi * month / 12)
    day_sin = np.sin(2 * np.pi * day / 31)
    day_cos = np.cos(2 * np.pi * day / 31)
    weekday_sin = np.sin(2 * np.pi * weekday_encoded / 7)
    weekday_cos = np.cos(2 * np.pi * weekday_encoded / 7)
    features_list.extend([month_sin, month_cos, day_sin, day_cos, weekday_sin, weekday_cos])
    
    # Day of year
    day_of_year = date_obj.timetuple().tm_yday
    day_of_year_sin = np.sin(2 * np.pi * day_of_year / 365.25)
    day_of_year_cos = np.cos(2 * np.pi * day_of_year / 365.25)
    features_list.extend([day_of_year, day_of_year_sin, day_of_year_cos])
    
    # Week of year
    week_of_year = date_obj.isocalendar()[1]
    week_of_year_sin = np.sin(2 * np.pi * week_of_year / 52)
    week_of_year_cos = np.cos(2 * np.pi * week_of_year / 52)
    features_list.extend([week_of_year, week_of_year_sin, week_of_year_cos])
    
    # === INDICATOR FEATURES ===
    is_weekend = 1 if weekday_encoded >= 5 else 0
    is_month_start = 1 if day <= 3 else 0
    is_month_end = 1 if day >= 28 else 0
    is_monday = 1 if weekday_encoded == 0 else 0
    is_friday = 1 if weekday_encoded == 4 else 0
    features_list.extend([is_weekend, is_month_start, is_month_end, is_monday, is_friday])
    
    # === HISTORICAL STATISTICS ===
    base_stats = encoders.get('base_stats', {})
    if isinstance(base_stats, dict) and base_encoded in base_stats:
        base_trips_mean = base_stats[base_encoded].get('mean', 0.0) if isinstance(base_stats[base_encoded], dict) else 0.0
        base_trips_std = base_stats[base_encoded].get('std', 0.0) if isinstance(base_stats[base_encoded], dict) else 0.0
        base_trips_median = base_stats[base_encoded].get('median', 0.0) if isinstance(base_stats[base_encoded], dict) else 0.0
    else:
        # Fallback to base_avg_trips
        base_avg_dict = encoders.get('base_avg_trips', {})
        base_trips_mean = base_avg_dict.get(base_encoded, base_avg_dict.get(str(base_encoded), 0.0))
        base_trips_std = 0.0
        base_trips_median = base_trips_mean
    
    weekday_stats = encoders.get('weekday_stats', {})
    if isinstance(weekday_stats, dict) and weekday_encoded in weekday_stats:
        weekday_trips_mean = weekday_stats[weekday_encoded].get('mean', 0.0) if isinstance(weekday_stats[weekday_encoded], dict) else 0.0
        weekday_trips_std = weekday_stats[weekday_encoded].get('std', 0.0) if isinstance(weekday_stats[weekday_encoded], dict) else 0.0
    else:
        weekday_avg_dict = encoders.get('weekday_avg_trips', {})
        weekday_trips_mean = weekday_avg_dict.get(weekday_encoded, weekday_avg_dict.get(str(weekday_encoded), 0.0))
        weekday_trips_std = 0.0
    
    # Base + Weekday combination
    base_weekday_dict = encoders.get('base_weekday_avg_trips', {})
    base_weekday_trips_mean = base_weekday_dict.get((base_encoded, weekday_encoded), 0.0)
    base_weekday_trips_median = base_weekday_trips_mean  # Approximate
    
    features_list.extend([
        base_trips_mean, base_trips_std, base_trips_median,
        weekday_trips_mean, weekday_trips_std,
        base_weekday_trips_mean, base_weekday_trips_median
    ])
    
    # === LAG FEATURES (set to 0 for single predictions) ===
    trips_lag1 = 0.0
    trips_lag7 = 0.0
    trips_rolling_mean_7 = base_trips_mean  # Use base average as proxy
    trips_rolling_mean_14 = base_trips_mean
    features_list.extend([trips_lag1, trips_lag7, trips_rolling_mean_7, trips_rolling_mean_14])
    
    # === INTERACTION FEATURES ===
    vehicles_per_base = active_vehicles / (base_encoded + 1) if (base_encoded + 1) > 0 else 0
    base_vehicles_interaction = base_encoded * active_vehicles
    vehicles_squared = active_vehicles ** 2
    vehicles_log = np.log1p(active_vehicles)
    vehicles_to_base_avg = active_vehicles / (base_trips_mean + 1) if (base_trips_mean + 1) > 0 else 0
    features_list.extend([
        vehicles_per_base, base_vehicles_interaction,
        vehicles_squared, vehicles_log, vehicles_to_base_avg
    ])
    
    # === DATE FEATURES ===
    if df_historical is not None and len(df_historical) > 0:
        days_since_start = (date_obj - df_historical['date'].min()).days
    else:
        # Use a default date (2015-01-01)
        default_start = pd.Timestamp('2015-01-01')
        days_since_start = (date_obj - default_start).days
    
    days_since_start_sin = np.sin(2 * np.pi * days_since_start / 365)
    days_since_start_cos = np.cos(2 * np.pi * days_since_start / 365)
    features_list.extend([days_since_start, days_since_start_sin, days_since_start_cos])
    
    return np.array([features_list])


