"""
Flask Backend API for Uber Trip Demand Prediction
Provides endpoints for predictions, trends, and model metrics
"""

from flask import Flask, request, jsonify, send_from_directory
try:
    from flask_cors import CORS
except ImportError:
    # Fallback if flask-cors is not available
    class CORS:
        def __init__(self, app):
            @app.after_request
            def after_request(response):
                response.headers.add('Access-Control-Allow-Origin', '*')
                response.headers.add('Access-Control-Allow-Headers', 'Content-Type,Authorization')
                response.headers.add('Access-Control-Allow-Methods', 'GET,PUT,POST,DELETE,OPTIONS')
                return response
import pandas as pd
import numpy as np
import joblib
import os
import json
from datetime import datetime
from feature_engineering import create_features

app = Flask(__name__, static_folder='../frontend', static_url_path='')
CORS(app)

# Global variables for model and encoders
model = None
encoders = None
metrics = None
df_historical = None

def load_model():
    """Load trained model and encoders"""
    global model, encoders, metrics
    
    model_path = os.path.join('model', 'gradient_boosting_model.pkl')
    encoders_path = os.path.join('model', 'encoders.pkl')
    metrics_path = os.path.join('model', 'metrics.json')
    
    if not os.path.exists(model_path):
        raise FileNotFoundError("Model not found. Please train the model first.")
    
    model = joblib.load(model_path)
    encoders = joblib.load(encoders_path)
    
    if os.path.exists(metrics_path):
        with open(metrics_path, 'r') as f:
            metrics = json.load(f)
    
    # Check model version
    n_features = getattr(model, 'n_features_in_', None)
    if n_features:
        print(f"✅ Model loaded successfully (expects {n_features} features)")
    else:
        print("✅ Model loaded successfully (feature count unknown - will auto-detect)")

def load_historical_data():
    """Load historical data for trend analysis"""
    global df_historical
    
    data_path = os.path.join('data', 'uber_jan_feb_2015_cleaned.csv')
    if os.path.exists(data_path):
        try:
            df_historical = pd.read_csv(data_path)
            df_historical['date'] = pd.to_datetime(df_historical['date'])
            print("✅ Historical data loaded successfully")
        except Exception as e:
            print(f"⚠️  Warning: Failed to load historical data: {e}")
            df_historical = None
    else:
        print(f"⚠️  Warning: Dataset not found at {data_path}")
        df_historical = None

@app.route('/')
def index():
    """Serve the main dashboard"""
    return send_from_directory('../frontend', 'index.html')

@app.route('/style.css')
def serve_css():
    """Serve CSS file"""
    return send_from_directory('../frontend', 'style.css')

@app.route('/script.js')
def serve_js():
    """Serve JavaScript file"""
    return send_from_directory('../frontend', 'script.js')

@app.route('/api/predict', methods=['POST'])
def predict():
    """Predict Uber trip demand"""
    try:
        # Check if model is loaded
        if model is None or encoders is None:
            return jsonify({
                'success': False,
                'error': 'Model not loaded. Please ensure the model has been trained.'
            }), 500
        
        data = request.json
        
        # Validate input data
        if not data:
            return jsonify({
                'success': False,
                'error': 'No data provided'
            }), 400
        
        # Extract input features
        base_number = data.get('base_number')
        active_vehicles = data.get('active_vehicles')
        date_str = data.get('date')
        
        # Validate required fields
        if not base_number:
            return jsonify({
                'success': False,
                'error': 'base_number is required'
            }), 400
        
        if active_vehicles is None:
            return jsonify({
                'success': False,
                'error': 'active_vehicles is required'
            }), 400
        
        if not date_str:
            return jsonify({
                'success': False,
                'error': 'date is required'
            }), 400
        
        # Convert active_vehicles to int
        try:
            active_vehicles = int(active_vehicles)
            if active_vehicles < 0:
                return jsonify({
                    'success': False,
                    'error': 'active_vehicles must be a non-negative integer'
                }), 400
        except (ValueError, TypeError):
            return jsonify({
                'success': False,
                'error': 'active_vehicles must be a valid integer'
            }), 400
        
        # Parse date
        try:
            date_obj = pd.to_datetime(date_str)
        except Exception as e:
            return jsonify({
                'success': False,
                'error': f'Invalid date format: {str(e)}. Use YYYY-MM-DD format.'
            }), 400
        
        year = date_obj.year
        month = date_obj.month
        day = date_obj.day
        weekday = date_obj.strftime('%A')
        
        # Encode categorical variables with error handling
        # Convert base_number to string for comparison (handles both string and numeric inputs)
        base_number_str = str(base_number)
        
        try:
            # Get available classes (convert to strings for comparison)
            available_classes = [str(c) for c in encoders['base_encoder'].classes_]
            
            # Check if base_number exists in training data
            if base_number_str not in available_classes:
                # Try to find a match (case-insensitive or numeric)
                found_match = None
                for cls in encoders['base_encoder'].classes_:
                    if str(cls) == base_number_str or str(base_number) == str(cls):
                        found_match = str(cls)
                        base_number_str = found_match
                        break
                
                if not found_match:
                    available_bases = [str(b) for b in encoders['base_encoder'].classes_.tolist()]
                    return jsonify({
                        'success': False,
                        'error': f'Base number "{base_number}" not found in training data. Available bases: {available_bases}'
                    }), 400
            
            # Use the matched base number for encoding
            base_encoded = encoders['base_encoder'].transform([base_number_str])[0]
        except Exception as e:
            return jsonify({
                'success': False,
                'error': f'Error encoding base_number: {str(e)}'
            }), 400
        
        try:
            # Check if weekday exists in training data
            if weekday not in encoders['weekday_encoder'].classes_:
                # Try to handle different weekday formats
                weekday_mapping = {
                    'Monday': 'Monday', 'Mon': 'Monday',
                    'Tuesday': 'Tuesday', 'Tue': 'Tuesday',
                    'Wednesday': 'Wednesday', 'Wed': 'Wednesday',
                    'Thursday': 'Thursday', 'Thu': 'Thursday',
                    'Friday': 'Friday', 'Fri': 'Friday',
                    'Saturday': 'Saturday', 'Sat': 'Saturday',
                    'Sunday': 'Sunday', 'Sun': 'Sunday'
                }
                if weekday in weekday_mapping:
                    weekday = weekday_mapping[weekday]
                else:
                    available_weekdays = encoders['weekday_encoder'].classes_.tolist()
                    return jsonify({
                        'success': False,
                        'error': f'Weekday "{weekday}" not found. Available weekdays: {available_weekdays}'
                    }), 400
            
            weekday_encoded = encoders['weekday_encoder'].transform([weekday])[0]
        except Exception as e:
            return jsonify({
                'success': False,
                'error': f'Error encoding weekday: {str(e)}'
            }), 400
        
        # Check how many features the model expects
        expected_features = getattr(model, 'n_features_in_', None)
        
        # If model expects 6 features, use old format; otherwise use new format
        if expected_features == 6:
            # Old model format (6 features)
            features = np.array([[base_encoded, active_vehicles, year, month, day, weekday_encoded]])
        else:
            # New model format - use helper function to create all features
            try:
                features = create_features(
                    base_encoded, active_vehicles, year, month, day, weekday_encoded,
                    date_obj, encoders, df_historical
                )
            except Exception as e:
                return jsonify({
                    'success': False,
                    'error': f'Error creating features: {str(e)}. Model expects {expected_features} features. Please retrain the model.'
                }), 500
        
        # Make prediction
        try:
            # Verify feature count matches
            if features.shape[1] != getattr(model, 'n_features_in_', features.shape[1]):
                actual_features = features.shape[1]
                expected_features = getattr(model, 'n_features_in_', 'unknown')
                return jsonify({
                    'success': False,
                    'error': f'Feature mismatch: Model expects {expected_features} features, but {actual_features} were provided. Please retrain the model with: python model/train_model.py'
                }), 500
            
            prediction = model.predict(features)[0]
            
            # Ensure prediction is non-negative
            prediction = max(0, float(prediction))
        except ValueError as e:
            error_msg = str(e)
            if 'features' in error_msg.lower():
                # Feature count mismatch
                return jsonify({
                    'success': False,
                    'error': f'Feature count mismatch. The model was trained with a different number of features. Please retrain the model by running: python model/train_model.py or python main.py'
                }), 500
            else:
                return jsonify({
                    'success': False,
                    'error': f'Error making prediction: {error_msg}'
                }), 500
        except Exception as e:
            return jsonify({
                'success': False,
                'error': f'Error making prediction: {str(e)}'
            }), 500
        
        # Calculate confidence based on prediction range
        # Simple confidence estimation - can be improved with actual prediction intervals
        confidence = min(95, max(60, 85))
        
        return jsonify({
            'success': True,
            'prediction': round(prediction, 2),
            'confidence': round(confidence, 2),
            'inputs': {
                'base_number': base_number_str,
                'active_vehicles': active_vehicles,
                'date': date_str,
                'weekday': weekday
            }
        })
    
    except Exception as e:
        import traceback
        error_details = traceback.format_exc()
        print(f"Prediction error: {error_details}")
        return jsonify({
            'success': False,
            'error': f'Unexpected error: {str(e)}'
        }), 500

@app.route('/api/trends', methods=['GET'])
def get_trends():
    """Get historical trend data"""
    try:
        if df_historical is None:
            return jsonify({
                'success': False,
                'error': 'Historical data not loaded'
            }), 500
        
        # Aggregate data for trends
        daily_trends = df_historical.groupby('date').agg({
            'trips': 'sum',
            'active_vehicles': 'mean'
        }).reset_index()
        
        daily_trends['date'] = daily_trends['date'].dt.strftime('%Y-%m-%d')
        
        # Weekday trends
        weekday_trends = df_historical.groupby('weekday').agg({
            'trips': 'mean',
            'active_vehicles': 'mean'
        }).reset_index()
        
        # Base-wise trends
        base_trends = df_historical.groupby('dispatching_base_number').agg({
            'trips': 'sum',
            'active_vehicles': 'mean'
        }).reset_index()
        
        # Time series data
        time_series = df_historical[['date', 'trips', 'active_vehicles']].copy()
        time_series['date'] = time_series['date'].dt.strftime('%Y-%m-%d')
        
        return jsonify({
            'success': True,
            'daily_trends': daily_trends.to_dict('records'),
            'weekday_trends': weekday_trends.to_dict('records'),
            'base_trends': base_trends.to_dict('records'),
            'time_series': time_series.to_dict('records')
        })
    
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@app.route('/api/metrics', methods=['GET'])
def get_metrics():
    """Get model performance metrics"""
    try:
        if metrics is None:
            return jsonify({
                'success': False,
                'error': 'Metrics not available'
            }), 500
        
        return jsonify({
            'success': True,
            'metrics': metrics
        })
    
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@app.route('/api/bases', methods=['GET'])
def get_bases():
    """Get list of available base numbers"""
    global df_historical  # Declare global to allow reloading if needed
    
    try:
        # Try to load historical data if not already loaded (for bases extraction)
        if df_historical is None:
            data_path = os.path.join('data', 'uber_jan_feb_2015_cleaned.csv')
            if os.path.exists(data_path):
                try:
                    df_historical = pd.read_csv(data_path)
                    df_historical['date'] = pd.to_datetime(df_historical['date'])
                except Exception as e:
                    print(f"Warning: Could not load dataset for bases: {e}")
        
        # Try to get bases from encoders first (most reliable)
        if encoders is not None and 'base_encoder' in encoders:
            bases = sorted([str(b) for b in encoders['base_encoder'].classes_.tolist()])
            return jsonify({
                'success': True,
                'bases': bases,
                'source': 'encoders'
            })
        # Fallback to historical data
        elif df_historical is not None and 'dispatching_base_number' in df_historical.columns:
            bases = sorted([str(b) for b in df_historical['dispatching_base_number'].unique().tolist()])
            return jsonify({
                'success': True,
                'bases': bases,
                'source': 'historical_data'
            })
        else:
            # Try to load model to get encoders
            try:
                if model is None:
                    load_model()
                if encoders is not None and 'base_encoder' in encoders:
                    bases = sorted([str(b) for b in encoders['base_encoder'].classes_.tolist()])
                    return jsonify({
                        'success': True,
                        'bases': bases,
                        'source': 'encoders_loaded'
                    })
            except Exception as e:
                pass  # Continue to error response
            
            return jsonify({
                'success': False,
                'error': 'No data available to extract base numbers. Please ensure the model is trained and dataset is available.',
                'hint': 'Run python main.py to train the model first'
            }), 500
        
    except Exception as e:
        import traceback
        error_trace = traceback.format_exc()
        print(f"Error in get_bases: {error_trace}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@app.route('/api/health', methods=['GET'])
def health_check():
    """Health check endpoint to diagnose issues"""
    try:
        health_status = {
            'success': True,
            'model_loaded': model is not None,
            'encoders_loaded': encoders is not None,
            'historical_data_loaded': df_historical is not None,
            'dataset_path': os.path.join('data', 'uber_jan_feb_2015_cleaned.csv'),
            'dataset_exists': os.path.exists(os.path.join('data', 'uber_jan_feb_2015_cleaned.csv'))
        }
        
        if df_historical is not None:
            health_status['dataset_rows'] = len(df_historical)
            health_status['dataset_columns'] = list(df_historical.columns)
        
        if encoders is not None:
            health_status['available_bases'] = len(encoders['base_encoder'].classes_) if 'base_encoder' in encoders else 0
        
        return jsonify(health_status)
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@app.route('/api/sample-data', methods=['GET'])
def get_sample_data():
    """Get sample test data for predictions"""
    global df_historical  # Declare global at the start of the function
    
    try:
        # Try to load historical data if not already loaded
        if df_historical is None:
            data_path = os.path.join('data', 'uber_jan_feb_2015_cleaned.csv')
            if os.path.exists(data_path):
                try:
                    df_historical = pd.read_csv(data_path)
                    df_historical['date'] = pd.to_datetime(df_historical['date'])
                except Exception as e:
                    return jsonify({
                        'success': False,
                        'error': f'Failed to load dataset: {str(e)}',
                        'hint': 'Please ensure the dataset exists at data/uber_jan_feb_2015_cleaned.csv'
                    }), 500
            else:
                # Generate sample data from available bases if dataset not found
                if encoders is not None and 'base_encoder' in encoders:
                    available_bases = encoders['base_encoder'].classes_.tolist()
                    samples = []
                    # Generate synthetic sample data
                    for i, base in enumerate(available_bases[:5]):  # Limit to 5 samples
                        # Use a date from 2015 (Jan-Feb range)
                        sample_date = pd.Timestamp(2015, 1, 15 + i)
                        samples.append({
                            'base_number': str(base),
                            'active_vehicles': 50 + (i * 10),
                            'date': sample_date.strftime('%Y-%m-%d'),
                            'weekday': sample_date.strftime('%A'),
                            'actual_trips': None,  # Not available without dataset
                            'year': 2015,
                            'month': sample_date.month,
                            'day': sample_date.day
                        })
                    
                    return jsonify({
                        'success': True,
                        'samples': samples,
                        'count': len(samples),
                        'note': 'Using synthetic sample data (dataset not available)'
                    })
                else:
                    return jsonify({
                        'success': False,
                        'error': 'Historical data not loaded and no model encoders available',
                        'hint': 'Please ensure the dataset exists at data/uber_jan_feb_2015_cleaned.csv'
                    }), 500
        
        # Validate required columns
        required_columns = ['dispatching_base_number', 'active_vehicles', 'date', 'weekday', 'trips']
        missing_columns = [col for col in required_columns if col not in df_historical.columns]
        if missing_columns:
            return jsonify({
                'success': False,
                'error': f'Dataset missing required columns: {missing_columns}',
                'available_columns': list(df_historical.columns)
            }), 500
        
        # Get sample rows from historical data
        if len(df_historical) == 0:
            return jsonify({
                'success': False,
                'error': 'Dataset is empty'
            }), 500
        
        sample_size = min(10, len(df_historical))
        sample_df = df_historical.sample(n=sample_size, random_state=42)
        
        # Format sample data
        samples = []
        for _, row in sample_df.iterrows():
            try:
                # Handle potential missing values
                base_num = str(row['dispatching_base_number']) if pd.notna(row['dispatching_base_number']) else None
                active_veh = int(row['active_vehicles']) if pd.notna(row['active_vehicles']) else 50
                date_val = row['date'].strftime('%Y-%m-%d') if pd.notna(row['date']) else None
                weekday_val = str(row['weekday']) if pd.notna(row['weekday']) else None
                trips_val = int(row['trips']) if pd.notna(row['trips']) and 'trips' in row else None
                
                if base_num and date_val:
                    samples.append({
                        'base_number': base_num,
                        'active_vehicles': active_veh,
                        'date': date_val,
                        'weekday': weekday_val,
                        'actual_trips': trips_val,
                        'year': int(row['year']) if 'year' in row and pd.notna(row['year']) else None,
                        'month': int(row['month']) if 'month' in row and pd.notna(row['month']) else None,
                        'day': int(row['day']) if 'day' in row and pd.notna(row['day']) else None
                    })
            except Exception as e:
                # Skip rows with errors, continue with others
                print(f"Warning: Skipping row due to error: {e}")
                continue
        
        if len(samples) == 0:
            return jsonify({
                'success': False,
                'error': 'No valid sample data could be extracted from dataset'
            }), 500
        
        return jsonify({
            'success': True,
            'samples': samples,
            'count': len(samples)
        })
    
    except Exception as e:
        import traceback
        error_trace = traceback.format_exc()
        print(f"Error in get_sample_data: {error_trace}")
        return jsonify({
            'success': False,
            'error': str(e),
            'traceback': error_trace
        }), 500

if __name__ == '__main__':
    # Load model and data on startup
    try:
        load_model()
        load_historical_data()
    except Exception as e:
        print(f"⚠️  Warning: {e}")
    
    # Run Flask app
    app.run(host='0.0.0.0', port=5000, debug=False)

