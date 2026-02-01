"""
Uber Trip Demand Prediction System - Main Entry Point
Single-command execution: python main.py
"""

import os
import sys
import subprocess
from pathlib import Path

def check_dataset():
    """Check if dataset exists"""
    data_path = Path('data/uber_jan_feb_2015_cleaned.csv')
    if not data_path.exists():
        print("⚠️  Warning: Dataset not found at data/uber_jan_feb_2015_cleaned.csv")
        print("   Please ensure the CSV file is placed in the data/ directory.")
        return False
    return True

def check_model():
    """Check if trained model exists"""
    model_path = Path('model/gradient_boosting_model.pkl')
    return model_path.exists()

def train_model_if_needed():
    """Train model if it doesn't exist"""
    if not check_model():
        print("\n🔧 Model not found. Training model...")
        print("=" * 60)
        
        try:
            from model.train_model import main as train_main
            train_main()
            print("=" * 60)
            print("✅ Model training completed!\n")
            return True
        except Exception as e:
            print(f"\n❌ Error during model training: {e}")
            print("   Please check that the dataset is in the correct location.")
            return False
    else:
        print("✅ Model found. Skipping training.")
        return True

def start_backend():
    """Start Flask backend server"""
    print("\n🚀 Starting backend server...")
    print("=" * 60)
    print("📊 Dashboard will be available at: http://localhost:5000")
    print("=" * 60)
    print("\n💡 Press Ctrl+C to stop the server\n")
    
    try:
        # Import and run Flask app
        sys.path.insert(0, 'backend')
        from app import app, load_model, load_historical_data
        
        # Ensure model and data are loaded before starting server
        try:
            load_model()
        except Exception as e:
            print(f"⚠️  Warning: Could not load model: {e}")
        
        try:
            load_historical_data()
        except Exception as e:
            print(f"⚠️  Warning: Could not load historical data: {e}")
        
        app.run(host='0.0.0.0', port=5000, debug=False)
    except KeyboardInterrupt:
        print("\n\n👋 Server stopped. Goodbye!")
    except Exception as e:
        print(f"\n❌ Error starting server: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

def main():
    """Main entry point"""
    print("=" * 60)
    print("🚕 UBER TRIP DEMAND PREDICTION SYSTEM")
    print("=" * 60)
    
    # Check dataset
    if not check_dataset():
        print("\n❌ Cannot proceed without dataset.")
        sys.exit(1)
    
    # Train model if needed
    if not train_model_if_needed():
        print("\n❌ Cannot proceed without trained model.")
        sys.exit(1)
    
    # Start backend
    start_backend()

if __name__ == '__main__':
    main()

