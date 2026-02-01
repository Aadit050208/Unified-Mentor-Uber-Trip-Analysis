# 🚕 Uber Trip Demand Prediction System

A production-quality machine learning system for predicting Uber trip demand with an interactive analytics dashboard.

## 🎯 Features

- **Gradient Boosting Regressor** for accurate demand prediction
- **Interactive Dashboard** with real-time predictions and visualizations
- **Time-Aware Modeling** that considers temporal patterns
- **Single-Command Execution** - just run `python main.py`
- **Professional UI/UX** with dark/light theme toggle
- **Comprehensive Analytics** including daily trends, weekday patterns, and base comparisons

## 📋 Prerequisites

- Python 3.8 or higher
- Required packages (install via `pip install -r requirements.txt`)

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Place Dataset

Ensure your dataset is located at:
```
data/uber_jan_feb_2015_cleaned.csv
```

The dataset should contain the following columns:
- `dispatching_base_number` (categorical)
- `date` (datetime)
- `active_vehicles` (integer)
- `trips` (integer - target variable)
- `year` (integer)
- `month` (integer)
- `day` (integer)
- `weekday` (categorical)

### 3. Run the System

```bash
python main.py
```

The system will:
1. Check for the dataset
2. Train the model if it doesn't exist
3. Start the backend server
4. Serve the dashboard at `http://localhost:5000`

## 📁 Project Structure

```
uber-trip-analysis/
│
├── data/
│   └── uber_jan_feb_2015_cleaned.csv
│
├── model/
│   ├── train_model.py
│   ├── gradient_boosting_model.pkl
│   ├── encoders.pkl
│   └── metrics.json
│
├── backend/
│   └── app.py
│
├── frontend/
│   ├── index.html
│   ├── style.css
│   └── script.js
│
├── main.py
├── requirements.txt
└── README.md
```

## 🎨 Dashboard Features

### Real-Time Prediction Panel
- Input base number, active vehicles, and date
- Get instant predictions with confidence scores
- Visual feedback with animated results

### Historical Trend Analysis
- Daily trip trends over time
- Weekday demand patterns
- Base-wise trip comparisons
- Trips vs active vehicles correlation

### Model Performance Metrics
- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- R² Score

### Interactive Charts
- Line charts for time series
- Bar charts for categorical comparisons
- Hover tooltips and smooth animations
- Responsive design

## 🔧 API Endpoints

- `GET /` - Dashboard homepage
- `POST /api/predict` - Predict trip demand
- `GET /api/trends` - Get historical trend data
- `GET /api/metrics` - Get model performance metrics
- `GET /api/bases` - Get list of available base numbers

## 📊 Model Details

**Algorithm:** Gradient Boosting Regressor

**Why Gradient Boosting?**
- Captures non-linear demand patterns
- Handles complex feature interactions
- Provides higher accuracy than Linear Regression and Random Forest
- Optimized for time-series demand forecasting

**Features Used:**
- Base number (encoded)
- Active vehicles
- Temporal features (year, month, day, weekday)
- Time-aware train-test split (80-20)

**Evaluation Metrics:**
- MAE (Mean Absolute Error)
- RMSE (Root Mean Squared Error)
- R² Score (Coefficient of Determination)

## 🎯 Usage Example

1. Open `http://localhost:5000` in your browser
2. Select a base number from the dropdown
3. Enter the number of active vehicles
4. Choose a date
5. Click "Predict Demand"
6. View the predicted trips with confidence score

## 🛠️ Development

### Training Model Manually

```bash
python model/train_model.py
```

### Running Backend Only

```bash
python backend/app.py
```

## 📝 Notes

- The model is automatically trained on first run if not found
- All predictions are made offline (no external APIs)
- The dashboard is fully responsive and works on mobile devices
- Dark/light theme preference is saved in browser localStorage

## 🏆 Production Ready

- Clean, maintainable code structure
- Error handling and validation
- Professional UI/UX design
- Scalable architecture
- Comprehensive documentation

## 📄 License

This project is for educational and demonstration purposes.

---

Built with ❤️ using Python, Flask, scikit-learn, and Chart.js


