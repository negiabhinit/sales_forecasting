# 🚀 Quick Start Guide

## Sales Forecasting Project

This project provides a complete framework for forecasting retail sales using multiple machine learning approaches.

---

## 📥 Step 1: Download Dataset

1. Visit: **https://www.kaggle.com/competitions/store-sales-time-series-forecasting**
2. Download these files:
   - `train.csv` - Training data (sales records)
   - `test.csv` - Test data for predictions
   - `stores.csv` - Store metadata
   - `oil.csv` - Daily oil prices
   - `holidays_events.csv` - Holiday information

3. Place all files in the `data/` folder

---

## ⚙️ Step 2: Setup Environment

```bash
# Navigate to project
cd /Users/abhinit/Desktop/sales_forecasting

# Run setup script
./setup.sh

# OR manually install dependencies
pip install -r requirements.txt
```

---

## 📊 Step 3: Run Analysis

### Option A: Jupyter Notebook (Recommended)
```bash
cd notebooks
jupyter notebook
```
Then open `01_exploration.ipynb` and run cells sequentially.

### Option B: Python Scripts
```bash
# Load and explore data
python -m src.data_loader

# Run full pipeline
python -m src.models
```

---

## 📁 Project Structure

```
sales_forecasting/
├── data/                  # Place dataset files here
│   ├── train.csv
│   ├── test.csv
│   ├── stores.csv
│   ├── oil.csv
│   └── holidays_events.csv
├── notebooks/            # Jupyter notebooks
│   └── 01_exploration.ipynb
├── src/                  # Python modules
│   ├── __init__.py
│   ├── data_loader.py
│   ├── feature_engineering.py
│   ├── models.py
│   └── evaluation.py
├── models/               # Saved trained models
├── reports/              # Generated visualizations
├── README.md
├── requirements.txt
├── setup.sh
└── QUICKSTART.md
```

---

## 🔬 What's Included

### Data Processing
- Load and merge multiple data sources
- Handle missing values
- Aggregate by different dimensions

### Feature Engineering
- Time-based features (day, month, year, etc.)
- Lag features (1, 7, 14, 30 days)
- Rolling statistics (mean, std, min, max)
- Cyclical encoding for periodic features

### Models
| Model | Type | Best For |
|-------|------|----------|
| Linear Regression | Traditional ML | Baseline |
| Random Forest | Ensemble | Robust predictions |
| XGBoost | Gradient Boosting | High accuracy |
| ARIMA | Time Series | Short-term forecasts |
| Prophet | Time Series | Seasonal patterns |

### Evaluation Metrics
- MAE (Mean Absolute Error)
- RMSE (Root Mean Squared Error)
- MAPE (Mean Absolute Percentage Error)
- R² Score
- MASE (Mean Absolute Scaled Error)

---

## 🎯 Next Steps After Setup

1. **Explore Data** - Run the Jupyter notebook to understand patterns
2. **Feature Engineering** - Customize features for your needs
3. **Train Models** - Train multiple models and compare
4. **Evaluate** - Check which model performs best
5. **Forecast** - Generate predictions for future dates
6. **Deploy** - Save best model for production use

---

## 💡 Tips

- Start with the Jupyter notebook for interactive analysis
- XGBoost typically performs best for this dataset
- Look at feature importance to understand key drivers
- Use cross-validation for more reliable estimates
- Consider ensemble methods for production

---

## 🆘 Troubleshooting

**Missing dataset files?**
→ Make sure all 5 CSV files are in the `data/` folder

**Import errors?**
→ Run `pip install -r requirements.txt` again

**Prophet installation issues?**
→ Try: `pip install prophet` separately

**Memory issues with large dataset?**
→ Use subsampling or aggregate to daily level

---

## 📚 Resources

- Kaggle Competition: https://www.kaggle.com/competitions/store-sales-time-series-forecasting
- Prophet Documentation: https://facebook.github.io/prophet/
- XGBoost: https://xgboost.readthedocs.io/

---

**Good luck with your forecasting project!** 🎉
