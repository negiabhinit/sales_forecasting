#!/bin/bash

# Sales Forecasting Project Setup Script
# This script sets up the environment and downloads the dataset

echo "🚀 Setting up Sales Forecasting Project..."
echo ""

# Create virtual environment (optional but recommended)
# python3 -m venv venv
# source venv/bin/activate

# Install dependencies
echo "📦 Installing dependencies..."
pip install -r requirements.txt

# Create directories if they don't exist
echo "📁 Creating directories..."
mkdir -p data
mkdir -p models
mkdir -p reports

echo ""
echo "✅ Setup complete!"
echo ""
echo "📥 NEXT STEP: Download the dataset"
echo "   1. Go to: https://www.kaggle.com/competitions/store-sales-time-series-forecasting"
echo "   2. Download the dataset files:"
echo "      - train.csv"
echo "      - test.csv"
echo "      - stores.csv"
echo "      - oil.csv"
echo "      - holidays_events.csv"
echo "   3. Place these files in the 'data/' folder"
echo ""
echo "📓 Then run the notebook:"
echo "   cd notebooks"
echo "   jupyter notebook"
echo ""
echo "📝 Or run the Python scripts directly:"
echo "   python -m src.data_loader"
echo ""
