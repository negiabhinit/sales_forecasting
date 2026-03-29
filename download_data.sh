#!/bin/bash

# ===========================================
# Sales Forecasting - Data Download Script
# ===========================================

set -e  # Exit on error

# Define paths
PROJECT_ROOT="$(cd "$(dirname "$0")" && pwd)"
DATA_DIR="$PROJECT_ROOT/data"

# Kaggle competition name
COMPETITION="store-sales-time-series-forecasting"

# Common download locations to check
DOWNLOAD_LOCATIONS=(
    "$HOME/Downloads/store-sales-time-series-forecasting"
    "$HOME/Downloads/store-sales-time-series-forecasting.zip"
    "$PROJECT_ROOT/../store-sales-time-series-forecasting"
)

echo "=========================================="
echo "Sales Forecasting - Data Download"
echo "=========================================="
echo ""

# Create data directory if it doesn't exist
echo "📁 Creating data directory..."
mkdir -p "$DATA_DIR"

# Function to check if data exists
check_existing_data() {
    ls "$DATA_DIR"/*.csv 1> /dev/null 2>&1
}

# Function to copy data from source
copy_data_to_project() {
    local SOURCE_DIR="$1"
    
    echo "📦 Copying data files..."
    
    # Copy all CSV files
    cp "$SOURCE_DIR"/*.csv "$DATA_DIR/" 2>/dev/null || true
    
    # If it's a zip file, extract it
    if [[ "$SOURCE_DIR" == *.zip ]]; then
        echo "📦 Extracting ZIP archive..."
        unzip -o "$SOURCE_DIR" -d "$DATA_DIR"
    fi
    
    echo "✅ Data copied successfully!"
}

# Check if data already exists in project directory
if check_existing_data; then
    echo "✅ Data files already exist in $DATA_DIR"
    echo ""
    echo "📋 Current files:"
    ls -la "$DATA_DIR"/*.csv 2>/dev/null || ls -la "$DATA_DIR"/
    echo ""
    echo "To re-download, please delete existing files first:"
    echo "   rm -rf $DATA_DIR/*.csv"
    exit 0
fi

# Check for data in common download locations
SOURCE_DATA=""
for LOC in "${DOWNLOAD_LOCATIONS[@]}"; do
    if [[ -d "$LOC" ]]; then
        if ls "$LOC"/*.csv 1> /dev/null 2>&1; then
            SOURCE_DATA="$LOC"
            break
        fi
    elif [[ -f "$LOC" ]] && [[ "$LOC" == *.zip ]]; then
        SOURCE_DATA="$LOC"
        break
    fi
done

# If source data found, copy it
if [[ -n "$SOURCE_DATA" ]]; then
    echo "📂 Found data at: $SOURCE_DATA"
    copy_data_to_project "$SOURCE_DATA"
    
    echo ""
    echo "📋 Data files now in project:"
    ls -la "$DATA_DIR"/*.csv
    
# Otherwise, try Kaggle CLI
elif command -v kaggle &> /dev/null; then
    echo "✅ Kaggle CLI found"
    
    echo ""
    echo "📥 Downloading dataset from Kaggle..."
    cd "$DATA_DIR"
    
    # Download competition data
    kaggle competitions download -c "$COMPETITION" -p "$DATA_DIR"
    
    echo ""
    echo "📦 Extracting files..."
    unzip -o "$COMPETITION".zip -d "$DATA_DIR"
    rm -f "$COMPETITION".zip
    
    echo ""
    echo "✅ Download complete!"
    echo ""
    echo "📋 Downloaded files:"
    ls -la "$DATA_DIR"/*.csv 2>/dev/null || ls -la "$DATA_DIR"/
    
else
    echo "⚠️  No data source found and Kaggle CLI not installed"
    echo ""
    echo "📋 Required files for this project:"
    echo "   - train.csv"
    echo "   - test.csv"
    echo "   - stores.csv"
    echo "   - oil.csv"
    echo "   - holidays_events.csv"
    echo ""
    echo "🔗 Dataset URL: https://www.kaggle.com/competitions/$COMPETITION/data"
    echo ""
    echo "You can either:"
    echo "   1. Download manually and place in Downloads folder"
    echo "   2. Install Kaggle CLI:"
    echo "      pip install kaggle"
    echo ""
    echo "   Then download your Kaggle API credentials:"
    echo "   - Go to https://www.kaggle.com/account"
    echo "   - Click 'Create New API Token'"
    echo "   - Save 'kaggle.json' to ~/.kaggle/kaggle.json"
    echo ""
    echo "After setup, run this script again:"
    echo "   bash download_data.sh"
fi

echo ""
echo "=========================================="
echo "Setup complete!"
echo "=========================================="
