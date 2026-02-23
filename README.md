# Titanic EDA

This repository contains a Python script `titanic_eda.py` that performs data cleaning and exploratory data analysis (EDA) on the Titanic dataset (e.g., `train.csv` from Kaggle).

## Setup

Install dependencies (preferably in a virtual environment):

```bash
pip install -r requirements.txt
```

## Usage

```bash
python titanic_eda.py --input path/to/train.csv --outdir eda_output
```

This will:
- Print overview information to the console
- Save several plots to the `eda_output` folder
- Save a cleaned CSV `titanic_cleaned.csv` in the output folder

Visualizations include missing-value plots, survival distributions, correlation heatmap, and more.

Feel free to modify the script to add/remove plots or adjust feature engineering steps.
