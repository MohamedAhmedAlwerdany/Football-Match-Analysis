# Football Match Analysis Using Data Mining & Machine Learning

An exploratory analysis of international football match data using data visualization, classification, association rule mining, and clustering.

## Project Overview

This notebook explores historical international football matches and applies three data-mining / machine-learning techniques:

- **K-Nearest Neighbors (KNN):** classification of the `big_win` target.
- **Apriori:** discovery of frequent itemsets and association rules.
- **K-Means:** grouping matches using match scores and year.

The analysis also includes data inspection, preprocessing, outlier filtering, feature engineering, and visualizations.

## Dataset

- **Original records:** 13,912
- **Original columns:** 14
- **Rows removed by the notebook's IQR filter:** 406
- **Dataset file:** `data/football_cleaned.csv`

The notebook removes the columns `Winner`, `winner`, `date`, `city`, and `country`, then filters rows using the upper IQR limit for `total_goals`.

## Methods

### 1. Exploratory Data Analysis
The notebook inspects dataset structure, descriptive statistics, missing values, duplicates, unique values, score distributions, neutral venues, matches per decade, and numerical correlations.

### 2. Preprocessing & Feature Engineering
- Drops five columns not used in the subsequent analysis.
- Filters high `total_goals` values using the IQR upper bound.
- Creates `is_friendly`, `big_win`, and numeric `neutral` features.

### 3. KNN Classification
Uses `year`, `neutral`, `is_friendly`, and `home_score` to predict `big_win`. The data is split into training and test sets, and features are standardized.

**Recorded notebook result:** accuracy ≈ **77.79%**. The majority-class baseline is ≈ **78.20%**. Recall for class `1` (`big_win`) is **0.04**, so this experiment does not outperform the baseline and has difficulty identifying the positive class. This limitation is retained transparently rather than presenting the model as a strong predictor.

### 4. Apriori Association Rule Mining
Builds a transaction-style basket from match attributes, extracts frequent itemsets with minimum support `0.1`, and generates rules using minimum confidence `0.6`, retaining rules with lift greater than `1`.

The saved notebook output reports **22 frequent itemsets**.

### 5. K-Means Clustering
Uses `home_score`, `away_score`, and `year`, applies standardization, examines inertia across cluster counts, and fits a final model with **3 clusters**.

## Repository Structure

```text
Football-Match-Analysis/
├── data/
│   └── football_cleaned.csv
├── PraticalDataMining.ipynb
├── README.md
├── requirements.txt
└── .gitignore
```

## Technologies & Libraries

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Mlxtend
- Jupyter Notebook

## Getting Started

1. Clone this repository:

   ```bash
   git clone https://github.com/MohamedAhmedAlwerdany/Football-Match-Analysis.git
   cd Football-Match-Analysis
   ```

2. (Recommended) Create and activate a virtual environment:

   ```bash
   python -m venv .venv
   ```

   Windows:

   ```bash
   .venv\\Scripts\\activate
   ```

   macOS / Linux:

   ```bash
   source .venv/bin/activate
   ```

3. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

4. Launch Jupyter:

   ```bash
   jupyter notebook
   ```

5. Open `PraticalDataMining.ipynb` and run the cells from top to bottom.

## Notes

- Run the notebook from the repository root so the relative dataset path `data/football_cleaned.csv` resolves correctly.
- The notebook's recorded outputs are included as a reference; rerunning cells may produce slightly different results if library versions differ.
- This is an educational data-mining project. The recorded KNN evaluation indicates that further feature selection, class-imbalance handling, and model evaluation would be needed before using it as a predictive model.

## Author

**Mohamed Alwerdany**
