# House Price Prediction

A supervised machine learning project that predicts residential house sale prices using Python and scikit-learn. It walks through the full workflow: data cleaning, preprocessing, model training and tuning, evaluation, and comparison across four regression algorithms.

The data comes from the Kaggle [House Prices: Advanced Regression Techniques](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques) competition.

## Approach

**1. Preprocessing**
- Dropped features with a large share of missing values (`Alley`, `PoolQC`, `Fence`, `MiscFeature`).
- Converted categorical features to numeric values with label encoding, fitting each encoder on the combined train and test categories so the codes are consistent across both files.
- Filled remaining missing numeric values with each column's mean.
- Capped `SalePrice` outliers at $450,000, then applied a log transform (`log1p`) to reduce right skew.

**2. Modeling**

Data was split 80/20 into training and test sets (`random_state=42`). Four models were trained and compared:

| Model | Tuning |
|---|---|
| Linear Regression | None (baseline) |
| Ridge Regression | `GridSearchCV`, 5-fold CV over `alpha` (best: 10) |
| Lasso Regression | `GridSearchCV`, 5-fold CV over `alpha` (best: 0.1) |
| K-Nearest Neighbors | 5-fold CV over `k` from 2 to 6 (best: 2) |

**3. Evaluation**

Models were evaluated on the held-out test set using MAE, MSE, and RMSE, and compared with a bar chart. Ridge coefficients were plotted to inspect which features had the largest influence.

## Results

Test set performance (errors are on the log-transformed price scale, so lower is better):

| Model | MAE | MSE | RMSE |
|---|---|---|---|
| Linear Regression | 0.1065 | 0.0240 | 0.1548 |
| Ridge Regression | 0.1056 | 0.0240 | 0.1549 |
| Lasso Regression | 0.1204 | 0.0325 | 0.1802 |
| KNN | 0.1641 | 0.0540 | 0.2323 |

**Takeaways**
- Linear and Ridge Regression performed essentially the same, and both clearly outperformed Lasso and KNN.
- Ridge was used to generate the final predictions in `submission.csv`.
- KNN performed worst, likely because distance-based methods struggle with many unscaled features of mixed types.

## Tech Stack

Python, pandas, NumPy, scikit-learn, matplotlib, Jupyter Notebook

## Project Structure

```
House-Price-Prediction/
├── house_price_prediction.ipynb   # Full analysis and modeling
├── train.csv                      # Training data (Kaggle)
├── test.csv                       # Test data (Kaggle)
└── README.md
```

Running the notebook also produces a `submission.csv` file containing predicted sale prices for `test.csv`.

## How to Run

1. Clone the repository:
   ```bash
   git clone https://github.com/Isack-M/House-Price-Prediction.git
   cd House-Price-Prediction
   ```
2. Install the dependencies:
   ```bash
   pip install pandas numpy scikit-learn matplotlib jupyter
   ```
3. Launch Jupyter and open the notebook:
   ```bash
   jupyter notebook house_price_prediction.ipynb
   ```
4. Run all cells from top to bottom.

## Possible Improvements

- Use one-hot or ordinal encoding instead of label encoding, since label encoding implies an order between categories that may not exist.
- Scale features before training KNN, Ridge, and Lasso.
- Engineer new features (for example, total square footage or house age).
- Try tree-based models such as Random Forest or Gradient Boosting.

## Author

Isack Mayorga: [GitHub](https://github.com/Isack-M)
