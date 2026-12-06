# Food Delivery Time Prediction with Machine Learning

An end-to-end regression pipeline that predicts how long a food delivery will take, based on distance, preparation time, courier experience, traffic, weather, time of day and vehicle type.

Delivery apps often show customers an average time that ignores real conditions. A more accurate estimate improves customer satisfaction and takes pressure off couriers.

![Feature importance and residuals](images/feature_importance_residuals.png)

## Approach

1. **EDA & cleaning:** outlier and correlation checks, median/mode imputation for the 3% missing values, ID column removed.
2. **Preprocessing comparison:** ordinal vs. one-hot encoded traffic level, with and without feature scaling.
3. **Models:** Linear Regression, Decision Tree and Random Forest in scikit-learn `Pipeline`s with a `ColumnTransformer`.
4. **Tuning:** `GridSearchCV` with 5-fold cross-validation for the tree-based models.
5. **Evaluation:** MAE, RMSE and R² on a held-out 20% test set, feature importance and residual analysis.

## Results (test set)

| Model | MAE (min) | RMSE (min) | R² |
|---|---|---|---|
| **Linear Regression** | **5.90** | **8.82** | **0.826** |
| Random Forest (tuned) | 6.78 | 9.86 | 0.783 |
| Decision Tree (tuned) | 8.76 | 11.85 | 0.687 |

- The simple **Linear Regression performed best**, which suggests that delivery time depends on the features in a largely linear way.
- **Distance** is by far the most important feature, followed by **preparation time**.
- Delivery times rise with **traffic level** and are longest in **snowy weather**; **vehicle type** makes little difference.
- Linear Regression is easy to explain (minutes added per km or per traffic level) and light enough to run in real time in an app.

## Data

[Food Delivery Time Prediction](https://www.kaggle.com/datasets/denkuznetz/food-delivery-time-prediction) by D. Kuznetsov on Kaggle (CC0: Public Domain). 1,000 orders, 7 features. The notebook downloads it automatically with `kagglehub` (a Kaggle API token is required).

## How to run

```bash
pip install -r requirements.txt
jupyter notebook food_delivery_time_prediction.ipynb
```

The notebook was originally run in Google Colab and also works there.

## Tools

Python, pandas, NumPy, scikit-learn, Matplotlib, seaborn
