# Flight Price Prediction (Kaggle Dataset)

This repository contains a comprehensively structured and well-documented Jupyter Notebook for solving the Flight Price Prediction problem originally hosted on Kaggle.

The process detailed in the notebook encompasses everything from initial data exploration and preprocessing to training various regression models and compiling final predictions.

## Project Overview

The objective is to accurately predict flight ticket prices based on numerous determining features, such as:
- Airline
- Flight Duration
- Journey Class
- Number of stops
- Airport codes and times

## Notebook Structure

The notebook is structurally organized into logical sections for readability and maintainability:

1. **Introduction and Setup**: Imports essential libraries (`numpy`, `pandas`) and sets the groundwork.
2. **Data Loading**: Reads raw training and test data segments into dataframes.
3. **Exploratory Data Analysis (EDA)**: Understands feature distributions, missing value counts, underlying statistical patterns, and identifies out-of-bounds metrics.
   - **Handling Missing Values & Outliers**: Discusses filling numerical/categorical variables and identifying numerical outliers using IQR method.
4. **Data Preprocessing**: Implements a scikit-learn pipeline leveraging `SimpleImputer` and `OneHotEncoder` for categoricals, and `StandardScaler` for numerical metrics. Sets up robust target mapping.
5. **Model Building and Evaluation**: Leverages a diverse suite of regression algorithms with performance measured essentially on $R^2$ and $RMSE$:
   - Linear Regression
   - Ridge & Lasso Regressions 
   - Decision Tree Regressor
   - Random Forest Regressor (with `GridSearchCV` optimization)
   - Gradient Boosting Regressor (with `GridSearchCV` optimization)
   - Support Vector Regressor (SVR)
6. **Visualizations**: Explores data correlations via detailed visual elements leveraging seaborn (`sns.scatterplot`, `boxplot`). Analyzes ticket pricing dynamics visually against flight duration, classes, stops, and airline providers.
7. **Final Predictions and Submissions**: Selects optimal models based on RMSE parameters (usually Random Forest or Gradient Boosting variants), fits on the raw test set sequentially applying preprocessing transformations, and generates structured submittable CSV metrics.

## Requirements

To run this notebook smoothly on local instances or environments:
```bash
pip install numpy pandas scikit-learn matplotlib seaborn
```

If utilizing Kaggle's environment, standard python docker images pre-install these functionalities. 
If running locally, place `train.csv` and `test.csv` in your corresponding directory and update pandas readable paths.

## Insights and Takeaways
- Extensive exploratory analysis is paramount. Imbalances in flight duration distribution across varied classes influence eventual price targets vastly.
- Non-linear ensemble methods like Gradient Boosting and Random Forests dramatically outperformed generalized linear and deterministic architectures (Ridge, Lasso) in this tabular layout.
