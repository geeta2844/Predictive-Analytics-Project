# Predictive Analytics Using Historical Data

## Project Overview

This project focuses on predicting house prices using historical housing data and Machine Learning techniques. The objective is to build a predictive model that can estimate house prices based on property features such as area, number of bedrooms, bathrooms, floors, location, condition, garage availability, and year built.

This project was developed as part of a Data Analytics Internship.

---

## Objective

- Clean and preprocess historical data
- Build a predictive model using Linear Regression
- Forecast house prices
- Evaluate model performance
- Visualize prediction results

---

## Dataset Information

The dataset contains the following attributes:

| Column | Description |
|----------|------------|
| Id | Unique Property ID |
| Area | Area of House |
| Bedrooms | Number of Bedrooms |
| Bathrooms | Number of Bathrooms |
| Floors | Number of Floors |
| YearBuilt | Construction Year |
| Location | Property Location |
| Condition | House Condition |
| Garage | Garage Availability |
| Price | House Price (Target Variable) |

---

## Technologies Used

- Python
- Pandas
- Scikit-Learn
- Matplotlib
- VS Code

---

## Project Workflow

### 1. Data Loading
Loaded the historical house price dataset using Pandas.

### 2. Data Preprocessing
- Checked for missing values
- Encoded categorical variables:
  - Location
  - Condition
  - Garage

### 3. Feature Selection
Selected relevant property features for prediction.

### 4. Model Building
Used Linear Regression to train the predictive model.

### 5. Prediction
Generated house price predictions on unseen test data.

### 6. Model Evaluation
Evaluated model performance using:

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- R² Score

### 7. Visualization
Created visualizations to compare actual and predicted prices.

---

## Model Performance

| Metric | Value |
|----------|---------|
| MAE | 244420.00 |
| RMSE | 280587.64 |
| R² Score | -0.0120 |

---

## Generated Outputs

- Predicted_Prices.csv
- Actual vs Predicted Price Visualization
- Prediction Scatter Plot
- Feature Importance Chart

---

## Screenshots

### Actual vs Predicted Prices

![Actual vs Predicted](screenshots/actual_vs_predicted.png)

### Prediction Scatter Plot

![Prediction Scatter](screenshots/prediction_scatter.png)

### Feature Importance

![Feature Importance](screenshots/feature_importance.png)

---

## How to Run

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the project:

```bash
python house_price_prediction.py
```