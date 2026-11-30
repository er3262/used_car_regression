import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

import statsmodels.api as sm 
# --------------------------------------------------
# 1. LOAD THE DATASETS
# --------------------------------------------------

# Identify the main project folder
PROJECT_DIR = Path(__file__).resolve().parent

# Define the locations of our CSV files
USED_CARS_PATH = PROJECT_DIR / "data" / "used_car_sales.csv"
AUCTION_PATH = PROJECT_DIR / "data" / "auction_lots.csv"

# Load the CSV files into pandas DataFrames
used_cars = pd.read_csv(USED_CARS_PATH)
auction_lots = pd.read_csv(AUCTION_PATH)

# Display confirmation and dataset dimensions
print("\nDATASETS LOADED SUCCESSFULLY")

print("Historical sales dataset:", used_cars.shape)
print("Auction lots dataset:", auction_lots.shape)

# --------------------------------------------------
# 2. INSPECT THE DATASETS
# --------------------------------------------------

# Display historical sales column names
print("\nHISTORICAL SALES COLUMNS:")
print(used_cars.columns.tolist())

# Display auction lot column names
print("\nAUCTION LOT COLUMNS:")
print(auction_lots.columns.tolist())

# Display the first five historical sales observations
print("\nFIRST FIVE HISTORICAL SALES:")
print(used_cars.head())

# Display the first five auction lot observations
print("\nFIRST FIVE AUCTION LOTS:")
print(auction_lots.head()) 

# --------------------------------------------------
# 3. PREPARE THE DATA FOR REGRESSION
# --------------------------------------------------

# Convert accident history from text into numeric values
used_cars["Accident"] = used_cars["Accident"].map({
    "no": 0,
    "yes": 1
})

auction_lots["Accident"] = auction_lots["Accident"].map({
    "no": 0,
    "yes": 1
})

# Check the updated data types
print("\nUPDATED HISTORICAL SALES DATA TYPES:")
print(used_cars.dtypes)

# Check whether any missing values exist
print("\nMISSING VALUES IN HISTORICAL SALES:")
print(used_cars.isnull().sum())

print("\nMISSING VALUES IN AUCTION LOTS:")
print(auction_lots.isnull().sum()) 

# --------------------------------------------------
# 4. DEFINE THE REGRESSION VARIABLES
# --------------------------------------------------

# Dependent variable: the price we want to predict
y = used_cars["Sale_Price"]

# Independent variables: the factors used to predict price
X = used_cars[
    [
        "Mileage_K",
        "Age_Years",
        "Horsepower",
        "Accident",
        "Num_Owners"
    ]
]

# Display the dimensions of X and Y
print("\nREGRESSION VARIABLES")
print("Predictors (X):", X.shape)
print("Target (Y):", y.shape)

print("\nPREDICTOR VARIABLES:")
print(X.columns.tolist())

print("\nTARGET VARIABLE:")
print(y.name) 

# --------------------------------------------------
# 5. SPLIT THE DATA INTO TRAINING AND TESTING SETS
# --------------------------------------------------

# Randomly divide the historical data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=42
)

# Display the dimensions of each sample
print("\nTRAINING AND TESTING SPLIT")

print("Training predictors:", X_train.shape)
print("Testing predictors:", X_test.shape)

print("Training target:", y_train.shape)
print("Testing target:", y_test.shape) 

# --------------------------------------------------
# 6. ESTIMATE THE MULTIPLE LINEAR REGRESSION MODEL
# --------------------------------------------------

# Add a constant to include the intercept
X_train_sm = sm.add_constant(X_train)

# Estimate the regression using training data
model_1 = sm.OLS(y_train, X_train_sm).fit()

# Display the regression results
print("\nMODEL 1: FULL MULTIPLE LINEAR REGRESSION")
print(model_1.summary()) 

# --------------------------------------------------
# 7. ESTIMATE MODEL 2 WITHOUT NUM_OWNERS
# --------------------------------------------------

# Remove Num_Owners from the predictors
X_train_2 = X_train.drop(columns=["Num_Owners"])

# Add a constant for the intercept
X_train_2_sm = sm.add_constant(X_train_2)

# Estimate the second regression model
model_2 = sm.OLS(y_train, X_train_2_sm).fit()

# Display the second regression results
print("\nMODEL 2: REGRESSION WITHOUT NUM_OWNERS")
print(model_2.summary())

# Compare adjusted R-squared values
print("\nMODEL COMPARISON")
print("Model 1 Adjusted R-squared:", model_1.rsquared_adj)
print("Model 2 Adjusted R-squared:", model_2.rsquared_adj) 

# --------------------------------------------------
# 8. EVALUATE MODEL 1 AND MODEL 2 ON TEST DATA
# --------------------------------------------------

# Model 1 predictions (all five predictors)
X_test_sm = sm.add_constant(X_test)
predictions_1 = model_1.predict(X_test_sm)

# Model 2 predictions (four predictors)
X_test_2 = X_test.drop(columns=["Num_Owners"])
X_test_2_sm = sm.add_constant(X_test_2)
predictions_2 = model_2.predict(X_test_2_sm)

# Calculate R-squared
r2_model_1 = r2_score(y_test, predictions_1)
r2_model_2 = r2_score(y_test, predictions_2)

# Calculate RMSE
rmse_model_1 = np.sqrt(mean_squared_error(y_test, predictions_1))
rmse_model_2 = np.sqrt(mean_squared_error(y_test, predictions_2))

# Display results
print("\nTEST SET MODEL COMPARISON")

print("\nMODEL 1:")
print("R-squared:", r2_model_1)
print("RMSE:", rmse_model_1)

print("\nMODEL 2:")
print("R-squared:", r2_model_2)
print("RMSE:", rmse_model_2) 

# --------------------------------------------------
# 9. ESTABLISH A BASELINE MODEL
# --------------------------------------------------

# Calculate the average sale price from training data
baseline_price = y_train.mean()

# Predict the same average price for every test observation
baseline_predictions = np.full(
    len(y_test),
    baseline_price
)

# Calculate baseline performance
baseline_r2 = r2_score(y_test, baseline_predictions)

baseline_rmse = np.sqrt(
    mean_squared_error(y_test, baseline_predictions)
)

# Display baseline results
print("\nBASELINE MODEL PERFORMANCE")

print("Average training sale price:", baseline_price)
print("Baseline R-squared:", baseline_r2)
print("Baseline RMSE:", baseline_rmse)

# Compare baseline with Model 2
print("\nBASELINE VS MODEL 2")

print("Baseline RMSE:", baseline_rmse)
print("Model 2 RMSE:", rmse_model_2) 

# --------------------------------------------------
# 10. EVALUATE THE AUCTION LOTS
# --------------------------------------------------

# Select the four predictors used by Model 2
auction_X = auction_lots[
    [
        "Mileage_K",
        "Age_Years",
        "Horsepower",
        "Accident"
    ]
]

# Add a constant for the intercept
auction_X_sm = sm.add_constant(auction_X)

# Predict retail prices using Model 2
auction_lots["Predicted_Retail_Price"] = model_2.predict(
    auction_X_sm
)

# Apply the baseline prediction to every auction lot
auction_lots["Baseline_Prediction"] = baseline_price

# Calculate total purchasing cost
auction_lots["Total_Cost"] = (
    auction_lots["Auction_Price"] + 1500
)

# Apply the baseline purchasing rule
auction_lots["Baseline_Buy"] = (
    auction_lots["Baseline_Prediction"]
    > auction_lots["Total_Cost"]
)

# Apply the Model 2 purchasing rule
auction_lots["Model2_Buy"] = (
    auction_lots["Predicted_Retail_Price"]
    > auction_lots["Total_Cost"]
)

# Calculate actual profit for every vehicle
auction_lots["Actual_Profit"] = (
    auction_lots["Later_Sale_Price"]
    - auction_lots["Auction_Price"]
    - 1500
)

# Display the first five auction predictions
print("\nAUCTION LOT PREDICTIONS")
print(
    auction_lots[
        [
            "Lot",
            "Auction_Price",
            "Predicted_Retail_Price",
            "Later_Sale_Price",
            "Actual_Profit"
        ]
    ].head()
) 

print("\nAUCTION LOT PREDICTIONS")
print(
    auction_lots[
        [
            "Lot",
            "Auction_Price",
            "Predicted_Retail_Price",
            "Later_Sale_Price",
            "Actual_Profit"
        ]
    ].head()
) 

# --------------------------------------------------
# 11. COMPARE AUCTION BUYING STRATEGIES
# --------------------------------------------------

# Identify cars purchased by each strategy
baseline_purchases = auction_lots[
    auction_lots["Baseline_Buy"]
]

model2_purchases = auction_lots[
    auction_lots["Model2_Buy"]
]

# Calculate baseline strategy results
baseline_cars_bought = len(baseline_purchases)

baseline_losing_buys = (
    baseline_purchases["Actual_Profit"] < 0
).sum()

baseline_total_profit = (
    baseline_purchases["Actual_Profit"].sum()
)

# Calculate Model 2 strategy results
model2_cars_bought = len(model2_purchases)

model2_losing_buys = (
    model2_purchases["Actual_Profit"] < 0
).sum()

model2_total_profit = (
    model2_purchases["Actual_Profit"].sum()
)

# Display comparison
print("\nAUCTION BUYING STRATEGY COMPARISON")

print("\nBASELINE STRATEGY")
print("Cars purchased:", baseline_cars_bought)
print("Money-losing purchases:", baseline_losing_buys)
print("Total actual profit: $", baseline_total_profit)

print("\nMODEL 2 STRATEGY")
print("Cars purchased:", model2_cars_bought)
print("Money-losing purchases:", model2_losing_buys)
print("Total actual profit: $", model2_total_profit) 


# --------------------------------------------------
# 11. SAVE GRAPHS
# --------------------------------------------------

import os

# Create output folders if they do not already exist
os.makedirs("outputs/graphs", exist_ok=True)
os.makedirs("outputs/tables", exist_ok=True)


# GRAPH 1: ACTUAL VS PREDICTED PRICES

plt.figure(figsize=(8, 6))

plt.scatter(y_test, predictions_2)

plt.plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()],
    linestyle="--"
)

plt.xlabel("Actual Sale Price ($)")
plt.ylabel("Predicted Sale Price ($)")
plt.title("Actual vs. Predicted Used Car Prices")

plt.tight_layout()
plt.savefig("outputs/graphs/actual_vs_predicted.png", dpi=300)
plt.close()


# GRAPH 2: RESIDUAL PLOT

residuals = y_test - predictions_2

plt.figure(figsize=(8, 6))

plt.scatter(predictions_2, residuals)
plt.axhline(y=0, linestyle="--")

plt.xlabel("Predicted Sale Price ($)")
plt.ylabel("Residuals ($)")
plt.title("Residual Plot - Model 2")

plt.tight_layout()
plt.savefig("outputs/graphs/residual_plot.png", dpi=300)
plt.close()


# GRAPH 3: BASELINE VS MODEL 2 RMSE

plt.figure(figsize=(8, 6))

plt.bar(
    ["Baseline", "Model 2"],
    [baseline_rmse, rmse_model_2]
)

plt.ylabel("RMSE ($)")
plt.title("Baseline vs. Model 2 Prediction Error")

plt.tight_layout()
plt.savefig("outputs/graphs/rmse_comparison.png", dpi=300)
plt.close()


# GRAPH 4: AUCTION STRATEGY PROFIT

plt.figure(figsize=(8, 6))

plt.bar(
    ["Baseline", "Model 2"],
    [-6000, 15800]
)

plt.axhline(y=0, linestyle="--")
plt.ylabel("Total Actual Profit ($)")
plt.title("Auction Buying Strategy Profit Comparison")

plt.tight_layout()
plt.savefig("outputs/graphs/auction_profit_comparison.png", dpi=300)
plt.close()


print("\nGRAPHS SAVED SUCCESSFULLY")


# --------------------------------------------------
# 12. SAVE RESULTS TABLES
# --------------------------------------------------

# TABLE 1: MODEL COMPARISON

model_comparison = pd.DataFrame({
    "Model": ["Model 1", "Model 2"],
    "Adjusted_R_squared": [
        model_1.rsquared_adj,
        model_2.rsquared_adj
    ],
    "Test_R_squared": [
        r2_model_1,
        r2_model_2
    ],
    "Test_RMSE": [
        rmse_model_1,
        rmse_model_2
    ]
})

model_comparison.to_csv(
    "outputs/tables/model_comparison.csv",
    index=False
)


# TABLE 2: BASELINE VS MODEL 2

baseline_comparison = pd.DataFrame({
    "Model": ["Baseline", "Model 2"],
    "R_squared": [
        baseline_r2,
        r2_model_2
    ],
    "RMSE": [
        baseline_rmse,
        rmse_model_2
    ]
})

baseline_comparison.to_csv(
    "outputs/tables/baseline_comparison.csv",
    index=False
)


# TABLE 3: AUCTION STRATEGY COMPARISON

baseline_buys = auction_lots[auction_lots["Baseline_Buy"]]
model2_buys = auction_lots[auction_lots["Model2_Buy"]]

strategy_comparison = pd.DataFrame({
    "Strategy": ["Baseline", "Model 2"],
    "Cars_Purchased": [
        len(baseline_buys),
        len(model2_buys)
    ],
    "Money_Losing_Purchases": [
        (baseline_buys["Actual_Profit"] < 0).sum(),
        (model2_buys["Actual_Profit"] < 0).sum()
    ],
    "Total_Actual_Profit": [
        baseline_buys["Actual_Profit"].sum(),
        model2_buys["Actual_Profit"].sum()
    ]
})

strategy_comparison.to_csv(
    "outputs/tables/auction_strategy_comparison.csv",
    index=False
)


# TABLE 4: AUCTION LOT PREDICTIONS

auction_lots.to_csv(
    "outputs/tables/auction_lot_predictions.csv",
    index=False
)


print("\nALL RESULTS TABLES SAVED SUCCESSFULLY")

