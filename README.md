# Used Car Price Prediction & Auction Buying Strategy

## Project Overview

This project uses multiple linear regression to predict used car resale prices and evaluate data-driven purchasing decisions at vehicle auctions.

Using historical used car sales data, I developed and compared two regression models to estimate vehicle prices based on mileage, vehicle age, horsepower, and accident history. The selected model was then applied to 40 auction lots to determine which vehicles should be purchased under a defined buying strategy.

The goal was to evaluate whether regression-based price predictions could improve purchasing decisions and generate higher actual profits compared with a baseline strategy.

## Project Objectives

- Develop a multiple linear regression model to predict used car sale prices.
- Identify the relationship between vehicle characteristics and resale prices.
- Compare two regression models using adjusted R-squared, test-set R-squared, and RMSE.
- Evaluate model performance against a baseline prediction.
- Apply the selected model to 40 auction lots.
- Compare purchasing strategies using actual vehicle resale outcomes and realized profit.

## Dataset

The analysis uses two datasets:

**1. Historical Used Car Sales**
- 240 observations
- 6 variables
- Used to train and test the regression models.

**2. Auction Lots**
- 40 observations
- 8 variables
- Used to evaluate purchasing decisions and actual profitability.

### Variables

| Variable | Description |
|---|---|
| Sale_Price | Historical vehicle sale price |
| Mileage_K | Vehicle mileage in thousands |
| Age_Years | Vehicle age in years |
| Horsepower | Engine horsepower |
| Accident | Whether the vehicle has an accident history |
| Num_Owners | Number of previous owners |
| Auction_Price | Auction purchase price |
| Later_Sale_Price | Actual subsequent resale price |

## Methodology

### 1. Data Preparation

- Loaded both datasets using pandas.
- Examined dataset dimensions, column names, and missing values.
- Converted accident history into a numerical binary variable (0 = No, 1 = Yes).
- Defined sale price as the dependent variable and vehicle characteristics as independent variables.

### 2. Training and Testing

The historical dataset was divided into:
- 70% training data (168 observations)
- 30% testing data (72 observations)

The split used `random_state=42` to ensure reproducibility.

### 3. Regression Models

**Model 1: Full Multiple Linear Regression**

Included five predictors:
- Mileage
- Age
- Horsepower
- Accident history
- Number of previous owners

**Model 2: Reduced Multiple Linear Regression**

Removed `Num_Owners` because its coefficient was not statistically significant in Model 1 (p-value = 0.865).

Model 2 retained four predictors and achieved a slightly higher adjusted R-squared.

### 4. Model Evaluation

Models were evaluated using:
- Adjusted R-squared
- Test-set R-squared
- Root Mean Squared Error (RMSE)

The baseline model predicted every test observation using the average sale price from the training dataset.

### 5. Auction Buying Strategy

The selected regression model was applied to 40 auction vehicles.

The purchasing rule was:

**Buy a vehicle when:**

Predicted Retail Price > Auction Price + $1,500

The $1,500 represents the additional cost associated with each vehicle.

Actual profit was calculated as:

Actual Profit = Later Sale Price - Auction Price - $1,500

The regression-based purchasing strategy was compared against a baseline strategy using the average historical training sale price.

## Results

### Model Comparison

| Metric | Model 1 | Model 2 |
|---|---:|---:|
| Adjusted R-squared | 0.8691 | 0.8698 |
| Test R-squared | 0.8210 | 0.8227 |
| Test RMSE | $2,728.77 | $2,716.14 |

Model 2 performed slightly better across all three evaluation metrics. Removing the number of previous owners improved adjusted R-squared and reduced test-set prediction error.

### Baseline vs. Model 2

| Metric | Baseline | Model 2 |
|---|---:|---:|
| Test R-squared | -0.0137 | 0.8227 |
| Test RMSE | $6,494.15 | $2,716.14 |

Model 2 substantially outperformed the baseline, reducing RMSE by approximately 58.2%.

### Auction Buying Strategy Comparison

| Metric | Baseline | Model 2 |
|---|---:|---:|
| Cars Purchased | 14 | 17 |
| Money-Losing Purchases | 10 | 6 |
| Total Actual Profit | -$6,000 | $15,800 |

The regression-based strategy generated $21,800 more in actual profit than the baseline strategy.

Model 2 also purchased more vehicles while making fewer money-losing purchases.

## Visualizations

The following visualizations illustrate the regression model's predictive performance and the financial outcomes of the auction buying strategies.

### 1. Actual vs. Predicted Prices

Compares actual vehicle sale prices against the prices predicted by Model 2.

![Actual vs. Predicted Prices](outputs/graphs/actual_vs_predicted.png)

### 2. Residual Plot

Examines the differences between actual and predicted prices to evaluate the model's prediction errors.

![Residual Plot](outputs/graphs/residual_plot.png)

### 3. Baseline vs. Model 2 RMSE

Compares the prediction errors of the baseline approach and the reduced regression model.

![RMSE Comparison](outputs/graphs/rmse_comparison.png)

### 4. Auction Strategy Profit Comparison

Compares the actual profit generated by the baseline and regression-based purchasing strategies.

![Auction Profit Comparison](outputs/graphs/auction_profit_comparison.png)


## Tools and Technologies

- Python
- pandas
- NumPy
- Matplotlib
- Seaborn
- scikit-learn
- statsmodels
- Git and GitHub

## Conclusion

The analysis demonstrates how multiple linear regression can support used car valuation and auction purchasing decisions.

Model 2 achieved better predictive performance than both Model 1 and the baseline approach. More importantly, when applied to auction purchasing decisions, the regression-based strategy generated $15,800 in actual profit compared with a $6,000 loss under the baseline strategy.

These results suggest that data-driven price predictions can improve vehicle selection and purchasing decisions. However, the findings are based on the available sample of 240 historical sales and 40 auction lots, and performance may differ with larger or different datasets.