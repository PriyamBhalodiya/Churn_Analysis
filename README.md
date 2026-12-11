# Customer Churn Prediction and Risk Segmentation

Predicts which telecom customers are likely to leave (churn) using three machine learning models, then groups customers into Low, Medium and High risk.

## What the project does
1. Loads the Telco Customer Churn dataset (7,043 customers, 21 columns)
2. Cleans the data: 11 rows with blank `TotalCharges` are removed (7,032 remain) and `customerID` is dropped
3. Encodes categorical columns and adds two features: `ChargesPerMonth` and `SeniorWithoutSupport`
4. Splits the data 80/20 (stratified) and scales the numeric columns
5. Trains Logistic Regression, Random Forest and Gradient Boosting
6. Compares the models and ranks the most important features
7. Splits the 1,407 test customers into risk groups using the Logistic Regression churn probability

About 26.6% of customers in the cleaned data churned (1,869 of 7,032).

## Results (test set, 1,407 customers)
| Model | Accuracy | Churn precision | Churn recall | Churn F1 |
|---|---|---|---|---|
| Logistic Regression | 0.802 | 0.65 | 0.56 | 0.60 |
| Random Forest | 0.794 | 0.64 | 0.51 | 0.57 |
| Gradient Boosting | 0.797 | 0.64 | 0.54 | 0.58 |

Logistic Regression scored best, but the three models are very close.

### Customer risk groups
| Risk level | Churn probability | Customers |
|---|---|---|
| High | above 0.70 | 115 |
| Medium | 0.40 to 0.70 | 319 |
| Low | 0.40 or below | 973 |

### Top features (Random Forest)
`TotalCharges`, `tenure`, `MonthlyCharges` and `ChargesPerMonth` rank highest, followed by electronic check payment, fiber optic internet and a two-year contract.

![Churn by contract type](charts/churn_by_contract_type.png)
![Model accuracy comparison](charts/model_accuracy_comparison.png)
![Customer risk segmentation](charts/customer_risk_segmentation.png)
![Feature importance](charts/feature_importance.png)

## Limitations
- 73.4% of test customers did not churn, so always predicting "no churn" would already score 73.4% accuracy. The models beat this by only about 6 percentage points.
- All models catch only about half of the customers who actually churn (recall 0.51 to 0.56).
- Models use default settings. No hyperparameter tuning was done.
- The risk thresholds (0.40 and 0.70) were chosen by hand.

## How to run
1. Download the dataset from [Kaggle: Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn).
2. Create a folder named `data` next to `analysis.ipynb` and put `WA_Fn-UseC_-Telco-Customer-Churn.csv` inside it.
3. Install the libraries: `pip install -r requirements.txt`
4. Run `jupyter notebook analysis.ipynb`

## Files
- `analysis.ipynb`: full code
- `charts/`: saved charts
- `reports/`: [project report (PDF)](reports/Project%20Report.pdf)
- `requirements.txt`: libraries needed
