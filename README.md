<div align="center">

# Customer Churn Scorer

A logistic regression that scores customer churn, with a Streamlit app that shows one customer at a time, the features behind each prediction, and what the model gets wrong.

![Python 3](https://img.shields.io/badge/Python-3-3776AB?logo=python&logoColor=white&style=flat-square)
![pandas](https://img.shields.io/badge/pandas-2.0%2B-150458?logo=pandas&logoColor=white&style=flat-square)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4%2B-F7931E?logo=scikitlearn&logoColor=white&style=flat-square)
![Streamlit](https://img.shields.io/badge/Streamlit-1.40%2B-FF4B4B?logo=streamlit&logoColor=white&style=flat-square)
![plotly](https://img.shields.io/badge/plotly-5.20%2B-3F4F75?logo=plotly&logoColor=white&style=flat-square)

</div>

![The app scoring a customer who churned](screenshot-customer.png)

## What this is

The repo started as one console script that trains a logistic regression on `churn-bigml-80.csv` and prints an accuracy score. `app.py` turns the same model into something you can look at:

- pick any of the 667 customers in the held-out file, or upload your own CSV with the same columns
- see the churn probability for that customer, and the eight features that moved it most, with the actual values
- drag the decision threshold and watch the confusion matrix, precision and recall move with it
- read the ROC curve, the AUC, and the strongest coefficients of the fitted model

## The numbers

Everything below is measured on `churn-bigml-20.csv`, the 667 customers the model never saw in training. Churn is 14.2% of that file.

| Metric | Value |
|---|---|
| AUC | 0.818 |
| Accuracy at threshold 0.50 | 78.0% |
| Churners caught (recall) | 76.8% (73 of 95) |
| Precision when flagged | 36.9% |
| Confusion at 0.50 | 447 correctly left alone, 125 false alarms, 73 caught, 22 missed |

Read the accuracy line carefully: **78.0% is below the 85.8% you get by answering "stayed" for every customer.** That is what the balanced class weights do. They buy recall on the 95 customers who actually left, at the cost of a headline accuracy that looks worse than doing nothing. If you only care about raw accuracy, this model is the wrong choice and the app says so.

The threshold is a business decision, not a fixed number. At 0.30 the same model catches 84 of 95 churners with 256 false alarms; at 0.50 it catches 73 with 125. The app's slider draws both curves so the trade is visible before you pick.

![The confusion matrix at 0.50 and the precision/recall trade-off as the threshold moves](screenshot-threshold.png)

## What pushed a prediction

For a single customer the app shows each feature's contribution to the log-odds: the model coefficient multiplied by the feature's standardised value. The bars sum with the model's intercept to that customer's log-odds of churning, so nothing is hidden in a black box. A customer in Mississippi with an international plan and 236 day minutes gets 98.6%, and the chart shows that the plan, the state and the minutes are what did it.

## The model itself

The app also shows what the fitted model looks like: the ROC curve against a coin toss, and the twelve strongest coefficients out of the 71 encoded features.

![ROC curve and the strongest coefficients](screenshot-model.png)

## The data

`churn-bigml-80.csv` holds 2,666 customers and `churn-bigml-20.csv` holds 667. Both have the same 20 columns: state, account length, area code, international and voice mail plans, number of voicemail messages, day / evening / night / international minutes, calls and charges, customer service calls, and the churn label. There are no missing values and no dates.

Two things worth knowing before reading anything into the model:

- There is **no customer ID column**. The app identifies a customer by its row number in the file.
- The four charge columns are exactly minutes × 0.17, so they carry no information the minutes do not. Dropping all four moves the AUC from 0.8184 to 0.8183. They are kept because the dataset ships them, not because they help.

## Run it

```bash
pip install -r requirements.txt
streamlit run app.py     # then open http://localhost:8501
```

The app trains the model on the 80% file when it starts, which takes about a second. Nothing is downloaded and no API key is needed.

## Files

- `app.py` the Streamlit app: training, scoring, the customer view, the threshold controls
- `03_logistic_regression_churn.py` the original console script, kept for reference
- `churn-bigml-80.csv`, `churn-bigml-20.csv` the dataset, split 80/20 as shipped
- `requirements.txt` dependencies

## What changed from the original script

The original encodes `State` with `pd.get_dummies(..., drop_first=True)` on each file separately and then aligns the two with an inner join, so a state present in one file and not the other silently disappears from both, and the reference state can differ between the files. It also plots with `plt.show()`, so no figure survives the run.

`app.py` fits one pipeline on the training file only, with a fixed one-hot encoding for the state and the two plan columns and a scaler for the numeric ones, so the held-out file is transformed exactly like the training data. That is the whole difference: the same logistic regression, encoded once instead of twice. On the same held-out file the original reports AUC 0.802 with 68 encoded columns; the app reports 0.818 with 71.
