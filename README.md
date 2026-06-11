# Customer Service Escalation Risk Analytics

Customer service escalations are costly because they take extra time, involve more staff, and can create reputational or legal risk. This project uses historical customer service data to understand which signals are linked to escalation risk and to build a model that can help flag cases needing earlier attention.

The focus is on four escalation levels:

* No escalation
* Minor escalation
* Serious escalation
* Legal escalation

Rather than treating this as a pure prediction exercise, the workflow also looks at why certain cases are more likely to escalate. The notebook combines data cleaning, preprocessing comparison, supervised classification, explainability, and clustering to build both a predictive and interpretive view of escalation behaviour.

## Problem

The main question is:

> Can customer service interaction data help identify early warning signs of serious or legal escalation?

In a real service environment, this kind of model would not replace human judgement. Its value is in giving teams an extra signal: which cases look operationally pressured, emotionally negative, or repeatedly unresolved enough to deserve closer review.

## Dataset Context

The dataset contains historical customer service interaction records. Each row represents one service case, with information about the customer, account, interaction channel, issue type, operational process, behavioural signals, and escalation outcome.

The variables include areas such as:

* customer and account profile, including age, tenure, loyalty status, segment, and region
* service process indicators, including channel, issue category, wait time, transfers, and SLA breaches
* behavioural signals, including sentiment score, response delay, and previous interactions
* commercial attributes, including monthly fee and subscription value
* the target variable, `escalation_level`

The raw dataset had 12,362 records and 41 columns. After removing 122 exact duplicate rows, the cleaned dataset contained 12,240 records.

The target was imbalanced. Most cases had no escalation or minor escalation, while legal escalation was rare.

| Escalation level   | Cases | Share |
| ------------------ | ----: | ----: |
| No escalation      | 5,990 | 48.9% |
| Minor escalation   | 3,723 | 30.4% |
| Serious escalation | 2,044 | 16.7% |
| Legal escalation   |   483 |  3.9% |

Because of this imbalance, accuracy alone is not enough. A model could look good overall while still missing the rare but important legal escalation cases. For that reason, the evaluation uses macro F1-score alongside accuracy and weighted F1-score.

## Method

The workflow starts with data inspection: dataset size, data types, duplicate rows, target distribution, missing values, and numerical ranges. Exact duplicates are removed before the main analysis so repeated records do not distort the class distribution or model training.

The cleaning stage standardises inconsistent category labels, converts text-based numeric fields, checks invalid values, and handles implausible age values. After cleaning, the dataset structure is checked again to make sure the changes are reflected properly.

Exploratory analysis is then used to understand the data before modelling. Selected numerical distributions show which variables are long-tailed. Boxplots compare key numeric features across escalation levels. Correlation checks help identify strong relationships between predictors and flag variables that may be too close to the outcome.

A separate feature suitability review is included because not every available variable is safe to use for prediction. Two variables, `post_interaction_quality_score` and `risk_indicator`, were treated as near-outcome variables. When they were included in the model, performance became almost perfect, which suggested leakage risk. They were removed from the main modelling workflow to avoid overstating predictive performance.

Before comparing final models, several preprocessing setups were tested using the same fixed Random Forest baseline. This kept the comparison focused on preprocessing decisions rather than model choice. The selected setup used:

* median imputation for numeric missing values
* `Unknown` category handling for missing categorical values
* capped numeric tails for long-tailed variables
* one-hot encoding for nominal categorical variables
* ordinal encoding for naturally ordered categories
* scaling for distance-based methods

The supervised modelling stage compared:

* Decision Tree
* Random Forest
* XGBoost
* K-Nearest Neighbours

Each model was tuned and evaluated on the same train-test split. XGBoost gave the strongest overall result.

The notebook also includes clustering as a descriptive check. K-Means and hierarchical clustering were applied after removing the target variable to see whether natural groups in the data aligned with escalation behaviour.

## Key Results

XGBoost performed best among the supervised models.

| Model         | Accuracy | Weighted F1-score | Macro F1-score |
| ------------- | -------: | ----------------: | -------------: |
| XGBoost       |   0.7659 |            0.7616 |         0.6841 |
| Decision Tree |   0.7169 |            0.7168 |         0.6331 |
| Random Forest |   0.6871 |            0.6796 |         0.6073 |
| KNN           |   0.6119 |            0.5856 |         0.4474 |

The model handled serious escalation better than legal escalation. This is understandable because legal escalation had far fewer examples in the data.

| Model   | Class              | Precision | Recall | F1-score |
| ------- | ------------------ | --------: | -----: | -------: |
| XGBoost | Legal escalation   |    0.7069 | 0.4271 |   0.5325 |
| XGBoost | Serious escalation |    0.6716 | 0.6699 |   0.6707 |

For legal escalation, precision was stronger than recall. In practice, this means that when the model flags a case as legal escalation, the signal is often meaningful, but it still misses some actual legal cases. That makes the model better suited for risk monitoring than for fully automated decision-making.

The most influential features were mainly operational and interaction-related:

* `service_pressure_score`
* `customer_engagement_score`
* `wait_time_seconds`
* `lifetime_tickets`
* `SLA_breaches_last_6m`
* `number_of_transfers`
* `previous_interactions_30d`
* `sentiment_score`
* `resolution_time_minutes`

This suggests that escalation risk is closely tied to the service experience itself: pressure on the case, waiting time, repeated contact, transfer friction, SLA breaches, and customer sentiment.

The clustering results were weaker than the supervised learning results. K-Means with `k = 2` gave the highest silhouette score, but the score was still low, so the clusters should be treated as broad descriptive groups rather than clear natural segments.

For K-Means with `k = 2`:

| Cluster   | Legal | Minor | No escalation | Serious |
| --------- | ----: | ----: | ------------: | ------: |
| Cluster 0 |  8.5% | 35.7% |         25.8% |   30.0% |
| Cluster 1 |  0.6% | 26.5% |         66.1% |    6.8% |

Cluster 0 had a much higher share of serious and legal escalation cases, while Cluster 1 was mostly no-escalation cases. This gives a useful descriptive split, but it does not replace supervised prediction.

## Business Implications

The clearest message from the analysis is that escalation risk is strongly linked to operational friction. Long waits, repeated transfers, SLA breaches, lower engagement, negative sentiment, and repeated prior interactions all point toward higher escalation risk.

A practical use case would be an active case monitoring dashboard. Cases with stronger escalation signals could be reviewed earlier, routed to experienced staff, or prioritised for follow-up before they become serious or legal escalations.

The model should be used carefully. Legal escalation is rare, and the model still misses some actual legal cases. It is best seen as a decision-support tool, not an automatic escalation judgement.

The clustering analysis adds a second perspective. It shows that broad higher-risk and lower-risk service groups exist, but the boundaries are not clean. For this dataset, supervised learning gives a stronger approach for identifying escalation risk, while clustering is more useful for describing general service patterns.

## Tools and Libraries

This project was developed in Python using Jupyter Notebook.

Main libraries:

* pandas
* NumPy
* scikit-learn
* XGBoost
* SHAP
* matplotlib
* scipy

## Repository Structure

```text
customer-service-escalation-risk/
│
├── README.md
├── customer_service_escalation_risk.ipynb
├── customer_service_escalation_risk.csv
└── outputs/
    └── figures/
```

## How to Run

Place the notebook and CSV file in the same folder.

The dataset is loaded with a relative path:

```python
DATA_PATH = Path("customer_service_escalation_risk.csv")
```

Run the notebook from top to bottom. Model tuning, SHAP, and clustering diagnostics may take longer depending on the machine.
