# Ad Conversion Prediction

Which ad clicks will lead to a sale? A personal project using public advertising data.

## Data
Criteo Attribution Modeling for Bidding Dataset (Diemert et al., AdKDD 2017), CC BY-NC-SA 4.0.
I kept about 10% of users (1.65 million impressions). The data is not included in this repository.

## Method
- Used clicked ads only, and removed columns known only after a sale.
- Split by time: train on days 1-20, validate on days 21-24, test on days 25-31.
- Compared a campaign average, logistic regression and LightGBM.

## Problem found: late sales
On day 20, about one third of the sales in the training data had not happened yet.
Ignoring this made predictions too low. Adding the age of each click as a feature corrected most of the gap.

## Test results
| Model | Log loss | PR-AUC | Average prediction (real 12.72%) | Sales found in top 20% |
| --- | --- | --- | --- | --- |
| Campaign average | 0.3428 | 0.3291 | 9.38% | 50.1% |
| LightGBM, no correction | 0.3098 | 0.4784 | 8.38% | 63.8% |
| LightGBM with click age (final) | 0.2921 | 0.4911 | 12.15% | 63.6% |

The correction improved the probabilities, but not the ranking.

## Limits
- Weak on some campaigns: one predicted 11.83% where the real rate was 7.15%.
- One month of data and a 10% user sample.
- "Hour" is counted from the start of the dataset, not real clock time.
- Not tested on live traffic.

## Run it
1. Put the dataset file in `data/`.
2. `pip install -r requirements.txt`
3. `python src/make_sample.py`
4. `python src/save_model.py`
5. `python -m pytest`
6. `uvicorn api:app --app-dir src`