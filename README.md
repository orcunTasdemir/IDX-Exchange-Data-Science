# California Property Close Price Prediction

IDX Exchange Data Science Internship, Fall 2026. Group project, led by Orcun Tasdemir.

This project predicts `ClosePrice`, the final sale price, of a California single-family home from facts known before it sells: size, lot, rooms, age, location and a few features such as a pool. It uses CRMLS sold listings from January 2024 to April 2026. The final model is a LightGBM gradient-boosted tree model. On April 2026, a month it never saw during training or tuning, it priced half of the 12,248 test homes within **7.0%** of their sale price and 64% within 10%. A Streamlit app turns the model into a price estimate with a likely range.

| Final model on the April 2026 test month | Value | 95% range (bootstrap) |
|---|---:|---:|
| MdAPE (median percentage error) | 7.00% | 6.86% to 7.13% |
| MAPE (mean percentage error) | 10.12% | 9.91% to 10.34% |
| R² | 0.920 | 0.913 to 0.927 |
| MAE / RMSE | $136,276 / $269,320 | |
| Homes within 5% / 10% / 20% of the sale price | 37.6% / 64.2% / 88.1% | |

## Contents

1. [Data](#data)
2. [Preprocessing](#preprocessing)
3. [Feature engineering](#feature-engineering)
4. [Models tested](#models-tested)
5. [Results](#results)
6. [Prediction app](#prediction-app)
7. [How to reproduce everything](#how-to-reproduce-everything)
8. [Repository layout](#repository-layout)
9. [Weekly reports and progress](#weekly-reports-and-progress)

## Data

**Source.** Monthly `CRMLSSold<YYYYMM>.csv` files of closed sales from the California Regional Multiple Listing Service (CRMLS), provided by IDX Exchange on its FTP server (`/raw/California`). Field definitions follow the Trestle Property metadata. The Week 1 pull scripts in `py/` read the IDX Exchange token URL from the `IDX_TRESTLE_TOKEN_URL` environment variable, so no access key is stored in the repo.

**Size.** 28 monthly files, January 2024 to April 2026: 615,707 closed sales. As the task requires, only `PropertyType = Residential` and `PropertySubType = SingleFamilyResidence` are used: 309,735 sales, and 308,862 after cleaning.

**Data is not committed.** The data, the internship documents and the saved model stay on the local machine; `.gitignore` blocks them. Only code, notebooks, reports, charts and tables of scores are in the repo, and no notebook prints raw rows.

What the exploration found (`01_exploration.ipynb`):
- Sale prices are strongly right-skewed (median $894,000, mean $1.30M), so every model predicts the logarithm of price.
- Living area is the strongest single fact about a home, and location matters as much: the median price per square foot runs from $234 in Kern County to $1,168 in San Mateo County.
- The median ratio of sale price to asking price is 1.000. The asking price would leak the answer, so it is excluded.
- 1.6% of sales have impossible or suspicious values, such as a $1.15 sale or 175 bathrooms.

## Preprocessing

All of it is in `src/preprocessing.py` and shared by every notebook (`02_preprocessing.ipynb`).

**Fixed cleaning rules,** applied to all months, removed 873 sales (0.28%): exact duplicates, older copies of a repeated listing (the most recent is kept), missing or zero prices, sales outside California, sales that closed before they were listed or put under contract, living areas under 300 or over 20,000 sq ft, and more than 15 bedrooms or bathrooms. 431 single impossible values (such as a 0 sq ft lot) were set to missing and filled later, so the rest of the row could still be used.

**Excluded columns.** Asking price, original asking price, days on market and buyer-agent compensation are set during the sale and are unknown for a home that is not for sale, so they are removed from the cleaned file. Agent names, identifiers and mostly empty columns are dropped as well.

**Split by time.** The most recent month, April 2026, is the test month, scored once at the end. March 2026 is the validation month on which every setting is chosen. Models train on the months right before the month they predict. Price outlier cutoffs (0.5th and 99.5th percentiles of price and of price per sq ft) are computed from the training months only; for the 12-month split of Week 3 they are $185,000 to $8.6M.

**Preprocessor.** A scikit-learn `ColumnTransformer`, fit on training rows only. It clips extreme values, takes the log of size measures, fills missing values with training medians plus 0/1 "was missing" columns, standardizes numbers, one-hot encodes counties, target-encodes the 1,567 ZIP codes in 5 folds (so a home's own price never feeds its own ZIP value), and fills missing coordinates with the median location of the home's ZIP code.

**Training window.** Windows from 1 to 24 months were compared on January, February and March 2026. The error fell steeply up to about 9 months. 12 months was chosen first; with the Week 6 inputs, 24 months was better and is used by the final model.

## Feature engineering

The original 17 inputs are living area, lot size, bedrooms, bathrooms, year built, garage spaces, stories, monthly HOA fee, latitude, longitude, private pool, view, attached garage, fireplace, new construction, county and ZIP code. Week 6 (`05_feature_engineering.ipynb`, `src/features.py`) added, one step at a time:

| Added | Effect on the April 2026 MdAPE (12-month window) |
|---|---|
| Age at sale (replaces year built), bedroom-to-bathroom ratio | about none |
| Month of sale (sine and cosine) and months since January 2024 | about none |
| School districts from the California Department of Education 2024-25 map | about none |
| **Median price per sq ft of the 100 nearest training sales** (never the home itself) | linear regression 11.38% → 9.50%; random forest better in all 13 months checked |

The district file's demographic columns were deliberately not used: neighborhood demographics are not valid inputs for a home-price model.

## Models tested

Every model predicts log price, uses the same split and preprocessor, and has its settings chosen on the validation month with the one-standard-error rule (among settings within one bootstrap standard error of the best, take the simplest). All scores below are on the April 2026 test month; the full table is `results/metrics_summary.csv`.

| Model | Week | Inputs, training months | MdAPE | R² | MAE | Within 10% |
|---|---|---|---:|---:|---:|---:|
| Linear regression (baseline) | 4 | 17, 12 | 11.38% | 0.820 | $207,051 | 44.7% |
| Decision tree (depth 20, leaf 10) | 5 | 17, 12 | 9.81% | 0.844 | $194,300 | 50.7% |
| Random forest (300 trees) | 5 | 17, 12 | 7.76% | 0.885 | $159,355 | 59.8% |
| Linear regression | 6 | 24, 24 | 9.46% | 0.867 | $175,061 | 52.0% |
| Random forest | 6 | 24, 24 | 7.40% | 0.900 | $148,862 | 61.4% |
| **LightGBM (final)** | 7 | 24, 24 | **7.00%** | **0.920** | **$136,276** | **64.2%** |

**Final model settings** (`config/model_config_week8.json`): learning rate 0.05, depth 8 (255 leaves), 3,000 trees, 80% row and column sampling, deterministic mode, seed 42. Larger settings (depth 10, 5,000 trees) were tried in Week 8 and were not better by more than one standard error.

**Checks that the gains are real.** Each improvement was checked by resampling the test homes 2,000 times, and by retraining and testing on every month of 2025 plus the test month. LightGBM beat the random forest by 0.41 MdAPE points (95% range 0.27 to 0.58) and was better in all 13 months.

## Results

(`07_evaluation.ipynb`)

- **Stability.** Retrained before each of 13 months, the median error stayed between 6.80% and 7.25%.
- **Where it is accurate.** Homes up to 5 years old (4.3%), mid-priced homes from $575K to $800K (5.5%), Riverside and San Bernardino counties (5.5% and 6.0%).
- **Where it is not.** Homes over 80 years old (10.4%), ZIP codes with fewer than 25 training sales (12.5%), the most expensive fifth of homes (about 9.5% to 9.9%), Alameda and Monterey counties (about 9%).
- **Largest misses.** Of the 5% of homes with the largest errors, 75% were priced too high. They sold for less per square foot than other homes ($479 against $545) and were older (61 against 49 years), which points to condition, which the data does not record.
- **Rising prices.** The model learns from past sales, so it priced the typical April 2026 home about 1.2% too low while the median price per square foot rose from $499 in January to $543 in April.
- **Mean against median.** MAPE (10.1%) is above MdAPE (7.0%) because a few large misses pull the mean up: the worst 5% of homes account for 22% of the summed percentage error.

## Prediction app

```bash
python scripts/train_final_model.py    # once, about 3 minutes; writes models/ (not committed)
streamlit run app.py                   # then open http://localhost:8501
```

The user picks a city and ZIP code from a list searchable by city name and enters living area, bedrooms, bathrooms and lot size; year built and other details are optional. Every input left blank is filled with the typical value for that ZIP code. The app shows the estimate, a likely range for 8 in 10 homes and a narrower range for half of them, the median price per square foot of the 100 nearest past sales, and warnings for old homes, ZIP codes with few sales and unusual sizes. Fields can be pre-filled from the address bar, for example `http://localhost:8501/?zip=92562&sqft=1800&beds=3&baths=2&lot=7000`.

With only those five inputs, the median error on April 2026 is 9.14% (`08_prediction_app.ipynb`). Year built is the most useful optional input (0.59 points better). The price ranges are set by price band on the March validation month and held 79% to 82% of April sale prices in every band.

![App screenshot](reports/figures/08_app_screenshot.png)

## How to reproduce everything

1. **Install Python 3.11 and the packages.**
   ```bash
   pip install -r requirements.txt
   ```
2. **Get the data.** Download the `CRMLSSold*.csv` files for January 2024 to April 2026 from the IDX Exchange FTP server and put them in a folder named `csv/` at the top of the repository.
3. **Get the school-district map** (used from Week 6 on):
   ```bash
   python scripts/download_school_districts.py
   ```
4. **Run the notebooks in order.** `02_preprocessing.ipynb` writes the cleaned data to `data/processed/`, which the later notebooks read.
   ```bash
   python scripts/run_notebooks.py        # all notebooks, in order
   python scripts/run_notebooks.py 07     # only 07_evaluation.ipynb
   ```
5. **Train the final model and launch the app,** as in [Prediction app](#prediction-app).

**Reproducibility.** Every random step uses one seed, `RANDOM_STATE = 42` in `src/preprocessing.py`, LightGBM runs in deterministic mode, and the run script stores no execution timestamps, so rerunning unchanged code on unchanged data reproduces the same results, CSVs and charts exactly. The only things that vary are printed training times and the street map in `01_exploration.ipynb`, which is downloaded on each run. `scripts/train_final_model.py` stops without saving if its refit does not reproduce the Week 8 test score.

## Repository layout

| Path | Contents |
|---|---|
| `notebooks/01_exploration.ipynb` | Week 2: exploration of the sold data |
| `notebooks/02_preprocessing.ipynb` | Week 3: cleaning, split, preprocessor, training window |
| `notebooks/03_baseline_model.ipynb` | Week 4: linear regression baseline and stability over time |
| `notebooks/04_model_comparison.ipynb` | Week 5: decision tree and random forest |
| `notebooks/05_feature_engineering.ipynb` | Week 6: new inputs, school districts, nearby sales, window recheck |
| `notebooks/06_advanced_models.ipynb` | Week 7: LightGBM, tuned and compared with all earlier models |
| `notebooks/07_evaluation.ipynb` | Week 8: all measures, errors by price, county, age, size and ZIP history, largest misses |
| `notebooks/08_prediction_app.ipynb` | Week 9: accuracy of the app's estimates, price-range check |
| `src/preprocessing.py` | Cleaning, split, preprocessor, metrics, random seed |
| `src/features.py` | Week 6 features and school districts |
| `src/modeling.py` | Model wrapper, bootstrap, one-standard-error rule, evaluation helpers |
| `src/predict.py` | App inputs (ZIP-code typical values) and price ranges |
| `app.py` | Streamlit app |
| `scripts/train_final_model.py` | Refits and saves the final model and the app's lookup tables |
| `scripts/run_notebooks.py` | Reruns the notebooks reproducibly |
| `scripts/download_school_districts.py` | Downloads the 2024-25 school-district boundaries to `data/external/` |
| `scripts/loss_comparison_03.py` | Week 4 side check: squared against absolute loss |
| `py/` | Week 1 Trestle API pull scripts |
| `config/*.json` | Chosen splits, settings and test scores (no data) |
| `results/*.csv` | Score tables only, including `metrics_summary.csv` |
| `reports/` | Weekly memos; `reports/figures/` holds the charts |
| `.streamlit/config.toml` | Streamlit settings (usage statistics off) |
| `requirements.txt` | Pinned Python environment |

## Weekly reports and progress

Notebooks and memos are numbered by project step, starting with 01 in Week 2.

- [x] Week 1: setup and data access
- [x] Week 2: exploration ([memo](reports/01_exploration_memo.md))
- [x] Week 3: preprocessing ([memo](reports/02_preprocessing_memo.md), [cleaning summary](reports/02_cleaning_summary.md))
- [x] Week 4: baseline model ([memo](reports/03_baseline_memo.md), [meeting memo](reports/03_meeting_memo.md)): MdAPE 11.38%, R² 0.820
- [x] Week 5: decision tree and random forest ([memo](reports/04_meeting_memo.md)): random forest MdAPE 7.76%, R² 0.885
- [x] Week 6: feature engineering ([memo](reports/05_meeting_memo.md)): random forest with new inputs and 24 months, MdAPE 7.40%, R² 0.900
- [x] Week 7: gradient boosting ([memo](reports/06_meeting_memo.md)): LightGBM MdAPE 7.00%, R² 0.920
- [x] Week 8: evaluation ([memo](reports/07_meeting_memo.md), `results/metrics_summary.csv`): MdAPE 7.00% (95% range 6.86% to 7.13%), 64% of homes within 10%
- [x] Week 9 (optional): prediction app ([memo](reports/08_meeting_memo.md)): five-input MdAPE 9.14%; the likely range holds 80% of sale prices in every price band
- [x] Week 10: documentation (this README)
- [ ] Week 11: practice presentation
- [ ] Week 12: final presentation and handoff
