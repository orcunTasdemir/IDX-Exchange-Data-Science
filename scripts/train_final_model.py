"""Train the final model and save it, with the summaries the app needs, to models/.

Usage (from the repository root, about 3 minutes):
    python scripts/train_final_model.py

The model is the one evaluated in Week 8 (config/model_config_week8.json):
LightGBM on log price, the 24 Week 6 inputs, trained on the 24 months before the
test month. The script refits it, checks that it reproduces the Week 8 test-month
MdAPE, and only then saves it.

The app shows a likely price range next to each estimate. The range comes from
the validation month, like every other setting in this project: the same model
is trained on the 24 months before the validation month, the app's mode of use
(five inputs given, the rest filled with ZIP-code typical values) is applied to
the validation homes, and the middle 80% (and 50%) of sale price / estimate is
recorded, separately for five bands of the estimate (src/predict.py,
range_factors). The test month then shows how often sale prices actually fell
inside the range.

Saved files (derived from the data, so models/ is git-ignored):
    models/final_model.joblib   the fitted scikit-learn model (preprocessor + LightGBM)
    models/app_lookup.joblib    per-ZIP typical values, input ranges, price-range factors
"""
import json
import sys
import time
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import features as feat          # noqa: E402
from src import modeling as mdl           # noqa: E402
from src import predict as pred           # noqa: E402
from src import preprocessing as prep     # noqa: E402

CONFIG = json.loads((ROOT / 'config' / 'model_config_week8.json').read_text())
SPLIT = json.loads((ROOT / 'config' / 'split_config.json').read_text())
TEST_MONTH = SPLIT['final']['test_month']
VALIDATION_MONTH = SPLIT['tuning']['validation_month']
FEATURES = list(CONFIG['inputs'])
FEW_SALES = 25        # Week 8: ZIP codes with fewer training sales had MdAPE 12.5%
OLD_AGE = 80          # Week 8: homes over 80 years old had MdAPE 10.4%


def fit_final_model(train, seed):
    """The Week 8 model specification, fit on the given training sales."""
    s = CONFIG['lightgbm']
    estimator = lgb.LGBMRegressor(
        learning_rate=s['learning_rate'], max_depth=s['max_depth'], num_leaves=s['num_leaves'],
        n_estimators=s['n_estimators'], min_child_samples=s['min_child_samples'], subsample=s['subsample'],
        subsample_freq=s['subsample_freq'], colsample_bytree=s['colsample_bytree'], random_state=seed,
        deterministic=True, force_row_wise=True, n_jobs=s['n_jobs'], verbose=-1)
    model = mdl.price_model(estimator, features=FEATURES, nearby_k=int(CONFIG['nearby_k']))
    print(f'  training on {train.CloseMonth.min()} to {train.CloseMonth.max()} ({len(train):,} sales) ...', flush=True)
    return model.fit(train[prep.input_columns(FEATURES)], train[prep.TARGET])


def app_mode(model, train, evaluation, month, districts):
    """Estimates and sale price / estimate for the evaluation homes when only the five app
    inputs are given (homes in ZIP codes without training sales are left out, as the app
    refuses them)."""
    profiles = pred.zip_profiles(train)
    known = evaluation['ZIP5'].isin(profiles.index).to_numpy()
    estimate = pred.predict_given(model, evaluation[known], profiles, month, districts=districts)
    return estimate, evaluation.loc[known, prep.TARGET].to_numpy() / estimate, profiles


def main():
    seed = prep.set_global_seed()
    start = time.time()
    data = feat.add_all_features(prep.load_clean(ROOT / 'data' / 'processed' / 'sfr_clean.csv'))
    districts = feat.load_school_districts()
    n_months = int(CONFIG['n_train_months'])

    # 1. Price range from the validation month
    print(f'Validation month {VALIDATION_MONTH}:')
    train_v, val, _ = prep.make_split(data, VALIDATION_MONTH, n_months)
    model_v = fit_final_model(train_v, seed)
    estimate_v, ratio_v, _ = app_mode(model_v, train_v, val, VALIDATION_MONTH, districts)
    single_edges, single_factors = pred.range_factors(estimate_v, ratio_v, n_bands=1)
    band_edges, band_factors = pred.range_factors(estimate_v, ratio_v, n_bands=5)
    print('  sale price / estimate, middle 80% by band of the estimate:')
    print(band_factors.round(3).to_string())

    # 2. Final model; must reproduce Week 8 before it is saved
    print(f'Test month {TEST_MONTH}:')
    train, test, _ = prep.make_split(data, TEST_MONTH, n_months)
    model = fit_final_model(train, seed)
    y_test = test[prep.TARGET].to_numpy()
    full = mdl.full_metrics(y_test, model.predict(test[prep.input_columns(FEATURES)]))
    week8 = CONFIG['test_metrics']['MdAPE']
    print(f'  all inputs: MdAPE {full["MdAPE"]:.4f}% (Week 8: {week8:.4f}%)')
    if abs(full['MdAPE'] - week8) > 1e-6:
        sys.exit('The refit model does not reproduce the Week 8 test MdAPE; nothing was saved.')

    # 3. The app's mode of use on the test month, and how often the range holds the sale price
    estimate, ratio, profiles = app_mode(model, train, test, TEST_MONTH, districts)
    app = mdl.full_metrics(estimate * ratio, estimate)
    sale = estimate * ratio
    coverage = {}
    for level in (80, 50):
        low, high = pred.price_range(estimate, band_edges, band_factors, level)
        coverage[level] = 100 * float(np.mean((sale >= low) & (sale <= high)))
    print(f'  five app inputs ({len(ratio):,} of {len(test):,} homes): MdAPE {app["MdAPE"]:.2f}%; '
          f'sale price inside the 80% range: {coverage[80]:.1f}%, inside the 50% range: {coverage[50]:.1f}%')

    # City names for the app's place search (place names only, from the raw files)
    profiles['City'] = pred.zip_cities(train, ROOT / 'csv').reindex(profiles.index)
    print(f'  city names found for {profiles["City"].notna().sum():,} of {len(profiles):,} ZIP codes')

    lookup = {
        'profiles': profiles,
        'ranges': pred.input_ranges(train),
        'sale_month': TEST_MONTH,
        'train_months': [train.CloseMonth.min(), train.CloseMonth.max()],
        'train_sales': len(train),
        'features': FEATURES,
        'band_edges': band_edges, 'band_factors': band_factors,          # used by the app
        'single_edges': single_edges, 'single_factors': single_factors,  # one range for all prices (comparison)
        'coverage_80': coverage[80], 'coverage_50': coverage[50],
        'test_full_mdape': full['MdAPE'], 'test_app_mdape': app['MdAPE'],
        'few_sales': FEW_SALES, 'old_age': OLD_AGE,
    }
    pred.MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(model, pred.MODEL_PATH, compress=3)
    joblib.dump(lookup, pred.LOOKUP_PATH, compress=3)
    size = pred.MODEL_PATH.stat().st_size / 1e6
    print(f'Saved {pred.MODEL_PATH.relative_to(ROOT)} ({size:.0f} MB) and {pred.LOOKUP_PATH.relative_to(ROOT)} '
          f'in {time.time() - start:.0f} s.')


if __name__ == '__main__':
    main()
