"""Week 9: estimate the sale price of a home with the saved final model.

The final model (Weeks 7 and 8) uses 23 data columns. The app asks the user for
five of them: ZIP code, living area, bedrooms, bathrooms and lot size. Every
other column can be set by the user, and any column left blank is filled with
the typical value for the home's ZIP code among the training sales (the median
for numbers, the more common answer for yes/no columns). The county always
comes from the ZIP code, and the coordinates default to the median location of
the ZIP code's training sales.

The same function, ``build_inputs``, serves the app (one home) and the Week 9
notebook (all test-month homes at once), so the accuracy measured in the
notebook is the accuracy of exactly what the app does.

The saved files in models/ hold the fitted model and per-ZIP summaries of the
training sales. They are derived from the data, so models/ is not committed;
``scripts/train_final_model.py`` rebuilds them.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from src import features as feat
from src import preprocessing as prep

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / 'models'
MODEL_PATH = MODEL_DIR / 'final_model.joblib'
LOOKUP_PATH = MODEL_DIR / 'app_lookup.joblib'

# What the app always asks for (the task's four inputs plus ZIP code)
REQUIRED = ['ZIP5', 'LivingArea', 'BedroomsTotal', 'BathroomsTotalInteger', 'LotSizeSquareFeet']
# What the user may set; blank means "typical for this ZIP code"
OPTIONAL_NUMBERS = ['YearBuilt', 'GarageSpaces', 'Stories', 'AssociationFeeMonthly', 'Latitude', 'Longitude']
OPTIONAL_YES_NO = list(prep.BOOL_FEATURES)
# Shown in the app as the typical home of a ZIP code (not filled in for the user)
SIZE_COLUMNS = ['LivingArea', 'BedroomsTotal', 'BathroomsTotalInteger', 'LotSizeSquareFeet']


def zip_profiles(train):
    """One row per ZIP code in the training sales: number of sales, most common
    county, and the typical value of every column the app can fill in."""
    g = train.groupby('ZIP5')
    out = pd.DataFrame({'sales': g.size()})
    # Ties between counties are broken alphabetically (mode() is sorted), so the result is fixed
    out['CountyOrParish'] = g['CountyOrParish'].agg(lambda s: s.mode().iat[0])
    for c in OPTIONAL_NUMBERS + SIZE_COLUMNS:
        out[c] = g[c].median()
    for c in OPTIONAL_YES_NO:
        share = g[c].mean()
        out[c] = (share >= 0.5).astype(float).where(share.notna())
    return out


def zip_cities(train, raw_dir):
    """Most common city name per ZIP code among the training sales, so the app can
    offer "City, ZIP" choices instead of bare ZIP codes. The cleaned data has no
    City column, so it is looked up in the raw sold files by ListingKey."""
    files = sorted(Path(raw_dir).glob('CRMLSSold*.csv'))
    raw = pd.concat([pd.read_csv(f, usecols=['ListingKey', 'City'], dtype=str) for f in files], ignore_index=True)
    city = raw.dropna().drop_duplicates('ListingKey', keep='last').set_index('ListingKey')['City'].str.strip()
    named = pd.DataFrame({'ZIP5': train['ZIP5'].to_numpy(),
                          'City': city.reindex(train['ListingKey'].astype(str)).to_numpy()}).dropna()
    # Ties are broken alphabetically (mode() is sorted), so the result is fixed
    return named.groupby('ZIP5')['City'].agg(lambda s: s.mode().iat[0])


def input_ranges(train, low=0.01, high=0.99):
    """1st and 99th percentile of the four size inputs in the training sales; the
    app warns when a home is outside this range, where the model has few examples."""
    return train[SIZE_COLUMNS].quantile([low, high]).T.set_axis(['low', 'high'], axis=1)


def build_inputs(homes, profiles, sale_month, districts=None):
    """The model's input columns for the given homes.

    ``homes`` has the REQUIRED columns and may have any OPTIONAL column; missing
    columns and blank values are filled from the home's ZIP profile.
    ``sale_month`` ('YYYY-MM') sets the sale date used for age at sale and the
    month-of-sale inputs. Homes whose ZIP code has no training sales raise a
    ValueError, because the model then has no basis for their location.
    """
    homes = homes.reset_index(drop=True)
    zips = homes['ZIP5'].astype(str).str.strip()
    unknown = sorted(set(zips) - set(profiles.index))
    if unknown:
        raise ValueError(f'No training sales in ZIP code(s): {", ".join(unknown[:5])}')
    typical = profiles.loc[zips].reset_index(drop=True)
    df = pd.DataFrame({'ZIP5': zips, 'CountyOrParish': typical['CountyOrParish']})
    for c in REQUIRED[1:]:
        df[c] = homes[c].astype(float)
    for c in OPTIONAL_NUMBERS + OPTIONAL_YES_NO:
        given = homes[c].astype(float) if c in homes else pd.Series(np.nan, index=homes.index)
        df[c] = given.fillna(typical[c])
    df['CloseDate'] = pd.Timestamp(f'{sale_month}-15')
    df = feat.add_school_districts(feat.add_engineered_features(df), districts)
    return df


def predict_given(model, homes, profiles, sale_month, given=(), districts=None):
    """Estimates for ``homes`` when only the REQUIRED columns and the columns in
    ``given`` are known; every other input is filled as in ``build_inputs``.
    ``homes`` may contain more columns (for example all test-month data); they are
    ignored unless listed in ``given``."""
    inputs = build_inputs(homes[REQUIRED + list(given)], profiles, sale_month, districts)
    features = [c for c in model.regressor_.named_steps['pre'].feature_names_in_]
    return model.predict(inputs[features])


def range_factors(estimates, ratios, n_bands=5):
    """Price-range multipliers by band of the estimate.

    ``ratios`` is sale price / estimate for a set of homes (in this project, the
    validation month). The homes are split into ``n_bands`` equal-count bands of
    the estimate; within each band, the 10th and 90th percentiles of the ratio
    give the 80% range and the 25th and 75th percentiles the 50% range. Returns
    the inner band edges and one row of multipliers per band.
    """
    edges = np.quantile(estimates, np.arange(1, n_bands) / n_bands)
    band = np.searchsorted(edges, estimates, side='right')
    factors = pd.DataFrame([np.quantile(ratios[band == b], [0.10, 0.90, 0.25, 0.75]) for b in range(n_bands)],
                           columns=['low80', 'high80', 'low50', 'high50'])
    return edges, factors


def price_range(estimates, edges, factors, level=80):
    """Low and high end of the ``level`` (80 or 50) percent price range for each estimate."""
    estimates = np.asarray(estimates, dtype=float)
    f = factors.iloc[np.searchsorted(edges, estimates, side='right')]
    return estimates * f[f'low{level}'].to_numpy(), estimates * f[f'high{level}'].to_numpy()


def nearby_price_per_sqft(model, inputs):
    """Median sale price per square foot of the training sales nearest to each home
    (the model's own NearbyPricePerSqft input, converted from log to dollars)."""
    pre = model.regressor_.named_steps['pre']
    nearby = pre.named_transformers_['nearby'].named_steps['nearby']
    log_ppsf = nearby.transform(inputs[['Latitude', 'Longitude', 'LivingArea']].to_numpy(dtype=float))
    return np.exp(log_ppsf.ravel())
