"""Week 9: a simple prediction app for the final model (Streamlit).

Run from the repository root:
    python scripts/train_final_model.py    # once, about 3 minutes; writes models/
    streamlit run app.py

The user enters a ZIP code, living area, bedrooms, bathrooms and lot size; the
app shows the estimated sale price and a likely range. All other model inputs
can be set under "More details"; any left blank are filled with the typical
value for the ZIP code (see src/predict.py).

The fields can also be pre-filled from the address bar, for example
    http://localhost:8501/?zip=92562&sqft=1800&beds=3&baths=2&lot=7000
"""
import sys
from datetime import date
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from src import features as feat          # noqa: E402
from src import predict as pred           # noqa: E402
from src import preprocessing as prep     # noqa: E402

# An example home shown when the app opens (not a real listing)
EXAMPLE = {'zip': '92562', 'sqft': 1800, 'beds': 3, 'baths': 2, 'lot': 7000}
LABELS = {
    'ZIP5': 'ZIP code', 'CountyOrParish': 'County', 'LivingArea': 'Living area (sq ft)',
    'BedroomsTotal': 'Bedrooms', 'BathroomsTotalInteger': 'Bathrooms', 'LotSizeSquareFeet': 'Lot size (sq ft)',
    'YearBuilt': 'Year built', 'GarageSpaces': 'Garage spaces', 'Stories': 'Stories',
    'AssociationFeeMonthly': 'Monthly HOA fee ($)', 'Latitude': 'Latitude', 'Longitude': 'Longitude',
    'PoolPrivateYN': 'Private pool', 'ViewYN': 'View', 'AttachedGarageYN': 'Attached garage',
    'FireplaceYN': 'Fireplace', 'NewConstructionYN': 'New construction',
}

st.set_page_config(page_title='California Home Price Estimate', layout='centered')


@st.cache_resource(show_spinner='Loading the model ...')
def load():
    """The fitted model, the per-ZIP lookup and the school-district map (loaded once)."""
    if not (pred.MODEL_PATH.exists() and pred.LOOKUP_PATH.exists()):
        return None
    return joblib.load(pred.MODEL_PATH), joblib.load(pred.LOOKUP_PATH), feat.load_school_districts()


def money(x):
    return f'${round(x, -3):,.0f}'


def plural(n, word):
    return f'{n:,} {word}' + ('' if n == 1 else 's')


def param(name, cast):
    """A value from the address bar, or the example home's value."""
    try:
        return cast(st.query_params.get(name, EXAMPLE[name]))
    except (TypeError, ValueError):
        return cast(EXAMPLE[name])


loaded = load()
st.title('California home price estimate')
if loaded is None:
    st.error('The saved model was not found. From the repository root, run '
             '`python scripts/train_final_model.py` once (about 3 minutes), then reload this page.')
    st.stop()
model, lookup, districts = loaded
profiles, ranges = lookup['profiles'], lookup['ranges']
first, last = (pd.Period(m).strftime('%B %Y') for m in lookup['train_months'])
sale_month = pd.Period(lookup['sale_month']).strftime('%B %Y')
st.caption(f'Estimates the sale price of a single-family home with the model built in this project: LightGBM '
           f'trained on {lookup["train_sales"]:,} CRMLS sales from {first} to {last}. '
           f'Estimates are for a sale in {sale_month}.')

# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------
left, right = st.columns(2)
# One choice per ZIP code with training sales, labeled by city so the user can search by name
places = (profiles.assign(City=profiles['City'].fillna('Unknown city')).reset_index(names='ZIP5')
          .sort_values(['City', 'ZIP5'], key=lambda s: s.str.lower()).reset_index(drop=True))
places['label'] = places['City'] + ', ' + places['ZIP5'] + ' (' + places['CountyOrParish'] + ' County)'
wanted = places.index[places['ZIP5'] == param('zip', str).strip()]
place = left.selectbox('City and ZIP code', places['label'], index=int(wanted[0]) if len(wanted) else None,
                       placeholder='Type a city name or ZIP code',
                       help='Type part of a city name (for example "Murrieta") or a ZIP code, then pick from the '
                            'list. Only ZIP codes with sales in the training data are listed.')
zip_code = places.loc[places['label'] == place, 'ZIP5'].iat[0] if place else None
living = right.number_input('Living area (sq ft)', min_value=300, max_value=20000, step=50,
                            value=param('sqft', int))
left2, mid2, right2 = st.columns(3)
beds = left2.number_input('Bedrooms', min_value=1, max_value=12, step=1, value=param('beds', int))
baths = mid2.number_input('Bathrooms', min_value=1, max_value=12, step=1, value=param('baths', int))
lot = right2.number_input('Lot size (sq ft)', min_value=500, max_value=5_000_000, step=500,
                          value=param('lot', int))

if zip_code is None:
    st.info('Choose a city and ZIP code to see an estimate. If a ZIP code is not in the list, no sales from it '
            'are in the training data, so the model has no basis for that location.')
    st.stop()
typical = profiles.loc[zip_code]

details = {}
# Year built is optional but shown up front: of all the extra inputs it improves the estimate most
# (notebooks/08_prediction_app.ipynb, Section 3)
year_col, _ = st.columns([1, 2])
details['YearBuilt'] = year_col.number_input(
    'Year built (optional)', min_value=1850, max_value=date.today().year, step=1, value=None,
    placeholder=f'typical: {typical["YearBuilt"]:.0f}' if not pd.isna(typical['YearBuilt']) else 'typical: unknown',
    help='Leave blank to use the typical year for this ZIP code. Of all the optional inputs, '
         'this one improves the estimate most.')
with st.expander('More details (optional): leave blank to use the typical value for this ZIP code'):
    c1, c2 = st.columns(2)
    number_fields = [('GarageSpaces', 0, 10, 1, '{:.0f}'),
                     ('Stories', 1, 4, 1, '{:.0f}'),
                     ('AssociationFeeMonthly', 0, 5000, 25, '{:,.0f}'),
                     ('Latitude', 32.4, 42.1, 0.001, '{:.4f}'),
                     ('Longitude', -124.6, -114.1, 0.001, '{:.4f}')]
    for i, (col, lo, hi, step, fmt) in enumerate(number_fields):
        hint = 'unknown' if pd.isna(typical[col]) else fmt.format(typical[col])
        details[col] = (c1 if i % 2 == 0 else c2).number_input(
            LABELS[col], min_value=lo, max_value=hi, step=step, value=None, placeholder=f'typical: {hint}',
            format='%.4f' if col in ('Latitude', 'Longitude') else None)
    cols = st.columns(len(pred.OPTIONAL_YES_NO))
    for c, col in zip(cols, pred.OPTIONAL_YES_NO):
        hint = 'unknown' if pd.isna(typical[col]) else ('Yes' if typical[col] == 1 else 'No')
        choice = c.selectbox(LABELS[col], [f'Typical ({hint})', 'Yes', 'No'])
        details[col] = {'Yes': 1.0, 'No': 0.0}.get(choice, np.nan)

# ---------------------------------------------------------------------------
# Estimate
# ---------------------------------------------------------------------------
home = pd.DataFrame([{'ZIP5': zip_code, 'LivingArea': living, 'BedroomsTotal': beds,
                      'BathroomsTotalInteger': baths, 'LotSizeSquareFeet': lot,
                      **{k: (np.nan if v is None else v) for k, v in details.items()}}])
inputs = pred.build_inputs(home, profiles, lookup['sale_month'], districts)
estimate = float(model.predict(inputs[prep.input_columns(lookup['features'])])[0])
nearby_ppsf = float(pred.nearby_price_per_sqft(model, inputs)[0])
(lo80,), (hi80,) = pred.price_range([estimate], lookup['band_edges'], lookup['band_factors'], 80)
(lo50,), (hi50,) = pred.price_range([estimate], lookup['band_edges'], lookup['band_factors'], 50)

st.divider()
a, b = st.columns([1.1, 1])
a.metric('Estimated sale price', money(estimate))
a.markdown(f'**Likely range (8 in 10 homes):** {money(lo80)} to {money(hi80)}  \n'
           f'Narrower range (half of homes): {money(lo50)} to {money(hi50)}.')
b.metric('Estimate per sq ft', f'${estimate / living:,.0f}')
b.markdown(f'Median of the 100 nearest past sales: **${nearby_ppsf:,.0f}** per sq ft  \n'
           f'{"" if pd.isna(typical["City"]) else typical["City"] + ", "}{typical["CountyOrParish"]} County: '
           f'{plural(int(typical["sales"]), "training sale")} in this ZIP code')

# Cautions where Week 8 found the model less accurate, or where the inputs are unusual
age = int(inputs['AgeAtSale'].iat[0])
if typical['sales'] < lookup['few_sales']:
    st.warning(f'Only {plural(int(typical["sales"]), "training sale")} from this ZIP code. In the Week 8 evaluation, '
               'homes in such ZIP codes had about twice the typical error.')
if age > lookup['old_age']:
    st.warning(f'This home is about {age} years old. In the Week 8 evaluation, homes over {lookup["old_age"]} '
               'years old had about 1.5 times the typical error; condition, which the model does not see, '
               'matters more for older homes.')
unusual = [LABELS[c].split(' (')[0].lower() for c, v in
           zip(pred.SIZE_COLUMNS, [living, beds, baths, lot])
           if not ranges.loc[c, 'low'] <= v <= ranges.loc[c, 'high']]
if unusual:
    st.warning(f'Unusual {", ".join(unusual)}: outside the range of 98% of training sales, '
               'so the model has few similar homes to learn from.')

with st.expander('Inputs the model used'):
    source = {c: 'you' for c in pred.REQUIRED}
    source.update({c: ('you' if not pd.isna(v) else 'typical for ZIP code') for c, v in details.items()})
    source['CountyOrParish'] = 'from ZIP code'
    source.update({'AgeAtSale': 'computed', 'BedBathRatio': 'computed',
                   'SchoolDistrictElem': 'from location', 'SchoolDistrictHigh': 'from location'})
    labels = {**LABELS, 'AgeAtSale': 'Age at sale (years)', 'BedBathRatio': 'Bedrooms per bathroom',
              'SchoolDistrictElem': 'School district code (elementary)',
              'SchoolDistrictHigh': 'School district code (high school)'}

    def show(col, v):
        if pd.isna(v):
            return 'unknown'
        if col in pred.OPTIONAL_YES_NO:
            return 'Yes' if v == 1 else 'No'
        if col in ('Latitude', 'Longitude'):
            return f'{v:.4f}'
        if col == 'BedBathRatio':
            return f'{v:.2f}'
        if col == 'YearBuilt':
            return f'{v:.0f}'
        return v if isinstance(v, str) else f'{v:,.0f}'

    table = pd.DataFrame([{'input': labels[c], 'value': show(c, inputs[c].iat[0]), 'source': source[c]}
                          for c in labels])
    st.dataframe(table, hide_index=True, width='stretch')

st.caption(f'How accurate is this? Tested on {sale_month} sales with only the five main inputs entered: half of '
           f'the estimates were within {lookup["test_app_mdape"]:.1f}% of the sale price; the likely range '
           f'contained {lookup["coverage_80"]:.0f}% of sale prices, and the narrower range '
           f'{lookup["coverage_50"]:.0f}%. With every input known, half of the estimates were within '
           f'{lookup["test_full_mdape"]:.1f}%. '
           'The model knows nothing about condition, upgrades or the view itself, so treat the estimate as a '
           'starting point, not an appraisal.')
