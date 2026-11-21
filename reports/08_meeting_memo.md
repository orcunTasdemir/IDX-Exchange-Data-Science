# Week 9 Meeting Memo: Prediction App

**IDX Exchange Data Science Internship** · Orcun Tasdemir · November 2026
App: [`app.py`](../app.py) · Notebook: [`notebooks/08_prediction_app.ipynb`](../notebooks/08_prediction_app.ipynb) · Previous week: [`07_meeting_memo.md`](07_meeting_memo.md)

*Notebooks and memos are numbered by project step, starting with 01 in Week 2, so the Week 9 files carry the number 08.*

## In one paragraph

This week I built the optional prediction app: a small web page where a user describes a home and gets an estimated sale price from the project's final model, the LightGBM model (a gradient-boosted decision-tree model) chosen in Week 7 and evaluated in Week 8. The user picks a city and ZIP code from a searchable list and enters living area, bedrooms, bathrooms and lot size; everything else the model needs is filled in with typical values for that ZIP code. I tested the app on homes sold in April 2026, a month the model never saw in training. With only those five inputs, half of the homes are estimated within **9.1%** of their sale price, against 7.0% when every input is known (Section 3). Of the inputs a user could add, year built helps most, followed by the exact location (Section 4), so the app now shows year built on its main form. Next to each estimate the app shows a likely price range; ranges that widen for expensive homes hold close to 8 in 10 sale prices (79% to 82%) at every price level (Section 5). Changing one input at a time moves the estimate in sensible directions (Section 6).

## 1. What this week asks, and what the app does

The internship's task document (the week-by-week plan) asks, for this optional week, for a Streamlit app: the user enters living area, bedrooms, bathrooms and lot size, and the app shows a predicted price from the trained model, loaded from a saved file. (Streamlit is a Python library for building simple web pages.)

**Training sales.** The final model was trained on the 262,805 single-family sales that closed from April 2024 to March 2026. "Training sales" below always means these.

**Why the app also asks for a location.** The final model uses 23 inputs, and location matters most to it: in Week 7 the ZIP code was its strongest input. Four size inputs alone say nothing about where the home is, so the app adds a **city and ZIP code** field. Nobody remembers ZIP codes, so the field is a list of every ZIP code with training sales, labeled by city (for example "Murrieta, 92562 (Riverside County)"); typing part of a city name or a ZIP code narrows the list. Every other input is optional, and any input left blank is filled with the **typical value for the ZIP code**: the median among that ZIP code's training sales for numbers (such as year built or garage spaces), and the more common answer for yes/no inputs (such as a private pool). The home is placed at the median location of the ZIP code's training sales unless the user enters exact coordinates.

![The app, with an example home (not a real listing)](figures/08_app_screenshot.png)

What the page shows:
- **Estimated sale price**, and the estimate per square foot.
- **Likely range**, meant to hold the sale price for 8 in 10 homes, and a **narrower range** meant to hold it for half of them (Section 5 explains how they were set and checked).
- The **median price per square foot of the 100 training sales nearest to the home's location**, one of the model's own inputs, as a point of reference.
- **Cautions** where the Week 8 evaluation found larger errors: a ZIP code with fewer than 25 training sales (half of such homes were off by more than 12.5% in Week 8), or a home over 80 years old (10.4%); and a caution when a size input is outside the range of 98% of training sales.
- Under "Inputs the model used", every input, with whether the user entered it or it was filled in.

**The saved model.** `scripts/train_final_model.py` refits the Week 8 model on the training sales, checks that it gives exactly the Week 8 test result, and only then saves it to a `models/` folder with joblib (a Python library for saving models to a file). That folder is not committed to GitHub, because the model stores the training sales it uses for the nearby-sales input; anyone rerunning the project rebuilds it with the script (about three minutes).

## 2. Running it, and a demo for the meeting

```bash
python scripts/train_final_model.py    # once
streamlit run app.py                   # then open http://localhost:8501
```

A short live demo:
1. The page opens with an example home: Murrieta, 92562 (Riverside County), 1,800 sq ft, 3 bedrooms, 2 bathrooms, 7,000 sq ft lot. Estimate **$633,000**, likely range $548,000 to $736,000.
2. Type **1920** as year built: the estimate drops to about $615,000 and a caution about old homes appears.
3. Clear the year built, click the city field, type **woodland** and pick **Woodland Hills, 91367** (Los Angeles County): the same home is estimated at about **$1,222,000**, which shows how much location drives the price.
4. Open "Inputs the model used" to show which values were filled in from the ZIP code.

## 3. How accurate are the app's estimates?

For one home, the *percentage error* of an estimate is |estimate − sale price| / sale price. Over a set of homes:
- **MdAPE** is the median percentage error: half of the homes are estimated at least this well. It has been the project's headline measure since Week 4.
- **Within 10%** is the share of homes whose estimate is within 10% of the sale price.
- **R²** is the share of the variation in sale prices that the estimates explain (1 would be perfect).

The test homes are the 12,248 homes sold in April 2026. I left out the 11 in ZIP codes with no training sales, since the app does not list those ZIP codes. Each row of the table gives the model a different set of known inputs for every test home and fills the rest from the ZIP code, exactly as the app does.

| Inputs known | MdAPE | Within 10% of the sale price | R² |
|---|---:|---:|---:|
| All inputs (the Week 8 model) | 6.99% | 64.2% | 0.920 |
| All inputs except the exact location | 7.84% | 59.6% | 0.876 |
| Five inputs + exact location + year built | 8.02% | 59.0% | 0.893 |
| Five inputs + year built | 8.56% | 55.9% | 0.855 |
| Five inputs + exact location | 8.66% | 55.9% | 0.882 |
| **Five inputs (the app's default)** | **9.14%** | **53.7%** | **0.843** |

"Five inputs" means the ZIP code, living area, bedrooms, bathrooms and lot size. A user who enters only those gets the last row; a user who also enters year built gets the "five inputs + year built" row.

- Filling in the missing inputs costs about **2.1 percentage points** of MdAPE (9.14% against 6.99%). To judge how precise this gap is, I resampled the test homes with replacement 2,000 times and recomputed it each time; the middle 95% of those values runs from 1.95 to 2.38 points.
- Even so, the app with five inputs is more accurate than the project's Week 4 baseline, a linear regression with all of its 17 inputs (MdAPE 11.38%).
- Comparing the first two rows, the exact location alone is worth about 0.85 points even when everything else is known.

## 4. Which extra input helps most?

Starting from the five inputs, I added one more input at a time (latitude and longitude together count as one input, the exact location) and measured how much MdAPE drops. The lines show 95% ranges from the same resampling as in Section 3.

![Drop in MdAPE when one input is added to the five](figures/08_input_gain.png)

- **Year built** helps most (0.59 points), then the **exact location** (0.49) and a **private pool** (0.30).
- Garage spaces and the HOA fee help a little (0.15 each); view, stories, attached garage and fireplace make no measurable difference (their ranges include zero).
- **What I changed:** year built is now on the main form as an optional field, rather than hidden under "More details". The exact location would need a street address converted to coordinates (geocoding), which means sending the address to an outside service; I left that as a question for the team (see the last question at the end).

## 5. The likely price range

Each range is the estimate multiplied by two fixed numbers. Like every setting in this project, those numbers were chosen on the **validation month**, March 2026, and checked on the **test month**, April 2026, so the check uses homes that played no part in choosing them.

**Setting the numbers.** The saved model has seen March 2026 (it was trained up to March), so it cannot be used to measure errors on March. Instead I trained a separate copy with the same settings on March 2024 to February 2026, applied it to the March homes using the five inputs only, and divided each sale price by its estimate. The 10th and 90th percentiles of that ratio give the likely range (80% of March homes lie between them), and the 25th and 75th percentiles give the narrower range.

My first version used one pair of numbers for all homes. On April homes it held 79.9% of sale prices overall, but not at every price level: the Week 8 evaluation found larger errors for expensive homes, so one range is too wide for cheap homes and too narrow for expensive ones. The version in the app uses **price bands**: the March homes were split by their estimate into five equal-sized groups, and each group got its own numbers. In the chart, the April homes are split the same way, into five equal-sized bands of their estimate (Q1 the cheapest):

![Share of April sale prices inside the likely range, one range against ranges by price band](figures/08_range_coverage.png)

| Price band (estimate) | Likely range, relative to the estimate (8 in 10) | Narrower range, relative to the estimate (half) |
|---|---|---|
| below $573K | 17% below to 18% above | 7% below to 10% above |
| $573K to $780K | 13% below to 16% above | 5% below to 8% above |
| $780K to $1.0M | 15% below to 22% above | 7% below to 10% above |
| $1.0M to $1.5M | 18% below to 26% above | 8% below to 13% above |
| above $1.5M | 21% below to 36% above | 9% below to 18% above |

On April homes the ranges by price band hold **79% to 82%** of sale prices in every band (79.8% overall), and the narrower range holds 49.7% overall. The ranges reach further above the estimate than below it, partly because the model prices homes a little low in spring: in the Week 8 evaluation, its typical error in February to April was 1% to 2% too low, as rising spring prices run ahead of the training sales.

## 6. How the estimate responds to each input

A user will try changing one input at a time, so the estimate should move in a believable direction. I took the typical home in three ZIP codes with at least 500 training sales, one lower-priced (Lancaster, 93535), one in the middle (Temecula, 92592) and one higher-priced (Woodland Hills, 91367), and varied one of the four size inputs while keeping everything else fixed.

![How the estimate changes with one input, for typical homes in three ZIP codes](figures/08_response_curves.png)

- **Living area:** the estimate rises steadily, by 57%, 89% and 97% from 800 to 4,000 sq ft in the three ZIP codes.
- **Lot size:** it rises by 13%, 19% and 48% from 2,000 to 20,000 sq ft; land is worth more where prices are high.
- **Bathrooms:** it rises, strongly in the higher-priced ZIP code (57% from one to five bathrooms), with one 6% dip from three to four bathrooms in the lower-priced ZIP code.
- **Bedrooms,** with living area held fixed: in the lower-priced and middle ZIP codes, the estimate rises up to about three bedrooms and then levels off. In the higher-priced ZIP code it peaks at two bedrooms and is 7% lower at six. This is plausible: more bedrooms in the same living area means smaller rooms.
- The curves move in small steps, because the model is built from decision trees; the largest dip between neighboring living areas is 2.6%.

## 7. Takeaways and next week

1. **The app works and is honest about its accuracy:** with the five inputs, half of the estimates are within 9.1% of the sale price, and the likely range holds close to 8 in 10 sale prices at every price level.
2. **Users do not need to know ZIP codes:** the location field is searched by city name.
3. **Year built is the most useful extra question,** so it is on the main form; the exact location is next.
4. **The model reacts sensibly to each input,** including the plausible leveling off for extra bedrooms in the same space.
5. **Nothing derived from the data is committed:** the saved model and the per-ZIP summaries stay in the local, git-ignored `models/` folder and are rebuilt by a script.

**Next week (Week 10): documentation.** The task asks for a README covering the data source, preprocessing, models tested and best results, with instructions for rerunning the code and launching the app. The README already has a section on the app; Week 10 turns it into the full project write-up.

## Questions that may come up

**Why not use only the four inputs the task lists?** Without a location the model cannot tell a Lancaster home from a Woodland Hills home. The same 1,800 sq ft, 3-bedroom, 2-bathroom house on a 7,000 sq ft lot is estimated at $432,000 in Lancaster (93535) and $1,222,000 in Woodland Hills (91367), almost three times as much. A location is the least a user needs to give; everything beyond it is optional.

**How is "typical for the ZIP code" decided?** From the training sales in that ZIP code: the median for numbers, the more common answer for yes/no inputs, the most common county and city, and the median latitude and longitude.

**What about a ZIP code the model has never seen?** It is not in the list, because the model has no basis for that location. 1,503 ZIP codes have training sales; 566 of them have fewer than 25, and for those the app shows a caution. City names come from the MLS records; 18 ZIP codes have none and appear as "Unknown city", but can still be found by typing the ZIP code.

**Why are the ranges asymmetric?** Sale prices spread more above an estimate than below it, especially for expensive homes, and in spring the model tends to estimate slightly low. The ranges are read directly from the March errors, so they reflect both.

**Is the range a confidence interval for the price?** It is a statement about past performance: among March homes with similar estimates, 8 in 10 sold within this range of their estimate, and the check on April homes confirms it. It does not account for anything the model does not see, such as condition.

**Why is the estimate "for a sale in April 2026"?** One of the model's inputs is the month of sale, counted from the start of the data. A decision tree only splits on values it saw in training, so it treats any month after March 2026 exactly like the last months it saw. The estimate therefore reflects prices in spring 2026, the end of the data.

**Could the app accept a street address?** Yes, by converting the address to coordinates with a geocoding service, which would lower MdAPE by about half a point (Section 4). It sends each address to an outside provider, so I would like the team's view first.
