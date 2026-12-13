# Tourism Experience Analytics

Classification, prediction and recommendation system for tourism data (visit-mode prediction, rating prediction,
personalised attraction recommendations) with a Streamlit app.

## Quick start
```bash
pip install -r requirements.txt
streamlit run app.py          # trained models are already in models/
```
Re-create everything from the raw Excel files (about 5 minutes on 2 CPU cores):
```bash
./run_pipeline.sh             # cleaning -> EDA -> models -> recommender
```

## Layout
| Path | What it is |
|---|---|
| `data_raw/` | The 10 original Excel files (Item.xlsx is superseded by Updated_Item.xlsx) |
| `data_clean/` | `master_transactions.csv` (final cleaned dataset), catalog, users, `user_profiles.csv`, segments, `tourism.db` (SQLite), `cleaning_log.json`, `DATA_DICTIONARY.md` |
| `src/01_data_cleaning.py` | Cleaning, merging, standardising (every fix is logged) |
| `src/02_eda.py` | Statistics and 12 charts -> `reports/figures/` |
| `src/03_models.py` | Rating regression + visit-mode classification (comparison, ablations, saved models) |
| `src/04_recommender.py` | Recommender build and evaluation (warm and cold-start protocols) |
| `src/features.py`, `src/recsys.py` | Reusable feature engineering and recommender code (also used by the app) |
| `sql/business_queries.sql` | Seven business queries on `tourism.db` |
| `app.py` | Streamlit app (Plan my trip / Dashboard / Model performance / About) |APP link --> https://ian3kotcsag9jpvy9v7jws.streamlit.app/
| `models/` | Trained models (`*.joblib`) |
| `reports/` | Project report (.docx), metric tables (csv/json), figures |

## Results (test sets, user-grouped split)
* Rating regression: LightGBM R2 0.110, RMSE 0.919 (baseline 0.974).
* Visit-mode classification: LightGBM + tuned thresholds, accuracy 0.399, macro-F1 0.300 from location/attraction/month only
  (majority baseline 0.406 / 0.116); with travel history 0.525 / 0.413 (0.699 / 0.610 for travellers who have earlier visits).
* Recommendation: hybrid Hit@5 0.816, MAP@5 0.562 for repeat travellers (popularity 0.784 / 0.495).

## Data notes
* Only the 30 attractions in Bali, Malang and Yogyakarta have visits and ratings; the other 1,668 catalog attractions are
  recommended by type match only.
* `AttractionCityId` 1/2/3 of the 30 rated attractions point to Cameroon/Chad in City.xlsx; they were re-labelled by address
  to Bali/Malang/Yogyakarta (Indonesia).
* 3,722 visits identical in all fields except TransactionId were removed as duplicates.
