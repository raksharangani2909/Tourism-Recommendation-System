# Data dictionary

## master_transactions.csv (final cleaned dataset, 49,208 rows, one row per visit)
| Column | Description |
|---|---|
| TransactionId | Visit identifier (unique) |
| UserId | Traveller identifier |
| VisitYear, VisitMonth | Year (2013-2022) and month (1-12) of the visit |
| VisitMonthName | Three-letter month name |
| VisitDate | Standard date (first day of the visit month, YYYY-MM-DD) |
| VisitMode, VisitModeName | Mode id and name (Business, Couples, Family, Friends, Solo) |
| AttractionId, Attraction | Attraction id and name |
| AttractionTypeId, AttractionType | Type id and label (Type.xlsx) |
| AttractionCity, AttractionCountry | Destination (Bali, Malang, Yogyakarta; Indonesia) - corrected from address |
| AttractionAddress | Street address as supplied |
| Rating | Rating 1-5 (regression target) |
| Rating_scaled | Min-max scaled rating, (Rating - 1) / 4 |
| ContinentId, RegionId, CountryId, CityId | Traveller origin ids (CityId -1 = not recorded) |
| UserContinent, UserRegion, UserCountry, UserCity | Traveller origin names ("Unknown" / "Unspecified" where the source had "-") |

## attractions_catalog.csv (1,698 rows)
AttractionId, Attraction, AttractionType(+Id), AttractionCity, AttractionCountry, AttractionRegion, AttractionContinent,
AttractionAddress, HasRatings (True for the 30 attractions that have visits).

## users_clean.csv (33,530 rows)
UserId plus continent / region / country / city ids and names.

## user_profiles.csv (33,008 travellers with visits)
One row per traveller: origin, total_visits, avg_rating, rating_std, n_attractions, n_attraction_types, first_year, last_year,
visits_<mode> and avg_rating_<mode> for each of the five modes (empty = never travelled in that mode), main_mode,
favourite_type, SegmentLabel.

## user_segments.csv
K-Means (k=4) features and the segment label per traveller.

## Modelling features (built in src/features.py, not stored)
month, month_sin, month_cos, AttractionPopularity (visit count), AttractionAvgRating (out-of-fold mean rating),
prev_visits, prev_avg_rating, prev_share_<mode> (computed from earlier visits only), one-hot encodings of origin and attraction fields.

## Cleaning rules
See cleaning_log.json for counts. In short: "-" becomes "Unknown"/"Unspecified"; casing standardised; duplicate visits removed
(identical except TransactionId); the 30 rated attractions re-labelled to Indonesian cities from their addresses; the 1,668 catalog
attractions with text types mapped to Type.xlsx categories.
