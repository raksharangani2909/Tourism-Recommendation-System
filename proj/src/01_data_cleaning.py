"""
Step 1 - Data cleaning, transformation and consolidation.

Reads the 10 raw Excel files, repairs data-quality problems, builds
  * data_clean/master_transactions.csv  (one row per visit, all dimensions joined)
  * data_clean/attractions_catalog.csv  (all 1,698 attractions, with location + type)
  * data_clean/users_clean.csv
  * data_clean/tourism.db               (SQLite copy of the clean tables, for SQL)
  * data_clean/cleaning_log.json        (every fix and its row count)
"""
import json
import sqlite3
import pandas as pd
from common import RAW, CLEAN, MODE_ORDER

log = {}

# ------------------------------------------------------------------ load
T = pd.read_excel(RAW / "Transaction.xlsx")
U = pd.read_excel(RAW / "User.xlsx")
City = pd.read_excel(RAW / "City.xlsx")
Country = pd.read_excel(RAW / "Country.xlsx")
Region = pd.read_excel(RAW / "Region.xlsx")
Continent = pd.read_excel(RAW / "Continent.xlsx")
Mode = pd.read_excel(RAW / "Mode.xlsx")
Type = pd.read_excel(RAW / "Type.xlsx")
Item = pd.read_excel(RAW / "Updated_Item.xlsx")      # superset of Item.xlsx (30 -> 1,698 rows)
Item_old = pd.read_excel(RAW / "Item.xlsx")
log["raw_rows"] = dict(transactions=len(T), users=len(U), cities=len(City), attractions_updated=len(Item),
                       attractions_original=len(Item_old))

# ------------------------------------------------------------------ lookups
# '-' is the dataset's placeholder for "unknown"; make it explicit.
def unknown(s, label="Unknown"):
    s = s.astype("string").str.strip()
    return s.where(~s.isin(["-", "", "nan", "<NA>"]) & s.notna(), label)

def normalise_case(s):
    """Fix inconsistent casing ('NIGERIA', 'tunisie') -> Title Case; short acronyms (<=4 chars) are left alone."""
    s = s.astype("string")
    bad = s.notna() & (((s == s.str.upper()) & (s.str.len() > 4)) | ((s == s.str.lower()) & (s != "-")))
    return s.where(~bad, s.str.title()), int(bad.sum())

City["CityName"] = unknown(City["CityName"])
City["CityName"], log["city_names_case_fixed"] = normalise_case(City["CityName"])
log["city_names_unknown"] = int((City["CityName"] == "Unknown").sum())     # '-' placeholders + 1 null

Country["Country"] = unknown(Country["Country"])
Country["Country"], log["country_names_case_fixed"] = normalise_case(Country["Country"])
Region["Region"] = unknown(Region["Region"])
Continent["Continent"] = unknown(Continent["Continent"])

# Country rows 62 and 120 are literally named "Asia" / "Europe" (region 0): continent-level
# placeholders where the real country is unknown.
placeholder_countries = Country[Country["Country"].isin(["Asia", "Europe", "Africa", "America"])]
log["placeholder_countries"] = placeholder_countries["Country"].tolist()
Country["Country"] = Country["Country"].where(~Country["CountryId"].isin(placeholder_countries["CountryId"]),
                                              "Unspecified (" + Country["Country"] + ")")
Region.loc[Region["RegionId"] == 0, "Region"] = "Unspecified"

# ------------------------------------------------------------------ users
U = U.copy()
log["users_missing_city_before"] = int(U["CityId"].isna().sum())
U["CityId"] = U["CityId"].fillna(-1).astype(int)       # -1 = city not recorded
City = pd.concat([City, pd.DataFrame({"CityId": [-1], "CityName": ["Unknown"], "CountryId": [0]})], ignore_index=True)

# hierarchy consistency checks (user continent/region vs country table)
chk = U.merge(Country, on="CountryId", how="left", suffixes=("", "_ctry"))
log["users_region_mismatch_country_table"] = int((chk["RegionId"] != chk["RegionId_ctry"]).sum())
log["users_region_unspecified"] = int((U["RegionId"] == 0).sum())
# The User table is treated as the source of truth for continent / region (it is internally consistent
# with the continent id; the single Cyprus mismatch is a Country-table region choice).

U = (U.merge(Continent, on="ContinentId", how="left")
       .merge(Region[["RegionId", "Region"]], on="RegionId", how="left")
       .merge(Country[["CountryId", "Country"]], on="CountryId", how="left")
       .merge(City[["CityId", "CityName"]], on="CityId", how="left"))
U = U.rename(columns={"Continent": "UserContinent", "Region": "UserRegion", "Country": "UserCountry",
                      "CityName": "UserCity"})
U["UserCity"] = U["UserCity"].fillna("Unknown")
U.to_csv(CLEAN / "users_clean.csv", index=False)

# ------------------------------------------------------------------ transactions
T = T.copy()
n0 = len(T)
# type / range validation
bad_rating = ~T["Rating"].between(1, 5)
bad_month = ~T["VisitMonth"].between(1, 12)
bad_year = ~T["VisitYear"].between(2000, 2026)
log["invalid_rating_rows"] = int(bad_rating.sum())
log["invalid_month_rows"] = int(bad_month.sum())
log["invalid_year_rows"] = int(bad_year.sum())
T = T[~(bad_rating | bad_month | bad_year)]

# Rows identical in every field except TransactionId are treated as duplicate submissions.
key = ["UserId", "VisitYear", "VisitMonth", "VisitMode", "AttractionId", "Rating"]
dups = T.duplicated(key, keep="first")
log["duplicate_visits_removed"] = int(dups.sum())
T = T[~dups]

# orphan check (foreign keys)
log["transactions_without_user"] = int((~T["UserId"].isin(U["UserId"])).sum())
log["transactions_without_attraction"] = int((~T["AttractionId"].isin(Item["AttractionId"])).sum())

# standard date format
T["VisitDate"] = pd.to_datetime(dict(year=T["VisitYear"], month=T["VisitMonth"], day=1))
T["VisitMonthName"] = T["VisitDate"].dt.strftime("%b")

mode_map = dict(zip(Mode["VisitModeId"], Mode["VisitMode"]))
T["VisitModeName"] = T["VisitMode"].map(mode_map)
log["transactions_unknown_mode"] = int(T["VisitModeName"].isna().sum() + (T["VisitMode"] == 0).sum())

# Rating scaled to 0-1 (min-max) for models that benefit from scaling; the raw 1-5 rating is kept.
T["Rating_scaled"] = (T["Rating"] - 1) / 4

# ------------------------------------------------------------------ attractions catalog
# 1. Type: the 30 rated attractions use numeric ids (Type.xlsx); the 1,668 added ones use free text.
type_map = dict(zip(Type["AttractionTypeId"], Type["AttractionType"]))
name_to_type = {   # generic catalog category -> Type.xlsx label (by name prefix)
    "Beach": "Beaches", "Market": "Flea & Street Markets",
}
prefix_rules = {
    "History Museum": "History Museums",
    "Art Gallery": "Speciality Museums", "Cultural Heritage Center": "Speciality Museums",
    "Science Museum": "Speciality Museums",
    "National Park": "National Parks",
    "Botanical Garden": "Nature & Wildlife Areas", "Eco Park": "Nature & Wildlife Areas",
    "Wildlife Reserve": "Nature & Wildlife Areas",
    "Ancient Temple": "Religious Sites", "Cathedral": "Religious Sites",
    "Grand Mosque": "Religious Sites", "Sacred Shrine": "Religious Sites",
}
Item = Item.copy()
Item["rated_original"] = Item["AttractionId"].isin(Item_old["AttractionId"])

def resolve_type(row):
    t = row["AttractionTypeId"]
    if str(t).strip().isdigit():
        return type_map[int(t)]
    prefix = str(row["Attraction"]).split(" - ")[0].strip()
    return prefix_rules.get(prefix, name_to_type.get(str(t).strip(), str(t).strip()))

Item["AttractionType"] = Item.apply(resolve_type, axis=1)
Item["AttractionTypeGroup"] = Item["AttractionType"]
log["catalog_text_types_mapped"] = int((~Item["AttractionTypeId"].astype(str).str.isdigit()).sum())
inv_type = {v: k for k, v in type_map.items()}
Item["AttractionTypeId"] = Item["AttractionType"].map(inv_type).astype("Int64")
log["catalog_unmapped_types"] = int(Item["AttractionTypeId"].isna().sum())

# 2. Location. IMPORTANT: for the 30 rated attractions AttractionCityId 1/2/3 points to
#    Douala / South Region / N'Djamena in City.xlsx, but their names and addresses are
#    Bali / Malang / Yogyakarta (Indonesia). The address is the reliable source, so the three
#    ids are re-labelled for these 30 rows only.
indo = {1: "Bali", 2: "Malang", 3: "Yogyakarta"}
cityname = dict(zip(City["CityId"], City["CityName"]))
ctry_of_city = dict(zip(City["CityId"], City["CountryId"]))
ctry_name = dict(zip(Country["CountryId"], Country["Country"]))
ctry_region = dict(zip(Country["CountryId"], Country["RegionId"]))
reg_name = dict(zip(Region["RegionId"], Region["Region"]))
reg_cont = dict(zip(Region["RegionId"], Region["ContinentId"]))
cont_name = dict(zip(Continent["ContinentId"], Continent["Continent"]))

def locate(row):
    if row["rated_original"]:
        cid = 101  # Indonesia
        city = indo[row["AttractionCityId"]]
    else:
        city = cityname.get(row["AttractionCityId"], "Unknown")
        cid = ctry_of_city.get(row["AttractionCityId"], 0)
    rid = ctry_region.get(cid, 0)
    return pd.Series({"AttractionCity": city, "AttractionCountry": ctry_name.get(cid, "Unknown"),
                      "AttractionRegion": reg_name.get(rid, "Unknown"),
                      "AttractionContinent": cont_name.get(reg_cont.get(rid, 0), "Unknown")})
Item = pd.concat([Item, Item.apply(locate, axis=1)], axis=1)
log["catalog_unknown_location"] = int((Item["AttractionCountry"] == "Unknown").sum())
log["catalog_duplicate_names"] = int(Item["Attraction"].duplicated().sum())
Item["Attraction"] = Item["Attraction"].str.strip()
Item["AttractionAddress"] = Item["AttractionAddress"].str.strip()
Item["Attraction_Display"] = Item["Attraction"]
cat = Item[["AttractionId", "Attraction", "AttractionType", "AttractionTypeId", "AttractionCity",
            "AttractionCountry", "AttractionRegion", "AttractionContinent", "AttractionAddress",
            "rated_original"]].rename(columns={"rated_original": "HasRatings"})
cat.to_csv(CLEAN / "attractions_catalog.csv", index=False)

# ------------------------------------------------------------------ master table
M = (T.merge(U.drop(columns=[]), on="UserId", how="left")
       .merge(cat, on="AttractionId", how="left"))
M = M.rename(columns={"AttractionType": "AttractionType", "AttractionCity": "AttractionCity"})
cols = ["TransactionId", "UserId", "VisitYear", "VisitMonth", "VisitMonthName", "VisitDate", "VisitMode",
        "VisitModeName", "AttractionId", "Attraction", "AttractionTypeId", "AttractionType", "AttractionCity",
        "AttractionCountry", "AttractionAddress", "Rating", "Rating_scaled", "ContinentId", "RegionId",
        "CountryId", "CityId", "UserContinent", "UserRegion", "UserCountry", "UserCity"]
M = M[cols].sort_values(["VisitDate", "TransactionId"]).reset_index(drop=True)
log["master_nulls_after_cleaning"] = int(M.isna().sum().sum())
log["clean_rows"] = len(M)
log["rows_removed_total"] = n0 - len(M)
M.to_csv(CLEAN / "master_transactions.csv", index=False)

# ------------------------------------------------------------------ SQLite copy (SQL deliverable)
with sqlite3.connect(CLEAN / "tourism.db") as con:
    M.assign(VisitDate=M["VisitDate"].dt.strftime("%Y-%m-%d")).to_sql("visits", con, if_exists="replace", index=False)
    U.to_sql("users", con, if_exists="replace", index=False)
    cat.to_sql("attractions", con, if_exists="replace", index=False)

log["users"] = len(U)
log["attractions_rated"] = int(cat["HasRatings"].sum())
log["attractions_total"] = len(cat)
(CLEAN / "cleaning_log.json").write_text(json.dumps(log, indent=2, default=str))
print(json.dumps(log, indent=2, default=str))
print(M.head(3).T)
