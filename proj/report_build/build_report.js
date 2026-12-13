const fs = require('fs');
const D = require('docx');
const { Document, Packer, Paragraph, TextRun, HeadingLevel, Table, TableRow, TableCell, WidthType, ShadingType, ImageRun,
        AlignmentType, LevelFormat, BorderStyle, PageBreak, Footer, PageNumber } = D;
const ROOT = '/home/claude/proj';
const J = f => JSON.parse(fs.readFileSync(`${ROOT}/${f}`, 'utf8'));
const R = J('reports/model_results.json'), K = J('reports/recommender_results.json'), L = J('data_clean/cleaning_log.json'), E = J('reports/eda_findings.json');
const f2 = (x, d = 3) => Number(x).toFixed(d);
const W = 9360; // content width (US Letter, 1" margins)

const body = (t, opts = {}) => new Paragraph({ spacing: { after: 120, line: 276 }, ...opts, children: Array.isArray(t) ? t : [new TextRun(t)] });
const b = t => new TextRun({ text: t, bold: true });
const h1 = t => new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun(t)] });
const h2 = t => new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun(t)] });
const bullet = t => new Paragraph({ numbering: { reference: 'bul', level: 0 }, spacing: { after: 60 }, children: Array.isArray(t) ? t : [new TextRun(t)] });
const cap = t => new Paragraph({ spacing: { after: 160 }, children: [new TextRun({ text: t, italics: true, size: 18, color: '555555' })] });
const img = (f, w, h, c) => [new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 80, after: 40 },
  children: [new ImageRun({ type: 'png', data: fs.readFileSync(`${ROOT}/reports/figures/${f}.png`), transformation: { width: w, height: h },
    altText: { title: c, description: c, name: f } })] }), cap(c)];

const border = { style: BorderStyle.SINGLE, size: 4, color: 'BBBBBB' };
const borders = { top: border, bottom: border, left: border, right: border };
function table(head, rows, widths, opts = {}) {
  const mk = (t, w, hd, i) => new TableCell({ width: { size: w, type: WidthType.DXA }, borders,
    shading: hd ? { fill: 'DCE9F8', type: ShadingType.CLEAR, color: 'auto' } : (opts.hl && opts.hl(rows_i) ? { fill: 'FFF4D6', type: ShadingType.CLEAR, color: 'auto' } : undefined),
    margins: { top: 50, bottom: 50, left: 90, right: 90 },
    children: [new Paragraph({ alignment: i > 0 && opts.num ? AlignmentType.RIGHT : AlignmentType.LEFT, children: [new TextRun({ text: String(t), bold: hd, size: 18 })] })] });
  let rows_i = -1;
  const trs = [new TableRow({ tableHeader: true, children: head.map((t, i) => mk(t, widths[i], true, i)) })];
  rows.forEach((r, ri) => { rows_i = ri; trs.push(new TableRow({ cantSplit: true, children: r.map((t, i) => mk(t, widths[i], false, i)) })); });
  return [new Table({ width: { size: widths.reduce((a, c) => a + c, 0), type: WidthType.DXA }, columnWidths: widths, rows: trs }), new Paragraph({ spacing: { after: 120 }, children: [] })];
}

// ---------- tables from results
const reg = R.regression.table.filter(r => r.Split === 'test');
const regRows = reg.map(r => [r.Model, f2(r.R2), f2(r.MSE), f2(r.RMSE), f2(r.MAE)]);
const cls = R.classification.table.filter(r => r.Split === 'test');
const clsRows = cls.map(r => [r.Model, f2(r.Accuracy), f2(r.Precision_w), f2(r.Recall_w), f2(r.F1_w), f2(r.F1_macro)]);
const rk = K.ranking;
const warm = rk.filter(r => r.Protocol.startsWith('Warm')), cold = rk.filter(r => r.Protocol.startsWith('Cold'));
const rkRows = a => a.map(r => [r.Method, f2(r.HitRate), f2(r.Precision), f2(r.MAP), f2(r.NDCG)]);
const pc = R.classification.per_class_test;
const pcRows = ['Business', 'Couples', 'Family', 'Friends', 'Solo'].map(m => [m, f2(pc[m].precision), f2(pc[m].recall), f2(pc[m]['f1-score']), String(pc[m].support)]);
const hh = R.classification.with_history_by_subgroup;

const children = [
  new Paragraph({ heading: HeadingLevel.TITLE, children: [new TextRun('Tourism Experience Analytics')] }),
  new Paragraph({ spacing: { after: 60 }, children: [new TextRun({ text: 'Classification, Prediction and Recommendation System', size: 30, color: '257DE0' })] }),
  new Paragraph({ spacing: { after: 240 }, border: { bottom: { style: BorderStyle.SINGLE, size: 8, color: '257DE0', space: 4 } },
    children: [new TextRun({ text: 'Project report  |  Domain: Tourism  |  Skills: data cleaning, EDA, visualisation, SQL, machine learning, Streamlit', size: 20, color: '555555' })] }),

  h1('1. Executive summary'),
  body(`This project turns nine relational tourism tables and an extended attraction catalog into three working models and an interactive Streamlit application. After cleaning, the dataset holds ${L.clean_rows.toLocaleString()} visits by ${L.users.toLocaleString()} travellers to 30 rated attractions in three Indonesian destinations (Bali, Malang, Yogyakarta).`),
  bullet([b('Visit-mode classification: '), new TextRun(`the selected model (LightGBM with validation-tuned class thresholds) reaches ${f2(cls.find(r => r.Model === R.classification.best).Accuracy)} test accuracy and macro-F1 ${f2(cls.find(r => r.Model === R.classification.best).F1_macro)} using location, attraction and month alone. When the traveller has earlier visits, accuracy on those travellers is ${f2(hh['has_history=1'].Accuracy)} (macro-F1 ${f2(hh['has_history=1'].F1_macro)}). The majority-class baseline is 0.406.`)]),
  bullet([b('Rating regression: '), new TextRun(`best test R² is ${f2(Math.max(...reg.map(r => r.R2)), 3)} (RMSE ${f2(Math.min(...reg.slice(1).map(r => r.RMSE)))} against a baseline RMSE of ${f2(reg[0].RMSE)}). Ratings are concentrated at 4-5 and mostly reflect the attraction itself, so individual ratings are only weakly predictable.`)]),
  bullet([b('Recommendation: '), new TextRun(`a hybrid (demographic + item-based collaborative + content-based) ranks a hidden liked attraction in the top 5 for ${f2(warm.find(r => r.Method.startsWith('Hybrid')).HitRate * 100, 1)}% of repeat travellers (popularity: ${f2(warm.find(r => r.Method === 'Popularity').HitRate * 100, 1)}%; MAP@5 ${f2(warm.find(r => r.Method.startsWith('Hybrid')).MAP)} vs ${f2(warm.find(r => r.Method === 'Popularity').MAP)}). For brand-new travellers, using only origin and visit mode lifts MAP@5 from ${f2(cold.find(r => r.Method === 'Popularity').MAP)} to ${f2(cold.find(r => r.Method.startsWith('Demographic + visit')).MAP)}.`)]),
  bullet([b('Business findings: '), new TextRun('couples (41%) and families (29%) drive demand; water parks are the family hotspot; Malang skews to friend groups; Kuta Beach is the largest under-performer (3.41 average rating, 23% rated 1-2); demand peaked in 2016 and collapsed in 2020.')]),

  h1('2. Data and cleaning'),
  body('Ten Excel files were supplied: Transaction, User, City, Country, Region, Continent, Type, Mode, Item and Updated_Item. They were joined on their identifiers into one analysis table. Every cleaning step is implemented in src/01_data_cleaning.py and logged in data_clean/cleaning_log.json.'),
  ...table(['Issue found', 'Rows affected', 'Treatment'], [
    ['"-" used as a placeholder for unknown city / country / region / continent / visit mode', `${L.city_names_unknown} city names; 19 users with region "-"`, 'Made explicit as "Unknown" / "Unspecified"; kept so no travellers are lost'],
    ['Country records named "Asia" and "Europe" (continent names used as countries)', '19 users', 'Renamed "Unspecified (Asia/Europe)"'],
    ['Missing CityId in User table', `${L.users_missing_city_before} users`, 'Set to an explicit "Unknown" city'],
    ['Missing city name in City table', '1 city', 'Set to "Unknown"'],
    ['Inconsistent casing (e.g. NIGERIA, tunisie)', `${L.city_names_case_fixed + L.country_names_case_fixed} names`, 'Converted to Title Case; short acronyms left unchanged'],
    ['User region disagrees with the Country table (Cyprus)', '1 user', 'User table kept as source of truth (consistent with its continent)'],
    ['Visit records identical in every field except TransactionId', `${L.duplicate_visits_removed.toLocaleString()} rows (7.0%)`, 'Treated as duplicate submissions and removed (also prevents train/test leakage)'],
    ['Rating outside 1-5, month outside 1-12, implausible year', '0 rows', 'Validated; no corrections needed'],
    ['Orphan foreign keys (users or attractions missing)', '0 rows', 'Validated; none found'],
    ['AttractionCityId 1, 2, 3 in Item.xlsx point to Douala, South Region and N\'Djamena (Cameroon / Chad), but the 30 attractions are named and addressed in Bali, Malang and Yogyakarta', '30 attractions', 'Re-labelled by address as Bali / Malang / Yogyakarta, Indonesia'],
    ['Updated_Item adds 1,668 attractions with text types (Museum, Temple, Market, Beach, Park) not in Type.xlsx and no ratings', '1,668 attractions', 'Mapped to Type.xlsx categories by name; used for catalog recommendations only'],
    ['Dates stored as separate year and month columns', 'all rows', 'Combined into a standard VisitDate (first of month) plus month name'],
  ], [3900, 1800, 3660]),
  body(`After cleaning: ${L.clean_rows.toLocaleString()} visits, zero missing values. Rating is kept on its original 1-5 scale as the regression target (so predictions stay interpretable) and a 0-1 scaled copy is stored in the cleaned file; numeric model inputs are standardised inside the linear model's pipeline.`),

  h1('3. Preprocessing and feature engineering'),
  bullet('Joined transaction, user, city, country, region, continent, attraction, type and mode tables into data_clean/master_transactions.csv.'),
  bullet('Categorical encoding: one-hot encoding for continent, region, country, city, attraction, attraction type and destination; categories with fewer than 30 rows are pooled into an "infrequent" bucket.'),
  bullet('Calendar features: month plus sine and cosine of month to capture seasonality.'),
  bullet('Attraction features: popularity (visit count) and mean rating, learned from training rows only. Training values are out-of-fold: a first version that used leave-one-out averages leaked each row\'s own rating and made tree models fail (XGBoost R² below zero); out-of-fold encoding fixed this.'),
  bullet('User history features: number of earlier visits, average earlier rating and share of earlier visits per mode, computed strictly from visits before the current one (no look-ahead).'),
  bullet('User profile table (data_clean/user_profiles.csv): one row per traveller with total visits, average rating, average rating and visit count per visit mode, number of attractions and types, favourite type, main mode and segment.'),
  bullet('User segmentation: K-Means (k=4) on visit count, rating behaviour, variety and mode shares.'),
  bullet('Splitting: users are grouped, so no traveller appears in more than one of train (70%), validation (15%) and test (15%).'),

  h1('4. Exploratory data analysis'),
  body([b('Who travels. '), new TextRun(`Visitors come from Australia & Oceania (29.3%), Asia (29.3%), Europe (24.6%), America (15.0%) and Africa (1.8%). The top origin countries are Australia, the United Kingdom, the United States, Indonesia and Singapore.`)]),
  ...img('01_user_geography', 600, 195, 'Figure 1 - Rated users by continent, region and country.'),
  body([b('What they like. '), new TextRun(`The average rating is ${f2(E.rating_mean, 2)}; 79% of ratings are 4 or 5 and only 6.4% are 1 or 2. Sacred Monkey Forest Sanctuary (12,369 visits), Waterbom Bali, Tegalalang Rice Terrace, Uluwatu and Tanah Lot are the most visited. Water parks, spas, caves and national parks score highest; historic sites (3.50), street markets (3.81), beaches (3.84) and waterfalls (3.90) score lowest. The differences between attraction types are statistically significant (Kruskal-Wallis p < 0.001).`)]),
  ...img('03_attraction_popularity_rating', 560, 280, 'Figure 2 - Visits and average rating for each of the 30 rated attractions.'),
  ...img('04_attraction_types', 520, 208, 'Figure 3 - Visits and average rating by attraction type.'),
  body([b('Visit mode and demographics. '), new TextRun(`Visit mode is strongly imbalanced: Couples 41.3%, Family 28.8%, Friends 20.5%, Solo 8.3%, Business 1.1%. Chi-square tests show visit mode depends significantly on every variable tested, but the associations are modest (Cramér's V: attraction type ${f2(E.cramersV_mode_vs_AttractionType, 2)}, country ${f2(E.cramersV_mode_vs_UserCountry, 2)}, destination ${f2(E.cramersV_mode_vs_AttractionCity, 2)}, continent ${f2(E.cramersV_mode_vs_UserContinent, 2)}, month ${f2(E.cramersV_mode_vs_VisitMonth, 2)}). European visitors are mostly couples (52%), Oceania visitors split between families (39%) and couples (37%), and Asian visitors travel as families (31%) far more than Europeans (21%).`)]),
  ...img('05_visit_mode_vs_continent', 560, 187, 'Figure 4 - Visit-mode distribution and mode mix by traveller continent.'),
  ...img('06_mode_by_destination_type', 560, 208, 'Figure 5 - Visit-mode mix by destination and by attraction type. Water parks are 61% family visits; Malang is 40% friends.'),
  body([b('Trends. '), new TextRun(`Visits rose from 2,876 in 2013 to 11,772 in 2016, declined steadily to 5,420 in 2019 and fell to 491 in 2020 (COVID-19). July-September are the busiest months and February, March and November the quietest. Average ratings dipped in 2017-2018 and recovered afterwards, but the post-2019 years rest on very few visits.`)]),
  ...img('07_time_trends', 600, 152, 'Figure 6 - Visits per year, seasonality and average rating per year.'),
  body([b('Engagement and outliers. '), new TextRun(`72% of travellers have a single recorded visit. A small group of heavy users (more than 5 visits, ${E.heavy_users_count} travellers, up to ${E.max_visits_user} visits) account for ${f2(E.heavy_user_share_of_visits * 100, 1)}% of all visits; they were kept because their ratings are valid. No rating outliers exist because the scale is bounded to 1-5.`)]),
  body([b('Correlations. '), new TextRun(`Spearman correlation between rating and the attraction’s average rating is ${f2(E.spearman_with_rating.AttractionAvgRating, 2)}, and with attraction popularity ${f2(E.spearman_with_rating.AttractionPopularity, 2)}; year, month and visit mode are nearly uncorrelated with rating (below 0.02). The rating is therefore driven mostly by which attraction was visited.`)]),
  body([b('Segments. '), new TextRun('K-Means found four behavioural segments: Couples-led (15,493 travellers), Family-led (8,808), Friends-led (6,665) and Explorers (2,564 repeat travellers who average 4.2 visits across 3.5 attractions). Travellers are very consistent: most repeat visitors keep the same mode, which is why travel history is so valuable for prediction.')]),

  h1('5. Modelling and evaluation'),
  h2('5.1 Regression: predicting the rating'),
  body('Features: user location, attraction, type and destination, month (with seasonality terms), visit mode, attraction popularity and out-of-fold mean rating. Models were chosen on validation RMSE; test results are shown.'),
  ...table(['Model', 'R²', 'MSE', 'RMSE', 'MAE'], regRows, [3600, 1440, 1440, 1440, 1440], { num: true }),
  body(`${R.regression.best} was selected on validation data (R² ${f2(R.regression.ablation[0].R2)}). Adding year or user history changed validation R² by less than 0.004, so they were left out of the deployed model (year cannot be used for future trips). The attraction’s own average rating is by far the most important feature. R² of about 0.11 is modest but honest: the average error is roughly 0.72 stars and the model clearly beats the baseline (RMSE ${f2(Math.min(...reg.slice(1).map(r => r.RMSE)))} vs ${f2(reg[0].RMSE)}).`),
  ...img('13_regression_results', 560, 204, 'Figure 7 - Regression test RMSE by model and predicted vs actual rating.'),
  h2('5.2 Classification: predicting the visit mode'),
  body('Because Business is only 1.1% of visits, plain accuracy is misleading (always answering "Couples" already scores 40.6%). Besides accuracy and weighted precision, recall and F1, macro-F1 is reported because it gives each mode equal weight. Eight candidates were compared. Two ways of handling imbalance were tried: balanced class weights, and training an unweighted model and then tuning class-wise decision thresholds on the validation set.'),
  ...table(['Model (test set)', 'Accuracy', 'Precision (w)', 'Recall (w)', 'F1 (w)', 'F1 (macro)'], clsRows, [3360, 1200, 1200, 1200, 1200, 1200], { num: true }),
  body(`The model with tuned thresholds achieved the best validation macro-F1 and was selected. It trades a little accuracy relative to the unweighted model (${f2(cls.find(r => r.Model === 'LightGBM (unweighted)').Accuracy)}) for much better recognition of the minority modes. Per-mode performance on the test set:`),
  ...table(['Visit mode', 'Precision', 'Recall', 'F1', 'Test visits'], pcRows, [2800, 1640, 1640, 1640, 1640], { num: true }),
  body(`Business remains very hard to predict (only 87 test visits). Permutation importance ranks the traveller’s country and city first, then attraction type. With travel history (earlier visit modes and ratings) overall test accuracy is ${f2(R.classification.with_history_test.Accuracy)} and macro-F1 ${f2(R.classification.with_history_test.F1_macro)}; for travellers who actually have earlier visits it is ${f2(hh['has_history=1'].Accuracy)} accuracy and ${f2(hh['has_history=1'].F1_macro)} macro-F1, against ${f2(hh['has_history=0'].Accuracy)} and ${f2(hh['has_history=0'].F1_macro)} for first-time visitors. Both variants are in the app.`),
  body(`A further feature, "previous visitor demographics" (the share of each attraction\u2019s training visitors by continent), was tested as an extra feature set. On validation data it raised accuracy from ${f2(R.classification.ablation[0].Accuracy)} to ${f2(R.classification.ablation[2].Accuracy)} but lowered macro-F1 from ${f2(R.classification.ablation[0].F1_macro)} to ${f2(R.classification.ablation[2].F1_macro)}, so it was not added to the deployed model (the attraction identifier already carries most of this information).`),
  ...img('15_classification_results', 600, 220, 'Figure 8 - Normalised confusion matrix (recall per mode) and test metrics for all candidates.'),
  h2('5.3 Recommendation system'),
  body(`Approaches built: popularity, demographic popularity (smoothed from continent to region to country, optionally per visit mode), item-based and user-based collaborative filtering, SVD matrix factorisation, content-based filtering on attraction type and destination, and a hybrid. Two protocols were used. Warm users (${K.warm_users.toLocaleString()} travellers with 2+ attractions): one attraction is hidden and the model ranks the rest; relevant means the hidden item was rated 4 or more. Cold start (${K.cold_users.toLocaleString()} unseen travellers): only origin and visit mode are known. With one hidden item per traveller, MAP@5 equals MRR@5. Hybrid weights were tuned on a separate validation half; the metrics below use the other half.`),
  ...table(['Warm users, K=5', 'Hit rate', 'Precision', 'MAP', 'NDCG'], rkRows(warm), [4000, 1340, 1340, 1340, 1340], { num: true }),
  ...table(['Cold start, K=5', 'Hit rate', 'Precision', 'MAP', 'NDCG'], rkRows(cold), [4000, 1340, 1340, 1340, 1340], { num: true }),
  body(`Rating-prediction error on hidden ratings (RMSE): global mean ${f2(K.rating[0].RMSE)}, item mean ${f2(K.rating[1].RMSE)}, SVD ${f2(K.rating[4].RMSE)}, item-based CF ${f2(K.rating[2].RMSE)}, user-based CF ${f2(K.rating[3].RMSE)}. Collaborative filtering barely improves on the item mean because a typical traveller has rated only one or two of the 30 attractions. The hybrid weights were demographic 0.5, item-based CF 1.0 and content 0.25. Precision@5 is low by construction (one relevant item among five slots, maximum 0.20).`),
  ...img('17_recommender_results', 600, 200, 'Figure 9 - Ranking quality of every recommender under both protocols.'),
  body([b('Catalog recommendations. '), new TextRun('The 1,668 unrated catalog attractions cannot be evaluated offline because they have no visits. The app ranks them by how well their attraction type fits travellers with the same origin and visit mode (smoothed visit share multiplied by average rating) and labels them clearly as type-based suggestions.')]),

  h1('6. Business insights and recommendations'),
  bullet([b('Package for families around water parks. '), new TextRun('61% of Waterbom Bali visitors are families and it has the best rating (4.65). Family bundles (tickets plus transfers, kids’ amenities) and Australia/Asia-focused campaigns fit this audience.')]),
  bullet([b('Fix Kuta Beach first. '), new TextRun('2,641 visits at 3.41 stars with 23% rating it 1-2 is the biggest satisfaction gap among popular attractions. Yogyakarta Palace (3.50), Seminyak Beach and Malioboro Road (both 3.81) are next. Better crowd, cleanliness and expectation-setting would lift overall satisfaction.')]),
  bullet([b('Target couples from Europe and North America. '), new TextRun('UK (55%), Canada (53%) and Netherlands (54%) visitors are mostly couples; promote sunset temples, waterfalls, rice terraces and nature walks to them.')]),
  bullet([b('Grow Malang and Yogyakarta for friend groups. '), new TextRun('Malang is 40% friends and Yogyakarta 30%, against 19% in Bali. Caves, volcanoes and national parks are friend-group hotspots but have few visits, a growth opportunity.')]),
  bullet([b('Plan capacity by season. '), new TextRun('July-September carry the most visits; February, March and November are quiet and suited to off-peak offers. December has the lowest average rating (4.06).')]),
  bullet([b('Use history to personalise. '), new TextRun('Repeat travellers keep their mode, so a first booking tells you how to market to them next time; the history model is about 25 points more accurate on such travellers.')]),
  bullet([b('Recovery strategy. '), new TextRun('Volumes are far below the 2016 peak, so recommendations and retention (only about 28% of travellers return) matter more than ever.')]),

  h1('7. Streamlit application'),
  body('Launch with: streamlit run app.py. The app has four tabs:'),
  bullet([b('Plan my trip: '), new TextRun('choose continent, region, country, city, month and (optionally) a visit mode, an attraction under consideration and your past visits and ratings. The app predicts the visit mode with a probability chart, recommends attractions with the hybrid model (the rating model shows an expected rating for each), maps them, and suggests catalog attractions in any destination country.')]),
  bullet([b('Dashboard: '), new TextRun('filters for year, visit mode and continent drive KPIs, popular attractions, type popularity vs satisfaction, a source-country map, mode mix heat maps, trends, seasonality and user segments.')]),
  bullet([b('Model performance: '), new TextRun('all comparison tables and charts.')]),
  bullet([b('About and data: '), new TextRun('data notes and limitations.')]),

  ...img('18_app_plan_my_trip', 560, 373, 'Figure 10 - "Plan my trip" tab: inputs, predicted visit mode and recommendations.'),
  ...img('19_app_dashboard', 560, 373, 'Figure 11 - Dashboard tab: filters, KPIs and attraction charts.'),

  h1('8. Limitations and next steps'),
  bullet('Every rating belongs to only 30 attractions in three Indonesian destinations. The 1,668 other catalog attractions have no ratings (and generic names), so they can only be ranked by type match.'),
  bullet('Visit mode and rating depend mostly on factors outside the data (companions, trip purpose, personal taste). Accuracy near 40% for first-time visitors and R² near 0.11 reflect that, not just model choice. Treat predictions as tendencies.'),
  bullet('Most travellers have one visit, which limits collaborative filtering. Richer data (several visits per user, coordinates, prices, text reviews) would help most.'),
  bullet('The 2020-2022 data is sparse, so trend conclusions after 2019 are weak.'),
  bullet('Removing 3,722 duplicate-looking visits is an assumption; the removal rule is one line in src/01_data_cleaning.py if you prefer to keep them.'),

  h1('9. Project files'),
  ...table(['Path', 'Content'], [
    ['data_clean/master_transactions.csv', 'Final cleaned analysis dataset (one row per visit)'],
    ['data_clean/attractions_catalog.csv, users_clean.csv, user_profiles.csv, user_segments.csv', 'Cleaned dimension tables, per-traveller profile table and segments'],
    ['data_clean/DATA_DICTIONARY.md', 'Meaning of every column and the cleaning rules'],
    ['data_clean/cleaning_log.json, tourism.db', 'Row counts for every cleaning step; SQLite copy of the clean data'],
    ['src/01_data_cleaning.py ... 04_recommender.py', 'Cleaning, EDA, regression and classification, recommendation'],
    ['src/features.py, recsys.py, common.py', 'Reusable feature engineering and recommender code'],
    ['sql/business_queries.sql', 'Seven SQL business queries'],
    ['app.py', 'Streamlit application'],
    ['models/*.joblib', 'Trained models and recommender data'],
    ['reports/', 'Figures, metric tables and this report'],
    ['Presentation (13 slides)', 'Delivered as a separate slide deck'],
    ['run_pipeline.sh, requirements.txt, README.md', 'Reproduce everything'],
  ], [4200, 5160]),
];

const doc = new Document({
  creator: 'Tourism Experience Analytics', title: 'Tourism Experience Analytics - Project Report',
  styles: {
    default: { document: { run: { font: 'Arial', size: 21 } } },
    paragraphStyles: [
      { id: 'Title', name: 'Title', basedOn: 'Normal', run: { font: 'Arial', size: 52, bold: true, color: '191919' }, paragraph: { spacing: { before: 0, after: 80 }, keepNext: true } },
      { id: 'Heading1', name: 'Heading 1', basedOn: 'Normal', next: 'Normal', quickFormat: true, run: { font: 'Arial', size: 30, bold: true, color: '1B4F8F' }, paragraph: { spacing: { before: 320, after: 120 }, keepNext: true, outlineLevel: 0 } },
      { id: 'Heading2', name: 'Heading 2', basedOn: 'Normal', next: 'Normal', quickFormat: true, run: { font: 'Arial', size: 24, bold: true, color: '333333' }, paragraph: { spacing: { before: 200, after: 80 }, keepNext: true, outlineLevel: 1 } },
    ],
  },
  numbering: { config: [{ reference: 'bul', levels: [{ level: 0, format: LevelFormat.BULLET, text: '•', alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 540, hanging: 270 } } } }] }] },
  sections: [{
    properties: { page: { size: { width: 12240, height: 15840 }, margin: { top: 1260, right: 1440, bottom: 1260, left: 1440 } } },
    footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER, children: [new TextRun({ text: 'Tourism Experience Analytics  |  page ', size: 16, color: '777777' }), new TextRun({ children: [PageNumber.CURRENT], size: 16, color: '777777' })] })] }) },
    children,
  }],
});
Packer.toBuffer(doc).then(buf => { fs.writeFileSync(`${ROOT}/reports/Tourism_Experience_Analytics_Report.docx`, buf); console.log('ok'); });
