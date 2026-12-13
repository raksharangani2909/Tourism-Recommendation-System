-- Business questions answered with SQL on data_clean/tourism.db (SQLite).
-- Run:  sqlite3 data_clean/tourism.db < sql/business_queries.sql
.headers on
.mode column

-- 1. Hotspots: most visited attractions with their average rating
SELECT Attraction, AttractionCity, COUNT(*) AS visits, ROUND(AVG(Rating),2) AS avg_rating
FROM visits GROUP BY Attraction, AttractionCity ORDER BY visits DESC LIMIT 10;

-- 2. Under-performers: popular attractions (>=500 visits) with the lowest ratings
SELECT Attraction, COUNT(*) AS visits, ROUND(AVG(Rating),2) AS avg_rating,
       ROUND(100.0*SUM(Rating<=2)/COUNT(*),1) AS pct_rated_1_2
FROM visits GROUP BY Attraction HAVING visits >= 500 ORDER BY avg_rating ASC LIMIT 5;

-- 3. Top source markets (countries) and what they prefer to do
SELECT UserCountry, COUNT(*) AS visits,
       ROUND(100.0*SUM(VisitModeName='Family')/COUNT(*),1)  AS pct_family,
       ROUND(100.0*SUM(VisitModeName='Couples')/COUNT(*),1) AS pct_couples
FROM visits GROUP BY UserCountry ORDER BY visits DESC LIMIT 10;

-- 4. Visit-mode mix by attraction type (for targeted packages)
SELECT AttractionType, COUNT(*) AS visits,
       ROUND(100.0*SUM(VisitModeName='Family')/COUNT(*),1)  AS pct_family,
       ROUND(100.0*SUM(VisitModeName='Couples')/COUNT(*),1) AS pct_couples,
       ROUND(100.0*SUM(VisitModeName='Friends')/COUNT(*),1) AS pct_friends,
       ROUND(100.0*SUM(VisitModeName='Solo')/COUNT(*),1)    AS pct_solo
FROM visits GROUP BY AttractionType HAVING visits >= 300 ORDER BY pct_family DESC;

-- 5. Seasonality: visits and satisfaction by month
SELECT VisitMonth, COUNT(*) AS visits, ROUND(AVG(Rating),2) AS avg_rating
FROM visits GROUP BY VisitMonth ORDER BY VisitMonth;

-- 6. Retention proxy: share of travellers with 2+ recorded visits, by continent
SELECT UserContinent, COUNT(*) AS travellers,
       ROUND(100.0*SUM(n>=2)/COUNT(*),1) AS pct_repeat
FROM (SELECT UserId, UserContinent, COUNT(*) AS n FROM visits GROUP BY UserId, UserContinent)
GROUP BY UserContinent ORDER BY pct_repeat DESC;

-- 7. Year-on-year demand by destination
SELECT VisitYear, AttractionCity, COUNT(*) AS visits
FROM visits GROUP BY VisitYear, AttractionCity ORDER BY VisitYear, AttractionCity;
