# Data Sources, Enrichment Methodology & Integrity Report
**Project:** Tourism Cluster Explorer – Case Study 97 (*Tourist Destination Groups with a Dendrogram Viewer*)  
**Phase:** Phase 1 — Real-World Dataset Collection, Matching, Enrichment & Validation

---

## 1. Primary Dataset

- **Original Source:** Kaggle — *Travel Dataset: Guide to India's Must-See Places* (`saketk511/travel-dataset-guide-to-indias-must-see-places`)
- **Cleaned Mirror Used:** [`destinations_clean.csv`](https://github.com/devgehlot-data/india-travel-analytics-/blob/main/destinations_clean.csv)
- **Saved Locally:** [original_tourism_dataset.csv](file:///Users/parii/ml%20major%20p/data/raw/original_tourism_dataset.csv)
- **Raw Dimensions:** **323 rows × 22 columns** across 33 raw state labels and 213 raw city names.
- **Raw Data Quality Findings:**
  - `state` typo: `'Maharastra'` (20 raw rows) corrected to `'Maharashtra'`.
  - Mislabelled state: `Porbandar` (`Kirti Mandir`, `Unnamed: 0 = 212`) was erroneously tagged as `'Uttar Pradesh'` in the raw CSV and corrected to `'Gujarat'`.
  - City naming variants: `'Bangalore'` standardized to `'Bengaluru'`, `'Mysore'` to `'Mysuru'`, and `'New Delhi'` to `'Delhi'` while preserving `original_state` and `original_city` plus `cleaning_notes` for full auditability.
  - Missing values in raw CSV: `establishment_year` (131 missing), `weekly_off` (291 missing).
  - Duplicate check: 0 duplicate `(destination_name, city)` pairs; two attraction names (`City Palace` in Udaipur/Jaipur, `Wonderla Amusement Park` in Kochi/Bengaluru) represent distinct physical venues in different cities.

---

## 2. Destination Selection & Matching Scope (99 Destinations)

To meet the **80–100 destination** target without fabricating missing values or using corrupted state-level cost aggregates:

- **Tier 1 — City/Metro-Matched Core (91 destinations):** Destinations with verified city-level or immediate metro/district matches in **both** Budget Your Trip and MonthlyClimate:
  - *Exact city match in both sources (86 rows):* Agra, Amritsar, Bengaluru (incl. Bangalore), Bikaner, Chandigarh, Chennai, Delhi (incl. New Delhi), Haridwar, Hyderabad, Jaipur, Jodhpur, Kochi, Kolkata, Lucknow, Mumbai, Mysuru, Puducherry, Pune, Srinagar, Udaipur, Varanasi.
  - *Immediate metro/district climate or cost match (5 rows):* Bodh Gaya (cost exact; climate from district HQ Gaya, 12 km), Pushkar (cost exact; climate from district HQ Ajmer, 14 km), Auroville (Puducherry, 12 km), Fatehpur Sikri (Agra, 37 km), Sarnath (Varanasi, 10 km).
- **Tier 2 — Validated Gujarat & Madhya Pradesh Expansion (8 destinations):** `Sabarmati Ashram` & `Kankaria Lake` (Ahmedabad), `Gir National Park` (Junagadh), `Laxmi Vilas Palace` (Vadodara), `Kirti Mandir` (Porbandar), `Sanchi Stupa` (Bhopal), `Rajwada Palace` (Indore), and `Gwalior Fort` (Gwalior). All 8 have **exact city-level MonthlyClimate stations** and **validated, realistic Budget Your Trip state aggregates** (`gujarat` ₹2,432/day; `madhya-pradesh` ₹1,458/day from 220+ expense records), explicitly flagged as `cost_match_level = 'state_fallback'`.
- **Excluded Records (224 destinations):** Excluded rather than guessed or fabricated because:
  1. Destinations lacked a MonthlyClimate city station (e.g., Goa [14 rows], Leh [4], Darjeeling [1], Munnar [1], Jaisalmer [1], Hampi, Khajuraho, Rann of Kutch, Andaman Islands).
  2. Several Budget Your Trip state-level aggregate pages exhibited extreme outlier skew (e.g., Kerala ₹43,807/day, Himachal Pradesh ₹43,864/day, Maharashtra ₹35,841/day, Odisha ₹92,507/day, Punjab ₹66,772/day, Tamil Nadu ₹30,874/day, Rajasthan ₹25,523/day) and were **explicitly rejected** to preserve economic validity.

---

## 3. Feature-by-Feature Data Sources & Methodology

### Feature 1: `footfall_proxy` (Google Review Volume Proxy + Official Context)
- **Measurement Type:** `proxy` (derived from `reviews_lakhs * 100000`).
- **Source:** `reviews_lakhs` in the primary dataset (`original_tourism_dataset.csv`).
- **Policy:** Google review counts are **never** labeled as verified physical visitor footfall. Both `reviews_lakhs` and `footfall_source_methodology` are preserved.
- **Official Supporting Context (`https://data.tourism.gov.in/`):**
  - Downloaded *India Tourism Statistics 2026* (`India_Tourism_Statistics_2026_RowFormat_CSV.zip`, Ministry of Tourism, Government of India).
  - **Table 4.1.2 (`mot_state_tourists_2025.csv`):** Attached `state_domestic_tourists_2025` and `state_foreign_tourists_2025` strictly as state-level regional context (never assigned as attraction-level footfall).
  - **Table 4.2.3 (`mot_asi_monuments_2025_26.csv`):** Attached `official_asi_visitors_2025_26` for the **14 verified Centrally Protected Ticketed ASI Monuments** present in the dataset (`NaN` for the remaining 85 non-ASI sites so incompatible measurement scales are never mixed in `footfall_proxy`).
  - **Empirical Proxy Validation:** Across those 14 matched ASI monuments, `footfall_proxy` exhibits a **Spearman rank correlation of 0.824** with official 2025–26 ASI ticketed visitor counts, supporting Google review volume as a meaningful relative popularity proxy.

### Feature 2: `avg_daily_cost_inr` (and `avg_daily_cost_usd`)
- **Measurement Type:** `observed_city_aggregate` (91 destinations: 88 `city_exact`, 3 `metro_adjacent`) and `observed_state_aggregate` (8 destinations: `state_fallback`).
- **Source:** [Budget Your Trip – India](https://www.budgetyourtrip.com/india) (`data/raw/budgetyourtrip_india_costs.csv`, retrieved December 2026).
- **Definition:** Traveller-reported average daily expenditure per person (INR and USD), covering accommodation, meals, local transportation, and sightseeing.
- **Observed Range:** ₹1,458/day (Madhya Pradesh) to ₹7,221/day (Mumbai); mean ₹4,360.91/day.

### Feature 3: `best_season_rating` (Scale 1–10)
- **Measurement Type:** `derived` (`climate_match_level`: 94 `city_exact`, 5 `metro_adjacent`).
- **Source:** [MonthlyClimate – India](https://monthlyclimate.com/india/) (`data/raw/monthlyclimate_india_monthly.csv`, 12-month historical temperature & rainfall normals for 41 Indian cities).
- **Scoring Formula & Assumptions:**
  For each calendar month $m \in \{1, \dots, 12\}$:
  1. **Thermal Comfort ($T_m \in [0, 1]$):**
     - Optimal sightseeing mean temperature range is assumed to be **$20\text{–}24\,^\circ\text{C}$** ($T_{\text{base}, m} = 1.0$).
     - Linear cold penalty below $20\,^\circ\text{C}$: $1 - (20 - T_{\text{mean}, m}) / 16$ (floored at $0$ at $\le 4\,^\circ\text{C}$).
     - Linear heat penalty above $24\,^\circ\text{C}$: $1 - (T_{\text{mean}, m} - 24) / 11$ (floored at $0$ at $\ge 35\,^\circ\text{C}$), plus a daytime heat-stress deduction of $0.35 \times \text{clip}((\text{AvgHigh}_m - 30)/12, 0, 1)$ when average daily highs exceed $30\,^\circ\text{C}$.
  2. **Rainfall / Dryness Comfort ($R_m \in [0, 1]$):**
     - Dry conditions ($\le 15\text{ mm/month}$) score $1.0$; monsoon/wet conditions decay linearly to $0.0$ at $\ge 250\text{ mm/month}$: $\text{clip}(1 - \max(0, \text{Rainfall}_m - 15)/235, 0, 1)$.
  3. **Monthly Comfort Index:** $C_m = 0.55\,T_m + 0.45\,R_m$.
  4. **Final Score (1–10):** Combines peak-season quality (top 3 months, 40%) and all-year climatic usability (12-month mean, 60%):
     $$\text{best\_season\_rating} = 1 + 9 \times \left(0.40 \cdot \bar{C}_{\text{top 3}} + 0.60 \cdot \bar{C}_{12}\right)$$
- **Observed Range:** **5.67** (Srinagar — cold winters & wet spring) to **9.16** (Bengaluru — mild year-round plateau climate).

### Feature 4: `distance_from_nearest_airport_km`
- **Measurement Type:** `derived`.
- **Airport Source:** [OurAirports Open Data](https://ourairports.com/data/) (`airports.csv`, filtered to `iso_country == 'IN'`, `scheduled_service == 'yes'`, non-null `iata_code`, and types `large_airport`/`medium_airport`/`small_airport`, yielding **116** operational scheduled commercial airports in `data/raw/ourairports_india.csv`).
- **Destination Coordinates:** Retrieved via Wikipedia Geosearch API and OpenStreetMap Nominatim (`data/raw/destination_coordinates.csv`), audited against city centroids (99/99 `attraction_exact`).
- **Calculation:** Great-circle Haversine distance ($R = 6371.0\text{ km}$) between each attraction's `(latitude, longitude)` and the closest airport in the 116-airport set.
- **Observed Range:** **4.33 km** to **198.75 km** (Junagarh Fort, Bikaner → Jodhpur Airport `JDH`, because Nal Airport `BKB` is flagged `scheduled_service = 'no'` in OurAirports).

---

## 4. Known Limitations

1. **Popularity Proxy Bias:** Google review volume favors urban, digitally connected, domestic-smartphone-accessible attractions over remote heritage or religious sites (though validated at $\rho = 0.824$ on ASI monuments).
2. **City-Level Cost Granularity:** Budget Your Trip reports daily traveller costs at the city (or state) level rather than per individual monument; attractions within the same city share the city's daily expenditure estimate (while preserving `entrance_fee_inr` separately).
3. **Geodesic vs. Road Distance:** Haversine distance measures straight-line air kilometres rather than driving distance or travel time (notably in mountain or island terrain).
4. **Urban Metro Skew in Primary Coverage:** Requiring verified city-level matches in both Budget Your Trip and MonthlyClimate naturally concentrates the 99 destinations in major cities and established tourist hubs (33 cities across 16 states/UTs), excluding remote hill stations and islands lacking MonthlyClimate normals.
5. **Regional Airfields:** OurAirports flags newly opened airports (`NMI` Navi Mumbai, `HDO` Hindon) as scheduled commercial airports while flagging intermittent UDAN airstrips (`BKB` Nal/Bikaner) as non-scheduled, affecting nearest-airport distances for nearby sites.
