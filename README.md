# Tourism Cluster Explorer – Case Study 97
**Tourist Destination Groups with a Dendrogram Viewer**

An end-to-end unsupervised Machine Learning and Streamlit analytics project that groups **99 real-world Indian tourist destinations** using **Agglomerative Hierarchical Clustering (Ward linkage, Euclidean distance)** across four enriched quantitative dimensions.

**Live Streamlit App:** [https://tourism-cluster-explorer-4pc9t8onf7aapeo2havduk.streamlit.app/](https://tourism-cluster-explorer-4pc9t8onf7aapeo2havduk.streamlit.app/)

---

## Technology Stack

- **Data Processing & Analysis:** Python, Pandas, NumPy
- **Machine Learning & Clustering:** Scikit-learn (`AgglomerativeClustering`, `StandardScaler`, `silhouette_score`), SciPy (`linkage`, `dendrogram`, `fcluster`)
- **Visualization:** Matplotlib, Seaborn
- **Web Dashboard:** Streamlit
- **Reporting & Notebooks:** Jupyter Notebook, ReportLab (PDF)

---

## Project Structure

```text
Tourism-Cluster-Explorer/
├── data/
│   ├── raw/
│   │   ├── original_tourism_dataset.csv
│   │   ├── budgetyourtrip_india_costs.csv
│   │   ├── monthlyclimate_india_monthly.csv
│   │   ├── ourairports_india.csv
│   │   ├── destination_coordinates.csv
│   │   ├── mot_state_tourists_2025.csv
│   │   └── mot_asi_monuments_2025_26.csv
│   └── processed/
│       ├── tourism_enriched.csv
│       ├── data_dictionary.csv
│       └── data_sources.md
├── notebooks/
│   ├── data_enrichment.ipynb
│   └── Tourist_Destination_Clustering.ipynb
├── outputs/
│   ├── dendrogram.png
│   ├── cluster_results_3.csv
│   ├── cluster_results_4.csv
│   ├── cluster_results_5.csv
│   └── evaluation_results.csv
├── report/
│   └── Tourism_Clustering_Report.pdf
├── app.py
├── ml_pipeline.py
├── requirements.txt
└── README.md
```

---

## Installation Instructions

1. Clone the repository:
   ```bash
   git clone https://github.com/Parii22/tourism-cluster-explorer.git
   cd tourism-cluster-explorer
   ```
2. Create and activate a virtual environment:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate  # On Windows: .venv\Scripts\activate
   ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

---

## How to Run Locally

### 1. Run the ML Pipeline Exports (Optional — outputs already included)
```bash
python3 ml_pipeline.py
```

### 2. Run the Jupyter Notebooks
```bash
jupyter notebook notebooks/Tourist_Destination_Clustering.ipynb
```
Or inspect `notebooks/data_enrichment.ipynb` for the complete Phase 1 data enrichment pipeline.

### 3. Run the Streamlit Dashboard
```bash
streamlit run app.py
```

---

## Deploying to Streamlit Community Cloud

**Live Deployment:** [https://tourism-cluster-explorer-4pc9t8onf7aapeo2havduk.streamlit.app/](https://tourism-cluster-explorer-4pc9t8onf7aapeo2havduk.streamlit.app/)

1. Push this entire project directory to a public (or connected private) GitHub repository.
2. Sign in to [Streamlit Community Cloud](https://share.streamlit.io/) with your GitHub account.
3. Click **New app**, select your repository and branch (`main`), and set **Main file path** to `app.py`.
4. Ensure `requirements.txt` and `data/processed/tourism_enriched.csv` + `data/processed/data_dictionary.csv` are committed to the repository.
5. Click **Deploy**.

---

## Dataset Sources & Limitations

- **Primary Dataset:** Kaggle *Travel Dataset: Guide to India's Must-See Places* (`destinations_clean.csv`, 323 raw records → 99 reliably matched destinations).
- **Daily Expenditure:** [Budget Your Trip – India](https://www.budgetyourtrip.com/india) (city-level for 91 destinations, validated Gujarat/MP state-level fallback for 8 destinations).
- **Climate Normals:** [MonthlyClimate – India](https://monthlyclimate.com/india/) (used to compute a transparent 1–10 `best_season_rating`).
- **Airport Coordinates:** [OurAirports Open Data](https://ourairports.com/data/) (`airports.csv` filtered to 116 scheduled Indian commercial IATA airports) combined with Wikipedia/Nominatim attraction coordinates.
- **Official Context:** [Ministry of Tourism India (`data.tourism.gov.in`)](https://data.tourism.gov.in/) *India Tourism Statistics 2026* Tables 4.1.2 (state tourist visits) and 4.2.3 (ASI ticketed monument visitors, validating Google review volume as a popularity proxy at Spearman ρ = 0.824 across 14 matched monuments).

**Footfall Proxy Explanation:**
- We use Google review counts (`reviews_lakhs × 100,000`, stored as `footfall_proxy`) as a proxy for destination popularity because verified attraction-level tourist footfall data was not consistently available. Review counts are not actual visitor numbers.

**Key Limitations:**
- Google review counts are a popularity proxy rather than actual physical visitor counts.
- Daily cost reflects city/state traveller averages rather than attraction-specific spending.
- Airport proximity uses straight-line Haversine distance rather than road travel time.
- Requiring verified matches across both Budget Your Trip and MonthlyClimate concentrates the 99 destinations in major tourist cities/hubs.
