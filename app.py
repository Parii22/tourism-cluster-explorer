"""TOURISM CLUSTER EXPLORER — Interactive Streamlit Application (Case Study 97)."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st

import ml_pipeline as mlp

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "processed" / "tourism_enriched.csv"
DICT_PATH = BASE_DIR / "data" / "processed" / "data_dictionary.csv"
REPORT_PDF_PATH = BASE_DIR / "report" / "Tourism_Clustering_Report.pdf"

st.set_page_config(
    page_title="Tourism Cluster Explorer",
    page_icon="🧭",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Tourism-board analytics aesthetic (clean typography, teal & slate palette, subtle cards)
st.markdown(
    """
    <style>
    .main { background-color: #F8FAFC; }
    .hero-banner {
        background: linear-gradient(120deg, #0F172A 0%, #0F766E 65%, #115E59 100%);
        padding: 1.5rem 1.8rem;
        border-radius: 12px;
        color: #FFFFFF;
        margin-bottom: 1.2rem;
        box-shadow: 0 4px 14px rgba(15, 23, 42, 0.08);
    }
    .hero-banner h1 { margin: 0; font-size: 1.85rem; letter-spacing: 0.03em; color: #FFFFFF; }
    .hero-banner p { margin: 0.35rem 0 0 0; font-size: 0.98rem; color: #CCFBF1; }
    .kpi-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-left: 4px solid #0F766E;
        border-radius: 10px;
        padding: 0.9rem 1.1rem;
        box-shadow: 0 1px 4px rgba(15, 23, 42, 0.04);
    }
    .kpi-label { font-size: 0.78rem; color: #64748B; text-transform: uppercase; letter-spacing: 0.05em; font-weight: 600; }
    .kpi-value { font-size: 1.45rem; color: #0F172A; font-weight: 700; margin-top: 0.15rem; }
    .kpi-sub { font-size: 0.78rem; color: #475569; margin-top: 0.15rem; }
    .strategy-card {
        background: #FFFFFF;
        border: 1px solid #CBD5E1;
        border-top: 4px solid #0F766E;
        border-radius: 10px;
        padding: 1.05rem 1.2rem;
        margin-bottom: 0.9rem;
    }
    .section-tag {
        display: inline-block;
        background: #CCFBF1;
        color: #115E59;
        font-size: 0.74rem;
        font-weight: 700;
        padding: 0.18rem 0.55rem;
        border-radius: 999px;
        margin-bottom: 0.4rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def load_all_artifacts():
    """Load enriched dataset, data dictionary, and run genuine Ward clustering for k=3,4,5."""
    df = mlp.load_enriched_data(DATA_PATH)
    data_dict = pd.read_csv(DICT_PATH)
    x_scaled, _ = mlp.scale_features(df, mlp.FEATURES)
    z = mlp.compute_linkage_matrix(x_scaled, method="ward", metric="euclidean")
    eval_df = mlp.evaluate_configurations(df, x_scaled, z, k_values=(3, 4, 5))

    assignments: dict[int, pd.DataFrame] = {}
    summaries: dict[int, pd.DataFrame] = {}
    silhouettes: dict[int, float] = {}
    for k in (3, 4, 5):
        labels, sil, _ = mlp.fit_hierarchical_clustering(x_scaled, z, k)
        assigned_df, summary_df = mlp.assign_cluster_results(df, labels, mlp.FEATURES)
        assignments[k] = assigned_df
        summaries[k] = summary_df
        silhouettes[k] = sil

    best_k = int(eval_df.loc[eval_df["silhouette_score"].idxmax(), "n_clusters"])
    return df, data_dict, x_scaled, z, eval_df, assignments, summaries, silhouettes, best_k


def kpi_box(label: str, value: str, sub: str = "") -> None:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-sub">{sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    try:
        df, data_dict, _, z, eval_df, assignments, summaries, silhouettes, best_k = load_all_artifacts()
    except Exception as exc:
        st.error(f"Unable to initialize Tourism Cluster Explorer pipeline: {exc}")
        st.stop()

    # Header banner
    st.markdown(
        """
        <div class="hero-banner">
            <h1>TOURISM CLUSTER EXPLORER</h1>
            <p>Tourist Destination Groups with a Dendrogram Viewer &bull; Case Study 97 &bull; India Tourism Analytics</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Sidebar navigation & interactive cluster cut slider
    with st.sidebar:
        st.header("Explorer Controls")
        selected_k = st.slider(
            "Select Number of Clusters (k)",
            min_value=3,
            max_value=5,
            value=best_k,
            step=1,
            help="Dynamically cuts the Ward hierarchical dendrogram and updates cluster groups, metrics, and promotion strategies.",
        )
        st.caption(
            f"Active Silhouette Score (k={selected_k}): **{silhouettes[selected_k]:.4f}** "
            f"(Peak numerical score at k={best_k}: {silhouettes[best_k]:.4f})"
        )
        st.divider()
        section = st.radio(
            "Dashboard Sections",
            [
                "A. Overview",
                "B. Dataset Explorer",
                "C. Exploratory Data Analysis",
                "D. Dendrogram Viewer",
                "E. Cluster Analysis",
                "F. Cluster Comparison",
                "G. Tourism Promotion Strategy",
                "H. Downloads",
            ],
        )
        st.divider()
        st.caption("Algorithm: Agglomerative Hierarchical Clustering (Ward Linkage, Euclidean Distance, StandardScaler).")

    active_df = assignments[selected_k]
    active_summary = summaries[selected_k]

    # ------------------------------------------------------------------ A. OVERVIEW
    if section == "A. Overview":
        st.subheader("A. Project Overview")
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            kpi_box("Total Destinations", f"{len(df)}", f"{df['city'].nunique()} cities across {df['state'].nunique()} states/UTs")
        with c2:
            kpi_box("Clustering Features", f"{len(mlp.FEATURES)}", "Footfall proxy, cost, season, airport dist.")
        with c3:
            kpi_box("Algorithm", "Ward Linkage", "Agglomerative Hierarchical (Euclidean)")
        with c4:
            kpi_box(f"Silhouette (k={selected_k})", f"{silhouettes[selected_k]:.4f}", f"Best numerical k={best_k} ({silhouettes[best_k]:.4f})")

        st.markdown("")
        col_left, col_right = st.columns([1.25, 1])
        with col_left:
            st.markdown("#### Introduction & Problem Statement")
            st.write(
                "India's tourist destinations span iconic heritage monuments, cosmopolitan hubs, budget-friendly cultural circuits, "
                "and regional destinations with varying connectivity and climate profiles. Grouping destinations manually by state or category "
                "ignores multi-dimensional traveller realities such as daily travel cost, demand volume, seasonal comfort, and airport access."
            )
            st.markdown("#### Project Objectives")
            st.markdown(
                """
                - Collect and enrich real-world Indian destination data without fabricating missing values.
                - Standardize four numerical features (**Footfall Proxy**, **Average Daily Cost**, **Best-Season Rating**, and **Nearest Airport Distance**).
                - Fit **Agglomerative Hierarchical Clustering** (`Ward` linkage, `Euclidean` distance) for `3`, `4`, and `5` clusters.
                - Provide an interactive **Dendrogram Viewer** synchronized with cluster assignments and data-driven tourism promotion strategies.
                """
            )
        with col_right:
            st.markdown("#### Dataset & Methodology Summary")
            st.info(
                "• **Primary Dataset:** 323 raw Indian tourist destinations narrowed to **99** reliably matched destinations.\n\n"
                "• **Footfall Proxy:** We use Google review counts (`reviews_lakhs × 100,000`) as a proxy for destination popularity because verified attraction-level tourist footfall data was not consistently available. **Review counts are not actual visitor numbers** (validated at Spearman ρ = 0.824 against 14 ASI ticketed monuments).\n\n"
                "• **Daily Cost:** Traveller-reported daily spend from Budget Your Trip India (INR/person/day).\n\n"
                "• **Best-Season Rating:** Transparent 1–10 climate score derived from 12-month MonthlyClimate temperature & rainfall normals.\n\n"
                "• **Airport Distance:** Haversine km from verified coordinates to 116 scheduled Indian IATA airports (OurAirports)."
            )

    # ------------------------------------------------------------------ B. DATASET EXPLORER
    elif section == "B. Dataset Explorer":
        st.subheader("B. Dataset Explorer & Data Quality")

        q1, q2, q3, q4 = st.columns(4)
        with q1:
            kpi_box("Enriched Rows", f"{len(df)}", "Filtered from 323 raw records")
        with q2:
            kpi_box("ML Feature Missing", "0", "Zero missing in 4 clustering inputs")
        with q3:
            kpi_box("Duplicate Pairs", f"{df.duplicated(['destination_name', 'city']).sum()}", "Checked on (destination_name, city)")
        with q4:
            kpi_box("Total Columns", f"{df.shape[1]}", "Includes full provenance & context")

        st.markdown("#### Filter & Inspect Enriched Dataset")
        f1, f2 = st.columns(2)
        with f1:
            sel_states = st.multiselect("Filter by State/UT", sorted(df["state"].unique()))
        with f2:
            sel_cost_lvl = st.multiselect("Filter by Cost Match Level", sorted(df["cost_match_level"].unique()))

        view_df = df.copy()
        if sel_states:
            view_df = view_df[view_df["state"].isin(sel_states)]
        if sel_cost_lvl:
            view_df = view_df[view_df["cost_match_level"].isin(sel_cost_lvl)]

        display_cols = [
            "destination_name", "city", "state", "type",
            *mlp.FEATURES, "cost_match_level", "climate_match_level", "nearest_airport_iata", "official_asi_visitors_2025_26",
        ]
        st.dataframe(view_df[display_cols], width="stretch", height=340)
        st.caption(
            "Footfall Note: We use Google review counts (`footfall_proxy = reviews_lakhs × 100,000`) as a proxy for destination popularity "
            "because verified attraction-level tourist footfall data was not consistently available. Review counts are not actual visitor numbers."
        )

        tab1, tab2, tab3 = st.tabs(["Descriptive Statistics", "Feature & Data Dictionary", "Data Quality & Missingness"])
        with tab1:
            st.dataframe(df[mlp.FEATURES].describe().round(2), width="stretch")
        with tab2:
            st.dataframe(data_dict, width="stretch", height=320)
        with tab3:
            mv_df = df.isnull().sum().reset_index()
            mv_df.columns = ["Column", "Missing Count"]
            mv_df = mv_df[mv_df["Missing Count"] > 0]
            st.write("Genuine missing values preserved honestly (not fabricated):")
            st.dataframe(mv_df, width="stretch")
            st.caption("Raw cleaning applied: fixed 'Maharastra' -> 'Maharashtra' (11 rows), fixed Porbandar state 'Uttar Pradesh' -> 'Gujarat', and standardized Bengaluru/Mysuru/Delhi city labels.")

        st.download_button(
            "Download Enriched Processed Dataset (CSV)",
            data=df.to_csv(index=False).encode("utf-8"),
            file_name="tourism_enriched.csv",
            mime="text/csv",
        )

    # ------------------------------------------------------------------ C. EXPLORATORY DATA ANALYSIS
    elif section == "C. Exploratory Data Analysis":
        st.subheader("C. Exploratory Data Analysis")
        st.caption(
            "Note on Footfall Proxy: We use Google review counts as a proxy for destination popularity because verified attraction-level "
            "tourist footfall data was not consistently available. Review counts are not actual visitor numbers."
        )
        sns.set_theme(style="whitegrid")

        fig, axes = plt.subplots(2, 2, figsize=(13, 8), dpi=130)
        specs = [
            ("footfall_proxy", "Footfall Proxy Distribution (Google Reviews)", "#0F766E"),
            ("avg_daily_cost_inr", "Average Daily Cost Distribution (INR)", "#1D4ED8"),
            ("best_season_rating", "Best-Season Rating Distribution (1–10)", "#D97706"),
            ("distance_from_nearest_airport_km", "Nearest Airport Distance Distribution (km)", "#7C3AED"),
        ]
        for ax, (col, title, color) in zip(axes.flat, specs):
            sns.histplot(df[col], kde=True, ax=ax, color=color, bins=18, edgecolor="white", alpha=0.82)
            ax.axvline(df[col].mean(), color="#DC2626", linestyle="--", linewidth=1.3, label=f"Mean: {df[col].mean():.1f}")
            ax.axvline(df[col].median(), color="#0F172A", linestyle=":", linewidth=1.3, label=f"Median: {df[col].median():.1f}")
            ax.set_title(title, fontsize=11, fontweight="bold")
            ax.set_xlabel(mlp.FEATURE_LABELS[col])
            ax.legend(fontsize=8.5)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown("#### Feature Correlation Heatmap")
            fig_corr, ax_corr = plt.subplots(figsize=(6.4, 5), dpi=130)
            corr = df[mlp.FEATURES].rename(columns=mlp.FEATURE_LABELS).corr()
            sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0, vmin=-1, vmax=1, square=True, ax=ax_corr)
            plt.tight_layout()
            st.pyplot(fig_corr)
            plt.close(fig_corr)

        with col_b:
            st.markdown("#### Cost vs. Footfall Proxy (Colored by Season Rating)")
            fig_sc, ax_sc = plt.subplots(figsize=(6.8, 5), dpi=130)
            sns.scatterplot(
                data=df,
                x="avg_daily_cost_inr",
                y="footfall_proxy",
                hue="best_season_rating",
                size="distance_from_nearest_airport_km",
                sizes=(35, 220),
                palette="viridis",
                alpha=0.85,
                ax=ax_sc,
            )
            ax_sc.set_xlabel("Average Daily Cost (INR)")
            ax_sc.set_ylabel("Footfall Proxy (Google Reviews)")
            plt.tight_layout()
            st.pyplot(fig_sc)
            plt.close(fig_sc)

        st.markdown("#### Top States by Destination Count in Enriched Sample")
        state_counts = df["state"].value_counts().head(12)
        fig_bar, ax_bar = plt.subplots(figsize=(11, 3.6), dpi=130)
        sns.barplot(x=state_counts.values, y=state_counts.index, color="#0F766E", ax=ax_bar)
        ax_bar.set_xlabel("Number of Destinations")
        ax_bar.set_ylabel("")
        plt.tight_layout()
        st.pyplot(fig_bar)
        plt.close(fig_bar)

    # ------------------------------------------------------------------ D. DENDROGRAM VIEWER
    elif section == "D. Dendrogram Viewer":
        st.subheader(f"D. Interactive Dendrogram Viewer (k = {selected_k} Clusters)")
        cut_h = mlp.compute_cut_height(z, selected_k)
        st.write(
            f"Use the sidebar slider (**3, 4, or 5 clusters**) to move the horizontal Ward linkage cut threshold. "
            f"At **k = {selected_k}**, the tree is cut at Ward linkage distance **{cut_h:.2f}**, yielding exact branch colors "
            f"matching the {selected_k} cluster groups below."
        )

        leaf_labels = [f"{r.destination_name} ({r.city})" for _, r in df.iterrows()]
        fig_den = mlp.build_dendrogram_figure(z, leaf_labels, n_clusters=selected_k, figsize=(18, 8.5))
        st.pyplot(fig_den)
        plt.close(fig_den)

        st.markdown(f"#### Resulting Group Sizes at Cut k = {selected_k}")
        st.dataframe(
            active_summary[["Cluster_ID", "Group_Name", "Destination_Count", "Avg_Footfall_Proxy", "Avg_Daily_Cost_INR", "Avg_Best_Season_Rating", "Avg_Airport_Distance_km"]],
            width="stretch",
        )

    # ------------------------------------------------------------------ E. CLUSTER ANALYSIS
    elif section == "E. Cluster Analysis":
        st.subheader(f"E. Cluster Analysis (k = {selected_k} Groups)")
        st.dataframe(
            active_summary[[
                "Cluster_ID", "Group_Name", "Destination_Count",
                "Avg_Footfall_Proxy", "Avg_Daily_Cost_INR",
                "Avg_Best_Season_Rating", "Avg_Airport_Distance_km",
                "Cluster_Characteristics",
            ]],
            width="stretch",
        )
        singleton = active_df[active_df["Cluster_ID"].isin(
            active_summary.loc[active_summary["Destination_Count"] == 1, "Cluster_ID"]
        )]
        if not singleton.empty:
            s_row = singleton.iloc[0]
            st.info(
                f"**Single-Destination Cluster Note ({s_row['destination_name']}, {s_row['city']} — {s_row['distance_from_nearest_airport_km']:.2f} km):** "
                "One destination forms an individual cluster because its distance from the nearest scheduled airport is substantially higher "
                "than the other destinations in the dataset (4.33–52.28 km across the remaining 98 destinations). Hierarchical clustering "
                "identifies it as a distinct observation based on its feature values."
            )

        c_left, c_right = st.columns(2)
        with c_left:
            fig_c1, ax_c1 = plt.subplots(figsize=(6.8, 4.8), dpi=130)
            sns.scatterplot(
                data=active_df,
                x="avg_daily_cost_inr",
                y="footfall_proxy",
                hue="Group_Name",
                s=80,
                alpha=0.88,
                ax=ax_c1,
            )
            ax_c1.set_title(f"Cost vs. Footfall Proxy (k={selected_k})", fontweight="bold")
            ax_c1.set_xlabel("Average Daily Cost (INR)")
            ax_c1.set_ylabel("Footfall Proxy (Google Reviews)")
            ax_c1.legend(fontsize=7.5)
            plt.tight_layout()
            st.pyplot(fig_c1)
            plt.close(fig_c1)

        with c_right:
            fig_c2, ax_c2 = plt.subplots(figsize=(6.8, 4.8), dpi=130)
            sns.scatterplot(
                data=active_df,
                x="distance_from_nearest_airport_km",
                y="best_season_rating",
                hue="Group_Name",
                s=80,
                alpha=0.88,
                ax=ax_c2,
            )
            ax_c2.set_title(f"Airport Distance vs. Season Rating (k={selected_k})", fontweight="bold")
            ax_c2.set_xlabel("Nearest Airport Distance (km)")
            ax_c2.set_ylabel("Best-Season Rating (1–10)")
            ax_c2.legend(fontsize=7.5)
            plt.tight_layout()
            st.pyplot(fig_c2)
            plt.close(fig_c2)

        st.markdown("#### Group-Wise Destination Table")
        group_options = ["All Groups"] + active_summary["Group_Name"].tolist()
        chosen_group = st.selectbox("Filter destinations by cluster group", group_options)
        tbl = active_df if chosen_group == "All Groups" else active_df[active_df["Group_Name"] == chosen_group]
        st.dataframe(
            tbl[["Cluster_ID", "Group_Name", "destination_name", "city", "state", "type", *mlp.FEATURES]].sort_values(["Cluster_ID", "footfall_proxy"], ascending=[True, False]),
            width="stretch",
            height=360,
        )

    # ------------------------------------------------------------------ F. CLUSTER COMPARISON
    elif section == "F. Cluster Comparison":
        st.subheader("F. Model Evaluation & Cluster Comparison (k = 3, 4, 5)")
        st.dataframe(eval_df, width="stretch")

        col1, col2 = st.columns([1, 1.1])
        with col1:
            fig_eval, ax_eval = plt.subplots(figsize=(6.2, 4.2), dpi=130)
            colors_bar = ["#0F766E" if int(k) == best_k else "#94A3B8" for k in eval_df["n_clusters"]]
            bars = ax_eval.bar(eval_df["n_clusters"].astype(str), eval_df["silhouette_score"], color=colors_bar, width=0.5)
            for b, v in zip(bars, eval_df["silhouette_score"]):
                ax_eval.text(b.get_x() + b.get_width() / 2, v + 0.004, f"{v:.4f}", ha="center", va="bottom", fontweight="bold")
            ax_eval.set_ylim(0, max(eval_df["silhouette_score"]) + 0.05)
            ax_eval.set_xlabel("Cluster Count (k)")
            ax_eval.set_ylabel("Silhouette Score")
            ax_eval.set_title("Silhouette Score Across k = 3, 4, 5", fontweight="bold")
            plt.tight_layout()
            st.pyplot(fig_eval)
            plt.close(fig_eval)

        with col2:
            st.markdown("#### Interpretation & Trade-Offs")
            st.markdown(
                f"""
                - **What Silhouette Score Measures:** Quantifies cluster cohesion vs. separation on standardized features ($-1$ to $+1$). Classification accuracy is **not** reported because clustering is unsupervised.
                - **Best Numerical Score (`k = {best_k}`):** Achieves **{silhouettes[best_k]:.4f}**, cleanly separating the **7 High-Footfall Iconic Landmarks** and **27 Premium Metro & High-Comfort Hubs** while isolating `Junagarh Fort (Bikaner)` (`198.75 km` from Jodhpur Airport) as a transit outlier.
                - **Business Granularity (`k = 5`):** Scores **{silhouettes[5]:.4f}** (within `0.0054` of `k = 4`) while splitting the large 64-destination middle tier into **17 Budget-Friendly Heritage Getaways** (avg ₹2,334/day) and **47 Mid-Budget Urban Hubs** (avg ₹4,235/day) — highly useful for price-targeted marketing.
                - **Why `k = 3` Is Coarser:** Merges iconic landmarks into the premium metro tier (`n = 34`), losing the crowd-management segment.
                """
            )

    # ------------------------------------------------------------------ G. TOURISM PROMOTION STRATEGY
    elif section == "G. Tourism Promotion Strategy":
        st.subheader(f"G. Data-Driven Tourism Promotion Strategy (k = {selected_k})")
        st.write(
            "Group names and recommendations below are generated directly from each cluster's standardized centroid profile "
            "relative to the 99-destination dataset."
        )

        for _, row in active_summary.iterrows():
            cid = int(row["Cluster_ID"])
            members = active_df[active_df["Cluster_ID"] == cid].sort_values("footfall_proxy", ascending=False)["destination_name"].head(6).tolist()
            st.markdown(
                f"""
                <div class="strategy-card">
                    <span class="section-tag">Cluster {cid} &bull; {int(row['Destination_Count'])} Destinations</span>
                    <h4 style="margin:0.15rem 0 0.4rem 0; color:#0F172A;">{row['Group_Name']}</h4>
                    <p style="margin:0 0 0.45rem 0; color:#334155; font-size:0.9rem;">
                        <strong>Avg Footfall Proxy:</strong> {row['Avg_Footfall_Proxy']:,.0f} reviews &nbsp;|&nbsp;
                        <strong>Avg Daily Cost:</strong> ₹{row['Avg_Daily_Cost_INR']:,.0f} &nbsp;|&nbsp;
                        <strong>Avg Season Rating:</strong> {row['Avg_Best_Season_Rating']:.2f}/10 &nbsp;|&nbsp;
                        <strong>Avg Airport Distance:</strong> {row['Avg_Airport_Distance_km']:.1f} km
                    </p>
                    <p style="margin:0 0 0.35rem 0; color:#1E293B; font-size:0.9rem;">
                        <strong>Profile:</strong> {row['Cluster_Characteristics']}
                    </p>
                    <p style="margin:0 0 0.35rem 0; color:#0F766E; font-size:0.92rem;">
                        <strong>Recommended Strategy:</strong> {row['Promotion_Recommendation']}
                    </p>
                    <p style="margin:0; color:#64748B; font-size:0.84rem;">
                        <strong>Top Representative Sites:</strong> {', '.join(members)}
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # ------------------------------------------------------------------ H. DOWNLOADS
    elif section == "H. Downloads":
        st.subheader("H. Download Datasets, Cluster Tables & Reports")
        export_cols = [
            "destination_name", "city", "state", "Cluster_ID",
            *mlp.FEATURES, "Group_Name", "Promotion_Recommendation",
        ]

        d1, d2 = st.columns(2)
        with d1:
            st.download_button(
                "Download Processed Enriched Dataset (tourism_enriched.csv)",
                data=df.to_csv(index=False).encode("utf-8"),
                file_name="tourism_enriched.csv",
                mime="text/csv",
                width="stretch",
            )
            st.download_button(
                "Download 3-Cluster Assignments (cluster_results_3.csv)",
                data=assignments[3][export_cols].to_csv(index=False).encode("utf-8"),
                file_name="cluster_results_3.csv",
                mime="text/csv",
                width="stretch",
            )
            st.download_button(
                "Download 4-Cluster Assignments (cluster_results_4.csv)",
                data=assignments[4][export_cols].to_csv(index=False).encode("utf-8"),
                file_name="cluster_results_4.csv",
                mime="text/csv",
                width="stretch",
            )
        with d2:
            st.download_button(
                "Download 5-Cluster Assignments (cluster_results_5.csv)",
                data=assignments[5][export_cols].to_csv(index=False).encode("utf-8"),
                file_name="cluster_results_5.csv",
                mime="text/csv",
                width="stretch",
            )
            st.download_button(
                "Download Cluster Comparison Report (evaluation_results.csv)",
                data=eval_df.to_csv(index=False).encode("utf-8"),
                file_name="evaluation_results.csv",
                mime="text/csv",
                width="stretch",
            )
            if REPORT_PDF_PATH.exists():
                st.download_button(
                    "Download Project Summary Report (Tourism_Clustering_Report.pdf)",
                    data=REPORT_PDF_PATH.read_bytes(),
                    file_name="Tourism_Clustering_Report.pdf",
                    mime="application/pdf",
                    width="stretch",
                )


if __name__ == "__main__":
    main()
