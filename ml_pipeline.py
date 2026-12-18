"""Reusable Hierarchical Clustering pipeline for Tourism Cluster Explorer (Case Study 97)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, fcluster, linkage
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

FEATURES = [
    "footfall_proxy",
    "avg_daily_cost_inr",
    "best_season_rating",
    "distance_from_nearest_airport_km",
]

FEATURE_LABELS = {
    "footfall_proxy": "Footfall Proxy (Google Reviews)",
    "avg_daily_cost_inr": "Average Daily Cost (INR)",
    "best_season_rating": "Best-Season Rating (1–10)",
    "distance_from_nearest_airport_km": "Nearest Airport Distance (km)",
}

DEFAULT_DATASET_PATH = Path(__file__).resolve().parent / "data" / "processed" / "tourism_enriched.csv"


def load_enriched_data(csv_path: str | Path = DEFAULT_DATASET_PATH) -> pd.DataFrame:
    """Load and validate the enriched Indian tourism dataset."""
    df = pd.read_csv(csv_path)
    missing_cols = [c for c in ["destination_name", "state", "city", *FEATURES] if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns in dataset: {missing_cols}")
    if df[FEATURES].isna().any().any():
        na_counts = df[FEATURES].isna().sum().to_dict()
        raise ValueError(f"Unexpected missing values in clustering features: {na_counts}")
    return df


def scale_features(
    df: pd.DataFrame, features: list[str] = FEATURES
) -> tuple[np.ndarray, StandardScaler]:
    """Standardize the numerical clustering features using StandardScaler."""
    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(df[features].to_numpy(dtype=float))
    return x_scaled, scaler


def compute_linkage_matrix(
    x_scaled: np.ndarray, method: str = "ward", metric: str = "euclidean"
) -> np.ndarray:
    """Compute SciPy hierarchical clustering linkage matrix."""
    return linkage(x_scaled, method=method, metric=metric)


def compute_cut_height(linkage_matrix: np.ndarray, n_clusters: int) -> float:
    """Return the exact linkage distance threshold that cuts the tree into n_clusters."""
    if n_clusters < 2 or n_clusters > linkage_matrix.shape[0] + 1:
        raise ValueError(f"Invalid n_clusters={n_clusters}")
    # linkage_matrix has (n - 1) merges sorted in ascending distance order
    # Cutting above merge -(n_clusters) and below merge -(n_clusters - 1) yields n_clusters
    lower_merge = float(linkage_matrix[-n_clusters, 2])
    upper_merge = float(linkage_matrix[-(n_clusters - 1), 2])
    return 0.5 * (lower_merge + upper_merge)


def fit_hierarchical_clustering(
    x_scaled: np.ndarray,
    linkage_matrix: np.ndarray,
    n_clusters: int,
) -> tuple[np.ndarray, float, float]:
    """Fit Scikit-learn AgglomerativeClustering (Ward, Euclidean) aligned with SciPy tree cut.

    Returns:
        labels: 0-indexed cluster IDs aligned with fcluster(Z, t=n_clusters, criterion='maxclust') - 1
        silhouette: Silhouette score on standardized features
        ari: Adjusted Rand Index verifying exact consistency between sklearn and SciPy fcluster
    """
    sk_model = AgglomerativeClustering(
        n_clusters=n_clusters, metric="euclidean", linkage="ward"
    )
    sk_labels = sk_model.fit_predict(x_scaled)
    scipy_labels = fcluster(linkage_matrix, t=n_clusters, criterion="maxclust") - 1

    ari = float(adjusted_rand_score(sk_labels, scipy_labels))
    if ari < 0.9999:
        raise RuntimeError(
            f"Consistency check failed for k={n_clusters}: ARI(sklearn, scipy)={ari:.4f}"
        )

    sil = float(silhouette_score(x_scaled, scipy_labels, metric="euclidean"))
    return scipy_labels, sil, ari


def _classify_cluster_profile(
    z: dict[str, float], size: int, total_n: int
) -> tuple[str, str, str]:
    """Derive a descriptive group name, characteristics, and promotion strategy from centroid z-scores."""
    zf = z["footfall_proxy"]
    zc = z["avg_daily_cost_inr"]
    zs = z["best_season_rating"]
    zd = z["distance_from_nearest_airport_km"]

    # Remote / regional transit outlier (e.g., far from nearest scheduled airport)
    if zd >= 1.5:
        name = "Off-Beat Regional Transit Destination" if size <= 3 else "Remote & Transit-Intensive Destinations"
        chars = (
            "Distinguished primarily by substantially greater distance from the nearest scheduled "
            "commercial airport (high positive z-score on airport distance), paired with moderate "
            "daily expenditure and mid-level popularity."
        )
        promo = (
            "Promote rail-plus-road heritage circuits, curated weekend road-trip itineraries from "
            "nearest hub airports, and bundled local transport passes to reduce transit friction."
        )
        return name, chars, promo

    # Mega-footfall landmark tier
    if zf >= 1.5:
        name = "High-Footfall Iconic Landmarks"
        chars = (
            "Attracts the highest visitor proxy volume in the dataset with strong brand recognition, "
            "moderate-to-above-average city travel costs, and convenient airport access."
        )
        promo = (
            "Focus on crowd-management initiatives: timed-entry e-ticketing, off-peak sunrise/evening "
            "slot promotions, multilingual audio guides, and nearby lesser-known circuit extensions."
        )
        return name, chars, promo

    # Higher daily cost + strong climate comfort (or high-cost metro hubs)
    if zc >= 0.6 and zs >= 0.4:
        name = "Premium Metro & High-Comfort Hubs"
        chars = (
            "Combines above-average daily traveller expenditure with high seasonal climate comfort "
            "and strong popularity, concentrated in major cosmopolitan gateways."
        )
        promo = (
            "Position for experiential luxury, boutique heritage stays, curated culinary & cultural "
            "weekends, and MICE/bleisure (business + leisure) stopover packages."
        )
        return name, chars, promo

    if zc >= 0.6:
        name = "High-Spend Urban & Gateway Destinations"
        chars = (
            "Driven by above-average daily travel costs and strong visitor proxy volume, with "
            "direct access to major international and domestic airports."
        )
        promo = (
            "Market all-inclusive city passes, 48-hour express itineraries for transit passengers, "
            "and premium hospitality partnerships."
        )
        return name, chars, promo

    # Budget-friendly destinations
    if zc <= -0.8:
        if zs >= 0.2:
            name = "Budget-Friendly Heritage & Cultural Getaways"
            chars = (
                "Offers the lowest traveller-reported daily costs alongside pleasant seasonal comfort "
                "ratings and solid domestic popularity."
            )
            promo = (
                "Target value-conscious domestic families, backpackers, and student heritage tours via "
                "affordable rail packages, homestay networks, and shoulder-season cultural festivals."
            )
        else:
            name = "Budget-Friendly & Seasonal Destinations"
            chars = (
                "Characterized by low daily expenditure and distinct seasonal climate windows "
                "(e.g., peak summer or dry winter windows)."
            )
            promo = (
                "Run targeted peak-season digital campaigns emphasizing affordability, eco-stays, "
                "and authentic regional cultural experiences."
            )
        return name, chars, promo

    # Remaining moderate-cost / urban core cluster
    if zf >= 0.2 and zc >= 0.3:
        name = "High-Popularity Urban & Heritage Hubs"
        chars = (
            "Combines elevated popularity and above-average city expenditure with reliable airport "
            "connectivity across major metropolitan and heritage centers."
        )
        promo = (
            "Deploy digital city-pass bundles, themed heritage walks, and dynamic pricing incentives "
            "to disperse visitors across secondary city attractions."
        )
        return name, chars, promo

    name = "Mid-Budget Cultural & Urban Sightseeing Hubs"
    chars = (
        "Represents the core mid-budget sightseeing tier with moderate daily travel costs, "
        "short airport transfers, and balanced seasonal usability."
    )
    promo = (
        "Promote multi-city cultural circuits, festival-calendar marketing, and mid-scale hotel "
        "weekend packages targeting domestic short-break travellers."
    )
    return name, chars, promo


def assign_cluster_results(
    df: pd.DataFrame,
    labels: np.ndarray,
    features: list[str] = FEATURES,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Attach Cluster_ID, Group_Name, Cluster_Characteristics, and Promotion_Recommendation.

    All names and recommendations are derived dynamically from the actual fitted cluster centroids.
    """
    out = df.copy()
    out["Cluster_ID"] = labels.astype(int) + 1  # 1-indexed for user-facing readability

    global_means = out[features].mean()
    global_stds = out[features].std(ddof=0).replace(0, 1.0)
    total_n = len(out)

    profile_rows = []
    used_names: dict[str, int] = {}

    for cid, grp in out.groupby("Cluster_ID"):
        means = grp[features].mean()
        z_scores = ((means - global_means) / global_stds).to_dict()
        name, chars, promo = _classify_cluster_profile(z_scores, len(grp), total_n)

        # Guarantee distinct group names if two clusters trigger the same rule
        if name in used_names:
            used_names[name] += 1
            name = f"{name} ({used_names[name]})"
        else:
            used_names[name] = 1

        profile_rows.append(
            {
                "Cluster_ID": int(cid),
                "Group_Name": name,
                "Destination_Count": int(len(grp)),
                "Avg_Footfall_Proxy": round(float(means["footfall_proxy"]), 1),
                "Avg_Daily_Cost_INR": round(float(means["avg_daily_cost_inr"]), 2),
                "Avg_Best_Season_Rating": round(float(means["best_season_rating"]), 2),
                "Avg_Airport_Distance_km": round(float(means["distance_from_nearest_airport_km"]), 2),
                "Cluster_Characteristics": chars,
                "Promotion_Recommendation": promo,
            }
        )

    summary_df = pd.DataFrame(profile_rows).sort_values("Cluster_ID").reset_index(drop=True)
    name_map = summary_df.set_index("Cluster_ID")["Group_Name"].to_dict()
    promo_map = summary_df.set_index("Cluster_ID")["Promotion_Recommendation"].to_dict()

    out["Group_Name"] = out["Cluster_ID"].map(name_map)
    out["Promotion_Recommendation"] = out["Cluster_ID"].map(promo_map)
    return out, summary_df


def evaluate_configurations(
    df: pd.DataFrame,
    x_scaled: np.ndarray,
    linkage_matrix: np.ndarray,
    k_values: Iterable[int] = (3, 4, 5),
) -> pd.DataFrame:
    """Evaluate Ward hierarchical clustering across candidate cluster counts."""
    rows = []
    for k in k_values:
        labels, sil, ari = fit_hierarchical_clustering(x_scaled, linkage_matrix, k)
        counts = pd.Series(labels + 1).value_counts().sort_index()
        cut_h = compute_cut_height(linkage_matrix, k)
        rows.append(
            {
                "n_clusters": int(k),
                "silhouette_score": round(sil, 4),
                "cut_height_ward": round(cut_h, 4),
                "cluster_sizes": ", ".join(f"C{cid}:{cnt}" for cid, cnt in counts.items()),
                "min_cluster_size": int(counts.min()),
                "max_cluster_size": int(counts.max()),
                "ari_sklearn_vs_scipy": round(ari, 4),
            }
        )
    return pd.DataFrame(rows)


def build_dendrogram_figure(
    linkage_matrix: np.ndarray,
    labels: list[str],
    n_clusters: int,
    figsize: tuple[float, float] = (18, 8.5),
) -> plt.Figure:
    """Create a publication-quality SciPy Ward dendrogram with a dynamic k-cluster cut line."""
    cut_height = compute_cut_height(linkage_matrix, n_clusters)

    fig, ax = plt.subplots(figsize=figsize, dpi=160)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FAFBFC")

    dendrogram(
        linkage_matrix,
        labels=labels,
        ax=ax,
        leaf_rotation=90,
        leaf_font_size=7.5,
        color_threshold=cut_height,
        above_threshold_color="#64748B",
    )

    ax.axhline(
        y=cut_height,
        color="#DC2626",
        linestyle="--",
        linewidth=1.8,
        label=f"Tree Cut for {n_clusters} Clusters (Ward Distance = {cut_height:.2f})",
    )

    ax.set_title(
        f"Hierarchical Clustering Dendrogram (Ward Linkage, Euclidean Distance) — {n_clusters}-Cluster Cut",
        fontsize=13,
        fontweight="bold",
        color="#0F172A",
        pad=14,
    )
    ax.set_xlabel("Tourist Destinations", fontsize=10.5, fontweight="semibold", color="#1E293B", labelpad=8)
    ax.set_ylabel("Ward Linkage Distance", fontsize=10.5, fontweight="semibold", color="#1E293B")
    ax.grid(axis="y", linestyle=":", alpha=0.5, color="#CBD5E1")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper right", frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", fontsize=9.5)

    plt.tight_layout()
    return fig


def run_full_pipeline_exports(
    csv_path: str | Path = DEFAULT_DATASET_PATH,
    output_dir: str | Path = "outputs",
    default_dendrogram_k: int | None = None,
) -> dict[str, object]:
    """Run the full clustering pipeline and write all required CSV/PNG artifacts to outputs/."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    df = load_enriched_data(csv_path)
    x_scaled, scaler = scale_features(df, FEATURES)
    z = compute_linkage_matrix(x_scaled, method="ward", metric="euclidean")

    eval_df = evaluate_configurations(df, x_scaled, z, k_values=(3, 4, 5))
    eval_df.to_csv(out_path / "evaluation_results.csv", index=False)

    best_k = int(eval_df.loc[eval_df["silhouette_score"].idxmax(), "n_clusters"])
    dendro_k = default_dendrogram_k or best_k

    cluster_tables: dict[int, pd.DataFrame] = {}
    cluster_summaries: dict[int, pd.DataFrame] = {}

    export_cols = [
        "destination_name",
        "city",
        "state",
        "Cluster_ID",
        *FEATURES,
        "Group_Name",
        "Promotion_Recommendation",
    ]

    for k in (3, 4, 5):
        labels, _, _ = fit_hierarchical_clustering(x_scaled, z, k)
        assigned_df, summary_df = assign_cluster_results(df, labels, FEATURES)
        cluster_tables[k] = assigned_df
        cluster_summaries[k] = summary_df
        assigned_df[export_cols].to_csv(out_path / f"cluster_results_{k}.csv", index=False)

    leaf_labels = [f"{r.destination_name} ({r.city})" for _, r in df.iterrows()]
    fig = build_dendrogram_figure(z, leaf_labels, n_clusters=dendro_k)
    fig.savefig(out_path / "dendrogram.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    return {
        "df": df,
        "x_scaled": x_scaled,
        "scaler": scaler,
        "linkage_matrix": z,
        "evaluation_df": eval_df,
        "best_k": best_k,
        "cluster_tables": cluster_tables,
        "cluster_summaries": cluster_summaries,
    }


if __name__ == "__main__":
    results = run_full_pipeline_exports()
    print("=== Evaluation Results ===")
    print(results["evaluation_df"].to_string(index=False))
    print(f"\nBest numerical k by Silhouette Score: k={results['best_k']}")
    for k in (3, 4, 5):
        print(f"\n=== Cluster Summary (k={k}) ===")
        print(results["cluster_summaries"][k].to_string(index=False))
