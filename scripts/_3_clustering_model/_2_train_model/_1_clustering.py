import pandas as pd
import numpy as np
import joblib
import matplotlib
matplotlib.use("Agg")  # no display needed, just save to file
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, AgglomerativeClustering, HDBSCAN
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score
from sklearn.utils import resample


# =========================================================
# Shared preprocessing: load, clean, scale, PCA
# =========================================================

def prepare_features(feature_csv, variance_threshold):

    df = pd.read_csv(feature_csv)

    n_before = len(df)
    df = df.dropna().reset_index(drop=True)
    n_removed = n_before - len(df)
    print(
        f"Removed {n_removed} patches with NaN features "
        f"({100*n_removed/n_before:.3f}%)."
    )

    id_cols = ["target_id", "patch_num"]
    exclude_cols = id_cols + ["patch_score"]
    feature_cols = [c for c in df.columns if c not in exclude_cols]

    X = df[feature_cols].copy()

    keep_cols = [c for c in X.columns if X[c].nunique() > 1]
    X = X[keep_cols]
    print(f"Using {len(keep_cols)} features")

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    pca_full = PCA()
    pca_full.fit(X_scaled)
    cumulative_var = np.cumsum(pca_full.explained_variance_ratio_)
    n_components = np.argmax(cumulative_var >= variance_threshold) + 1
    print(f"{n_components} PCs explain {variance_threshold:.0%} variance")

    pca = PCA(n_components=n_components, random_state=42)
    X_pca = pca.fit_transform(X_scaled)

    loadings = pd.DataFrame(
        pca.components_.T,
        index=keep_cols,
        columns=[f"PC{i+1}" for i in range(n_components)]
    )
    importance = (
        loadings.abs().mean(axis=1)
        .sort_values(ascending=False)
        .reset_index()
    )
    importance.columns = ["feature", "importance"]

    return df, id_cols, keep_cols, scaler, pca, X_pca, importance


# =========================================================
# Diagnostic: feature redundancy check
# =========================================================

def check_feature_redundancy(df, keep_cols, output_csv, corr_threshold=0.85):
    """
    Flags pairs of features that are highly correlated (|r| > threshold).
    Redundant features don't add real information, but they do add
    weight to whatever underlying property they all track — which
    compresses PCA space into a smoother, more elongated blob and makes
    it harder for both silhouette and density-based methods to find
    structure. This doesn't touch your pipeline (no features are
    dropped automatically), it just surfaces candidates for manual
    pruning before you decide clustering isn't viable.
    """
    corr = df[keep_cols].corr().abs()

    pairs = []
    for i, c1 in enumerate(keep_cols):
        for c2 in keep_cols[i + 1:]:
            r = corr.loc[c1, c2]
            if r >= corr_threshold:
                pairs.append((c1, c2, r))

    redundancy_df = pd.DataFrame(pairs, columns=["feature_1", "feature_2", "abs_corr"])
    redundancy_df = redundancy_df.sort_values("abs_corr", ascending=False)
    redundancy_df.to_csv(output_csv, index=False)

    print(
        f"\nFeature redundancy check (|r| >= {corr_threshold}): "
        f"{len(redundancy_df)} highly correlated pairs found"
    )
    if len(redundancy_df) > 0:
        print(redundancy_df.head(15).to_string(index=False))
        involved = set(redundancy_df["feature_1"]) | set(redundancy_df["feature_2"])
        print(
            f"{len(involved)}/{len(keep_cols)} features are involved in at least "
            f"one redundant pair — consider hand-picking one representative "
            f"per correlated group instead of feeding all of them into PCA."
        )

    return redundancy_df


# =========================================================
# Diagnostic: 2D PC scatter plot (visually confirm blob vs. clusters)
# =========================================================

def plot_pc_scatter(X_pca, output_path, labels=None, pc_x=0, pc_y=1, title=None):
    """
    Saves a scatter of the two chosen PCs, optionally colored by a
    label array (e.g. cluster assignment, or a continuous feature like
    exposed_fraction). A single blob with no visual gaps here confirms
    what HDBSCAN/silhouette are reporting numerically — useful as a
    sanity check and as a figure for a write-up either way.
    """
    fig, ax = plt.subplots(figsize=(6, 5))

    if labels is None:
        ax.scatter(X_pca[:, pc_x], X_pca[:, pc_y], s=12, alpha=0.6, color="steelblue")
    else:
        labels = np.asarray(labels)
        if np.issubdtype(labels.dtype, np.number) and len(np.unique(labels)) > 12:
            # continuous coloring (e.g. a raw feature value)
            sc = ax.scatter(X_pca[:, pc_x], X_pca[:, pc_y], s=12, alpha=0.7, c=labels, cmap="viridis")
            fig.colorbar(sc, ax=ax)
        else:
            # categorical coloring (e.g. cluster labels)
            for lab in sorted(set(labels), key=str):
                mask = labels == lab
                ax.scatter(
                    X_pca[mask, pc_x], X_pca[mask, pc_y],
                    s=12, alpha=0.6, label=str(lab)
                )
            ax.legend(title="label", fontsize=8, markerscale=1.5)

    ax.set_xlabel(f"PC{pc_x+1}")
    ax.set_ylabel(f"PC{pc_y+1}")
    ax.set_title(title or f"PC{pc_x+1} vs PC{pc_y+1}")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    print(f"Saved scatter plot to {output_path}")


# =========================================================
# Strategy 1: HDBSCAN (diagnostic — is there real density structure?)
# =========================================================

def cluster_hdbscan(X_pca, min_cluster_size=15, min_samples=None):
    """
    Density-based clustering. Points that don't belong to any dense
    region get label -1 ("noise" / continuum). Run this FIRST as a
    diagnostic: if most points end up -1, or you get 1 giant cluster
    plus scattered noise, that's strong evidence of a continuum and
    you should switch to hierarchical cut or quantile binning below
    rather than fighting for a "real" k.
    """
    model = HDBSCAN(
        min_cluster_size=min_cluster_size,
        min_samples=min_samples
    )
    labels = model.fit_predict(X_pca)

    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    n_noise = np.sum(labels == -1)
    print(
        f"HDBSCAN: {n_clusters} clusters found, "
        f"{n_noise}/{len(labels)} points ({100*n_noise/len(labels):.1f}%) "
        f"labeled as noise/continuum"
    )

    if n_clusters >= 2:
        mask = labels != -1
        if mask.sum() > n_clusters:
            score = silhouette_score(X_pca[mask], labels[mask])
            print(f"HDBSCAN silhouette (non-noise points only): {score:.4f}")

    return labels, model


# =========================================================
# Strategy 2: Hierarchical clustering, cut at a chosen/forced k
# =========================================================

def cluster_hierarchical(X_pca, n_clusters, linkage="ward"):
    """
    Builds a dendrogram and cuts it at a fixed k you choose based on
    what's useful downstream, not on silhouette optimization. This is
    an explicit, defensible way to "force" a partition: you're not
    claiming the boundary is a real gap, just that this is a useful
    discretization of the gradient.
    """
    model = AgglomerativeClustering(n_clusters=n_clusters, linkage=linkage)
    labels = model.fit_predict(X_pca)
    score = silhouette_score(X_pca, labels)
    print(f"Hierarchical (k={n_clusters}, linkage={linkage}): silhouette={score:.4f}")
    return labels, model


# =========================================================
# Strategy 3: Gaussian Mixture Model (soft assignment)
# =========================================================

def cluster_gmm(X_pca, n_components, random_state=42):
    """
    Returns hard labels (argmax) AND posterior probabilities, so you
    can flag borderline proteins instead of pretending every boundary
    is crisp. Useful when you suspect the truth is continuous but still
    want a working partition.
    """
    model = GaussianMixture(
        n_components=n_components,
        covariance_type="full",
        random_state=random_state,
        n_init=5
    )
    labels = model.fit_predict(X_pca)
    probs = model.predict_proba(X_pca)
    max_prob = probs.max(axis=1)

    score = silhouette_score(X_pca, labels)
    print(f"GMM (k={n_components}): silhouette={score:.4f}")
    print(
        f"Median assignment confidence: {np.median(max_prob):.3f} "
        f"({np.mean(max_prob < 0.6)*100:.1f}% of points are ambiguous, max prob < 0.6)"
    )

    return labels, max_prob, model


# =========================================================
# Strategy 4: Quantile binning along the dominant axis
# =========================================================

def cluster_quantile_bins(X_pca, pc_index=0, n_bins=3, labels_names=None):
    """
    Simplest, most transparent option for a true continuum: bin
    proteins into quantiles (e.g. low/medium/high) along the PC that
    captures the dominant surface-property gradient. No claim of
    discrete biological classes, just an explicit discretization.
    """
    axis = X_pca[:, pc_index]
    bin_labels = labels_names or [f"bin{i}" for i in range(n_bins)]
    bins = pd.qcut(axis, q=n_bins, labels=bin_labels)
    print(f"Quantile bins on PC{pc_index+1}: {pd.Series(bins).value_counts().to_dict()}")
    return np.array(bins.astype(str))


# =========================================================
# Strategy 4b: Forced low/med/high bins on chosen raw features
# =========================================================

def bin_single_feature(series, n_bins=3, bin_labels=None):
    """
    Quantile-bins one raw (unscaled, unrotated) feature column. Uses
    raw features rather than PCs on purpose: 'exposed_fraction=high'
    is directly interpretable, 'PC3=high' is not. Ties/skew can make
    exact-equal bin sizes impossible; duplicates='drop' merges bin
    edges that collide rather than erroring out.
    """
    bin_labels = bin_labels or [f"L{i}" for i in range(n_bins)]
    try:
        bins = pd.qcut(series, q=n_bins, labels=bin_labels, duplicates="drop")
    except ValueError as e:
        raise ValueError(
            f"Could not bin '{series.name}' into {n_bins} bins "
            f"(likely too many repeated values): {e}"
        )
    return bins.astype(str)


def forced_feature_bins(df, feature_specs, output_csv=None):
    """
    Bins several chosen, interpretable raw features independently into
    low/med/high (or however many bins you specify per feature), then
    combines them into one composite category per protein, e.g.
    'exposed_fraction=high|hydrophobicity_mean=low|frac_helix=med'.

    This is the most defensible version of "forcing" a partition on a
    continuum for downstream grouping: each axis boundary is an
    explicit, arbitrary quantile cut you chose, not a claimed real gap,
    and the combination stays interpretable in terms of the underlying
    biology instead of abstract PCs or cluster IDs.

    feature_specs: list of dicts, each with:
        - "feature": column name in df (must be raw feature, not a PC)
        - "n_bins": how many bins for this feature (default 3)
        - "labels": optional list of bin label names (default L0..Ln)

    Example:
        forced_feature_bins(df, [
            {"feature": "exposed_fraction", "n_bins": 3, "labels": ["buried", "mid", "exposed"]},
            {"feature": "hydrophobicity_mean", "n_bins": 3, "labels": ["polar", "mid", "hydrophobic"]},
            {"feature": "frac_helix", "n_bins": 2, "labels": ["low_helix", "high_helix"]},
        ])

    Warning: combinatorial bins multiply fast (3 features x 3 bins =
    up to 27 categories) and many will end up with very few members.
    Keep it to 2-4 features for a usable first pass, and check the
    resulting category counts before using this for anything downstream.
    """
    out = pd.DataFrame(index=df.index)

    for spec in feature_specs:
        feat = spec["feature"]
        n_bins = spec.get("n_bins", 3)
        labels = spec.get("labels")

        if feat not in df.columns:
            raise ValueError(f"Feature '{feat}' not found in dataframe columns")

        col_name = f"{feat}_bin"
        out[col_name] = bin_single_feature(df[feat], n_bins=n_bins, bin_labels=labels)

    bin_cols = [f"{spec['feature']}_bin" for spec in feature_specs]
    out["category"] = out[bin_cols].agg(
        lambda row: "|".join(f"{c.replace('_bin','')}={v}" for c, v in zip(bin_cols, row)),
        axis=1
    )

    print("\nForced feature-bin category counts:")
    counts = out["category"].value_counts()
    print(counts.to_string())
    n_singletons = (counts <= 2).sum()
    if n_singletons > 0:
        print(
            f"\nNote: {n_singletons}/{len(counts)} categories have <=2 members. "
            f"Consider fewer features/bins if you need statistically usable groups."
        )

    if output_csv:
        out.to_csv(output_csv, index=False)
        print(f"Saved forced feature bins to {output_csv}")

    return out


# =========================================================
# Strategy 5: KMeans with fixed k or silhouette-scan (legacy behavior)
# =========================================================

def cluster_kmeans(X_pca, n_clusters=None, max_clusters=10):
    """
    If n_clusters is given, use it directly (recommended once you've
    decided on a working k). If None, scans k=2..max_clusters and picks
    the best silhouette — keep in mind this tends to favor small k on
    continuum data and isn't really "discovering" structure.
    """
    if n_clusters is not None:
        model = KMeans(n_clusters=n_clusters, random_state=42, n_init=20)
        labels = model.fit_predict(X_pca)
        score = silhouette_score(X_pca, labels)
        print(f"KMeans (k={n_clusters}): silhouette={score:.4f}")
        return labels, model

    best_k, best_score, best_labels, best_model = None, -1, None, None
    print("\nSilhouette Scores (KMeans scan):")
    for k in range(2, max_clusters + 1):
        model = KMeans(n_clusters=k, random_state=42, n_init=20)
        labels = model.fit_predict(X_pca)
        score = silhouette_score(X_pca, labels)
        print(f"k={k}: {score:.4f}")
        if score > best_score:
            best_score, best_k, best_labels, best_model = score, k, labels, model
    print(f"Best K = {best_k} (silhouette={best_score:.4f})")
    return best_labels, best_model


# =========================================================
# Stability check: bootstrap consensus (how reproducible is the partition?)
# =========================================================

def cluster_stability(X_pca, cluster_fn, n_bootstrap=20, **cluster_fn_kwargs):
    """
    Since separation metrics are stacked against continuum data, this
    checks reproducibility instead: resample proteins with replacement,
    recluster, and measure how consistently pairs that were sampled
    together end up in the same cluster. Returns a mean co-clustering
    agreement score across bootstraps (rough, not a rigorous consensus
    matrix, but good enough for a first-pass sanity check).
    """
    n = X_pca.shape[0]
    base_labels, _ = cluster_fn(X_pca, **cluster_fn_kwargs)

    agreements = []
    for b in range(n_bootstrap):
        idx = resample(np.arange(n), replace=True, n_samples=n, random_state=b)
        X_boot = X_pca[idx]
        boot_labels, _ = cluster_fn(X_boot, **cluster_fn_kwargs)

        # compare same-cluster agreement on the overlapping index pairs
        base_sub = base_labels[idx]
        same_base = (base_sub[:, None] == base_sub[None, :])
        same_boot = (boot_labels[:, None] == boot_labels[None, :])
        agreement = (same_base == same_boot).mean()
        agreements.append(agreement)

    mean_agreement = np.mean(agreements)
    print(f"Bootstrap stability (pairwise co-clustering agreement): {mean_agreement:.3f}")
    return mean_agreement


# =========================================================
# Main entry point
# =========================================================

feature_bin_specs = [
    {"feature": "flexibility_mean", "n_bins": 2, "labels": ["low_flex", "high_flex"]},
    {"feature": "frac_hydrophobic", "n_bins": 2, "labels": ["low_hydro", "high_hydro"]},
    {"feature": "frac_polar", "n_bins": 2, "labels": ["low_polar", "high_polar"]},
]


def run_clustering(
    feature_csv,
    cluster_output_csv,
    cluster_summary_csv,
    feature_importance_csv,
    output_dir,
    max_clusters=10,
    variance_threshold=0.8,
    method="kmeans",       # "kmeans" | "hierarchical" | "gmm" | "hdbscan" | "quantile"
    n_clusters=4,                 # forced k for kmeans/hierarchical/gmm/quantile
    run_hdbscan_diagnostic=True,  # always peek at density structure first
    check_stability=False,
    check_redundancy=True,        # flag highly correlated features
    redundancy_csv=None,          # where to save redundancy pairs; defaults next to importance csv
    plot_scatter=True,            # save a PC1 vs PC2 scatter for visual inspection
    scatter_output_path=None,     # defaults next to cluster_output_csv
    feature_bin_specs=feature_bin_specs        # required if method="feature_bins"; see forced_feature_bins() docstring
):

    df, id_cols, keep_cols, scaler, pca, X_pca, importance = prepare_features(
        feature_csv, variance_threshold
    )

    importance.to_csv(feature_importance_csv, index=False)
    print("\nTop 20 most important features:")
    print(importance.head(20))

    if check_redundancy:
        redundancy_out = redundancy_csv or str(output_dir / "feature_redundancy.csv")
        check_feature_redundancy(df, keep_cols, redundancy_out)

    # ---- diagnostic pass, regardless of chosen method ----
    if run_hdbscan_diagnostic:
        print("\n--- HDBSCAN diagnostic ---")
        cluster_hdbscan(X_pca)

    if plot_scatter:
        scatter_out = scatter_output_path or str(output_dir / "pc_scatter_raw.png")
        plot_pc_scatter(X_pca, scatter_out, labels=None, title="PC1 vs PC2 (unlabeled)")

    # ---- main clustering ----
    print(f"\n--- Clustering with method='{method}' ---")
    extra_cols = {}

    if method == "kmeans":
        labels, model = cluster_kmeans(X_pca, n_clusters=n_clusters, max_clusters=max_clusters)

    elif method == "hierarchical":
        labels, model = cluster_hierarchical(X_pca, n_clusters=n_clusters)

    elif method == "gmm":
        labels, max_prob, model = cluster_gmm(X_pca, n_components=n_clusters)
        extra_cols["assignment_confidence"] = max_prob

    elif method == "hdbscan":
        labels, model = cluster_hdbscan(X_pca)

    elif method == "quantile":
        labels = cluster_quantile_bins(X_pca, pc_index=0, n_bins=n_clusters)
        model = None

    elif method == "feature_bins":
        if not feature_bin_specs:
            raise ValueError(
                "method='feature_bins' requires feature_bin_specs, e.g. "
                "[{'feature': 'exposed_fraction', 'n_bins': 3, "
                "'labels': ['buried','mid','exposed']}, ...]"
            )
        bins_out_csv = str(output_dir / "forced_feature_bins.csv")
        bin_df = forced_feature_bins(df, feature_bin_specs, output_csv=bins_out_csv)
        labels = bin_df["category"].values
        extra_cols.update({
            f"{spec['feature']}_bin": bin_df[f"{spec['feature']}_bin"].values
            for spec in feature_bin_specs
        })
        model = None

    else:
        raise ValueError(f"Unknown method: {method}")

    if check_stability and method in ("kmeans", "hierarchical", "gmm"):
        fn = {"kmeans": cluster_kmeans, "hierarchical": cluster_hierarchical, "gmm": cluster_gmm}[method]
        kwarg = {"n_clusters": n_clusters} if method != "gmm" else {"n_components": n_clusters}
        cluster_stability(X_pca, fn, **kwarg)

    if plot_scatter:
        labeled_scatter_out = str(output_dir / f"pc_scatter_{method}.png")
        plot_pc_scatter(
            X_pca, labeled_scatter_out, labels=labels,
            title=f"PC1 vs PC2 colored by '{method}' assignment"
        )

    # =====================================================
    # Save cluster assignments
    # =====================================================

    out = df[id_cols].copy()
    out["cluster"] = labels
    for col_name, values in extra_cols.items():
        out[col_name] = values
    for i in range(X_pca.shape[1]):
        out[f"PC{i+1}"] = X_pca[:, i]

    out.to_csv(cluster_output_csv, index=False)

    # =====================================================
    # Save cluster profiles
    # =====================================================

    profile_df = df.copy()
    profile_df["cluster"] = labels
    cluster_summary = profile_df.groupby("cluster").mean(numeric_only=True)
    cluster_summary.to_csv(cluster_summary_csv)

    # =====================================================
    # Save models
    # =====================================================

    joblib.dump(scaler, output_dir / "cluster_scaler.pkl")
    joblib.dump(pca, output_dir / "cluster_pca.pkl")
    if model is not None:
        joblib.dump(model, output_dir / "cluster_model.pkl")
    joblib.dump(keep_cols, output_dir / "cluster_features.pkl")

    print("\nFinished clustering")
