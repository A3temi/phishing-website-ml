"""Run the project notebook and create the curated report artifacts.

The notebook remains the main analysis source. This helper executes its code
cells, then saves only the tables and figures needed for Parts C-G of the
assignment.
"""

import json
import os
import shutil
import traceback
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report


ROOT = Path(__file__).resolve().parent
NOTEBOOK = ROOT / "Phishing_Website_Classification_and_Clustering.ipynb"
OUTPUT_DIR = ROOT / "outputs_phishing"


def execute_notebook():
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    namespace = {"__name__": "__main__", "__file__": str(NOTEBOOK)}
    for index, cell in enumerate(notebook["cells"]):
        if cell.get("cell_type") != "code":
            continue
        source = "".join(cell.get("source", []))
        if not source.strip():
            continue
        print(f"Running notebook cell {index}...", flush=True)
        try:
            exec(compile(source, f"notebook_cell_{index}", "exec"), namespace)
        except Exception:
            print(f"Notebook cell {index} failed.", flush=True)
            traceback.print_exc()
            raise
    return namespace


def clean_outputs():
    OUTPUT_DIR.mkdir(exist_ok=True)
    for item in list(OUTPUT_DIR.iterdir()):
        if item.is_dir():
            shutil.rmtree(item)
        else:
            item.unlink()


def curate(namespace):
    raw = namespace["raw"]
    df = namespace["df"]
    X_all = namespace["X_all"]
    y_all = namespace["y_all"]
    X_test = namespace["X_test"]
    y_test = namespace["y_test"]
    models = namespace["models"]
    baseline_results = namespace["baseline_results"]
    final_results = namespace["final_results"]
    cluster_scores = namespace["cluster_scores"]
    profile = namespace["profile"]
    cluster_feature_profile = namespace["cluster_feature_profile"]
    proj = namespace["proj"]
    cluster_ids = namespace["cluster_ids"]
    kmeans = namespace["kmeans"]
    best_k = namespace["best_k"]
    cv_scores = namespace["cv_scores"]
    search = namespace["search"]
    importance = namespace["importance"]
    RANDOM_STATE = namespace["RANDOM_STATE"]
    rf_pipeline = namespace["rf_pipeline"]
    evaluate_model = namespace["evaluate_model"]
    roc_auc_score = namespace["roc_auc_score"]
    roc_curve = namespace["roc_curve"]
    ConfusionMatrixDisplay = namespace["ConfusionMatrixDisplay"]

    # Part C: dataset summary and feature provenance audit.
    legitimate_count = int((y_all == 0).sum())
    phishing_count = int((y_all == 1).sum())
    dataset_summary = pd.DataFrame({
        "Item": [
            "Original rows", "Rows after duplicate-URL removal", "Original columns",
            "Usable numeric features", "Legitimate websites", "Phishing websites",
            "Legitimate percentage", "Phishing percentage", "Missing values",
            "Duplicate full rows", "Repeated URL rows before removal",
        ],
        "Value": [
            len(raw), len(df), raw.shape[1], X_all.shape[1],
            legitimate_count, phishing_count,
            round(100 * legitimate_count / len(y_all), 2),
            round(100 * phishing_count / len(y_all), 2),
            int(raw.isna().sum().sum()), int(raw.duplicated().sum()),
            int(raw.duplicated(subset="URL").sum()),
        ],
    })
    dataset_summary.to_csv(OUTPUT_DIR / "01_dataset_summary.csv", index=False)

    descriptive_statistics = X_all.describe().T.reset_index().rename(columns={"index": "Feature"})
    descriptive_statistics.to_csv(OUTPUT_DIR / "02_descriptive_statistics.csv", index=False)

    provenance = {
        "URLSimilarityIndex": "Precomputed similarity-based feature",
        "URLCharProb": "Derived probability feature",
        "TLDLegitimateProb": "Derived legitimacy-probability feature",
        "LineOfCode": "Webpage-derived feature",
        "LargestLineLength": "Webpage-derived feature",
        "NoOfImage": "Webpage-derived feature",
        "NoOfCSS": "Webpage-derived feature",
        "NoOfJS": "Webpage-derived feature",
        "NoOfSelfRef": "Webpage-derived feature",
        "NoOfExternalRef": "Webpage-derived feature",
    }
    audit_rows = []
    for feature in X_all.columns:
        values = X_all[feature].astype(float)
        auc = roc_auc_score(y_all, values)
        auc = max(float(auc), 1.0 - float(auc))
        audit_rows.append({
            "Feature": feature,
            "Absolute_target_correlation": abs(float(values.corr(y_all))),
            "Univariate_ROC_AUC": auc,
            "Unique_values": int(values.nunique()),
            "Feature_provenance": provenance.get(feature, "URL or numeric website feature"),
        })
    feature_audit = pd.DataFrame(audit_rows).sort_values("Univariate_ROC_AUC", ascending=False)
    feature_audit.to_csv(OUTPUT_DIR / "02_feature_audit.csv", index=False)

    usi = df["URLSimilarityIndex"]
    similarity_audit = pd.DataFrame([
        {
            "Rule": "URLSimilarityIndex < 100",
            "Rows": int((usi < 100).sum()),
            "Phishing_rate": float(y_all[usi < 100].mean()),
        },
        {
            "Rule": "URLSimilarityIndex == 100",
            "Rows": int((usi == 100).sum()),
            "Phishing_rate": float(y_all[usi == 100].mean()),
        },
        {
            "Rule": "80 <= URLSimilarityIndex < 100",
            "Rows": int(((usi >= 80) & (usi < 100)).sum()),
            "Phishing_rate": float(y_all[(usi >= 80) & (usi < 100)].mean()),
        },
    ])
    similarity_audit.to_csv(OUTPUT_DIR / "03_similarity_feature_audit.csv", index=False)

    # Part C: EDA figures.
    fig, ax = plt.subplots(figsize=(6, 4))
    class_counts = y_all.map({0: "Legitimate", 1: "Phishing"}).value_counts().reindex(["Legitimate", "Phishing"])
    class_counts.plot(kind="bar", ax=ax, color=["#4C78A8", "#F58518"])
    ax.set_title("Class distribution")
    ax.set_xlabel("Website class")
    ax.set_ylabel("Number of websites")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "04_eda_class_distribution.png", dpi=180)
    plt.close(fig)

    eda_features = [c for c in [
        "URLLength", "DomainLength", "NoOfSubDomain",
        "NoOfOtherSpecialCharsInURL", "IsHTTPS", "LineOfCode",
    ] if c in X_all.columns]
    eda_sample = X_all[eda_features].sample(n=min(10000, len(X_all)), random_state=RANDOM_STATE).copy()
    eda_sample["Class"] = y_all.loc[eda_sample.index].map({0: "Legitimate", 1: "Phishing"})
    n_columns = 3
    fig, axes = plt.subplots(2, n_columns, figsize=(13, 7.2))
    axes = np.asarray(axes).reshape(-1)
    axes = np.atleast_1d(axes)
    for ax, feature in zip(axes, eda_features):
        eda_sample.boxplot(column=feature, by="Class", ax=ax, showfliers=False)
        ax.set_title(feature)
        ax.set_xlabel("")
        ax.set_ylabel("Value")
    for ax in axes[len(eda_features):]:
        ax.axis("off")
    fig.suptitle("Selected feature distributions by class")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "05_eda_feature_distributions.png", dpi=180)
    plt.close(fig)

    top_corr = X_all.corrwith(y_all).abs().sort_values(ascending=False).dropna().head(12).index.tolist()
    corr_matrix = pd.concat([X_all[top_corr], y_all.rename("phishing_target")], axis=1).corr()
    fig, ax = plt.subplots(figsize=(10, 8))
    image = ax.imshow(corr_matrix.to_numpy(), cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(np.arange(len(corr_matrix.columns)), corr_matrix.columns, rotation=85, fontsize=8)
    ax.set_yticks(np.arange(len(corr_matrix.index)), corr_matrix.index, fontsize=8)
    fig.colorbar(image, ax=ax, shrink=.7, label="Correlation")
    ax.set_title("Correlation matrix of strongest features")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "06_eda_correlation_heatmap.png", dpi=180)
    plt.close(fig)

    # Part D: baseline supervised results and figures.
    baseline_results.reset_index().to_csv(OUTPUT_DIR / "07_baseline_model_results.csv", index=False)
    report_rows = []
    for name in ["Logistic Regression (baseline)", "Random Forest (baseline)"]:
        predictions = models[name].predict(X_test)
        report = classification_report(
            y_test, predictions, labels=[0, 1],
            target_names=["Legitimate", "Phishing"],
            output_dict=True, zero_division=0,
        )
        for class_name in ["Legitimate", "Phishing"]:
            report_rows.append({
                "Model": name,
                "Class": class_name,
                "Precision": report[class_name]["precision"],
                "Recall": report[class_name]["recall"],
                "F1": report[class_name]["f1-score"],
                "Support": int(report[class_name]["support"]),
            })
    pd.DataFrame(report_rows).to_csv(OUTPUT_DIR / "07_classification_reports.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for ax, name in zip(axes, ["Logistic Regression (baseline)", "Random Forest (baseline)"]):
        ConfusionMatrixDisplay.from_predictions(
            y_test, models[name].predict(X_test), labels=[0, 1],
            display_labels=["Legitimate", "Phishing"], ax=ax, colorbar=False,
        )
        ax.set_title(name)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "08_supervised_confusion_matrices.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 5))
    for name in ["Logistic Regression (baseline)", "Random Forest (baseline)"]:
        probability = models[name].predict_proba(X_test)[:, 1]
        false_positive_rate, true_positive_rate, _ = roc_curve(y_test, probability)
        ax.plot(false_positive_rate, true_positive_rate, label=f"{name} (AUC={roc_auc_score(y_test, probability):.3f})")
    ax.plot([0, 1], [0, 1], "--", color="grey", label="Chance")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("ROC curves for baseline models")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "09_supervised_roc_curves.png", dpi=180)
    plt.close(fig)

    # Part E: clustering results and figures.
    cluster_scores.to_csv(OUTPUT_DIR / "10_cluster_selection_scores.csv", index=False)

    # Show the two-dimensional feature structure before cluster membership is
    # displayed. This is an unlabeled PCA projection: the target label is not
    # used, and no cluster colours are applied yet.
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(proj[:, 0], proj[:, 1], s=8, alpha=.35, color="#4C78A8")
    ax.set_title("PCA projection before K-Means assignment")
    ax.set_xlabel("PCA component 1")
    ax.set_ylabel("PCA component 2")
    ax.text(
        .02, .98, "Unlabelled feature space", transform=ax.transAxes,
        va="top", ha="left", fontsize=9,
        bbox={"boxstyle": "round", "facecolor": "white", "alpha": .8},
    )
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "10_cluster_raw_pca_scatter.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(cluster_scores["K"], cluster_scores["Inertia"], "o-")
    axes[0].set_title("Elbow method")
    axes[0].set_xlabel("K")
    axes[0].set_ylabel("Inertia")
    axes[1].plot(cluster_scores["K"], cluster_scores["Silhouette"], "o-")
    axes[1].set_title("Silhouette scores")
    axes[1].set_xlabel("K")
    axes[1].set_ylabel("Silhouette score")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "11_cluster_selection.png", dpi=180)
    plt.close(fig)
    profile.reset_index().to_csv(OUTPUT_DIR / "12_cluster_profiles.csv", index=False)
    cluster_feature_profile.reset_index().to_csv(OUTPUT_DIR / "13_cluster_feature_profiles.csv", index=False)
    fig, ax = plt.subplots(figsize=(8, 5.5))
    cluster_colors = ["#4C78A8", "#E45756", "#59A14F", "#F28E2B", "#B279A2", "#76B7B2"]
    cluster_table = pd.DataFrame({"Cluster": cluster_ids, "Phishing": namespace["y_cluster_for_interpretation"].to_numpy()})
    for cluster_id in sorted(np.unique(cluster_ids)):
        mask = cluster_ids == cluster_id
        phishing_rate = 100 * cluster_table.loc[mask, "Phishing"].mean()
        ax.scatter(
            proj[mask, 0], proj[mask, 1], s=12, alpha=.55,
            color=cluster_colors[int(cluster_id) % len(cluster_colors)],
            label=f"Cluster {cluster_id} (n={mask.sum()}, phishing={phishing_rate:.1f}%)",
        )
    # Project the K-Means centroids into the same PCA display space.
    pca_model = namespace["PCA"](n_components=2, random_state=RANDOM_STATE).fit(namespace["Z"])
    centroid_projection = pca_model.transform(kmeans.cluster_centers_)
    ax.scatter(
        centroid_projection[:, 0], centroid_projection[:, 1],
        marker="X", s=150, color="black", edgecolor="white", linewidth=.8,
        label="K-Means centroids",
    )
    ax.set_title(f"K-Means cluster assignments and centroids (K={best_k})")
    ax.set_xlabel("PCA component 1")
    ax.set_ylabel("PCA component 2")
    ax.legend(fontsize=8, loc="best")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "14_cluster_pca_visualization.png", dpi=180)
    plt.close(fig)

    # Part F: cross-validation, tuning, feature selection, and a proxy-feature ablation.
    cross_val_score = namespace["cross_val_score"]
    cv = namespace["cv"]
    Xtune = namespace["Xtune"]
    ytune = namespace["ytune"]
    tuning_template = namespace["search"]
    tuning_space = tuning_template.param_distributions
    tuning_iterations = tuning_template.n_iter

    # URL-only and five-proxy CV are calculated with the same folds and
    # training-only subset as the full-feature CV experiment.
    url_only_features = [
        "URLLength", "DomainLength", "IsDomainIP", "TLDLength", "NoOfSubDomain",
        "HasObfuscation", "NoOfObfuscatedChar", "ObfuscationRatio",
        "NoOfLettersInURL", "LetterRatioInURL", "NoOfDegitsInURL", "DegitRatioInURL",
        "NoOfEqualsInURL", "NoOfQMarkInURL", "NoOfAmpersandInURL",
        "NoOfOtherSpecialCharsInURL", "SpacialCharRatioInURL", "IsHTTPS",
    ]
    url_only_features = [c for c in url_only_features if c in X_all.columns]
    proxy_features = [
        "URLSimilarityIndex", "URLCharProb", "TLDLegitimateProb",
        "URLTitleMatchScore", "DomainTitleMatchScore",
    ]
    proxy_reduced_features = [c for c in X_all.columns if c not in proxy_features]

    url_cv_scores = cross_val_score(
        rf_pipeline(n_estimators=50, max_depth=16),
        Xtune[url_only_features], ytune, cv=cv, scoring="f1", n_jobs=1,
    )
    proxy_cv_scores = cross_val_score(
        rf_pipeline(n_estimators=50, max_depth=16),
        Xtune[proxy_reduced_features], ytune, cv=cv, scoring="f1", n_jobs=1,
    )

    cv_rows = []
    for feature_set, scores in [
        ("All 50 features", cv_scores),
        ("18 URL structural features", url_cv_scores),
        ("45 features; five proxy features removed", proxy_cv_scores),
    ]:
        cv_rows.extend([
            {"Feature_set": feature_set, "Fold": i, "F1_phishing": score}
            for i, score in enumerate(scores, start=1)
        ])
        cv_rows.append({"Feature_set": feature_set, "Fold": "Mean", "F1_phishing": scores.mean()})
        cv_rows.append({"Feature_set": feature_set, "Fold": "Std", "F1_phishing": scores.std()})
    pd.DataFrame(cv_rows).to_csv(OUTPUT_DIR / "15_cross_validation_results.csv", index=False)

    def tune_feature_set(features, feature_set_name):
        feature_search = namespace["RandomizedSearchCV"](
            estimator=rf_pipeline(),
            param_distributions=tuning_space,
            n_iter=tuning_iterations,
            cv=cv,
            scoring="f1",
            random_state=RANDOM_STATE,
            n_jobs=1,
            verbose=0,
            refit=True,
        )
        feature_search.fit(Xtune[features], ytune)
        best_params = {
            key.replace("classifier__", ""): value
            for key, value in feature_search.best_params_.items()
        }
        model = rf_pipeline(**best_params)
        model.fit(namespace["X_train"][features], namespace["y_train"])
        result = evaluate_model(
            f"Tuned RF ({feature_set_name})", model,
            X_test[features], y_test,
        )[0]
        search_table = pd.DataFrame(feature_search.cv_results_).sort_values("rank_test_score")
        search_table.insert(0, "Feature_set", feature_set_name)
        return result, search_table

    url_tuned_result, url_search_table = tune_feature_set(
        url_only_features, "18 URL structural features",
    )
    proxy_tuned_result, proxy_search_table = tune_feature_set(
        proxy_reduced_features, "45 features; five proxy features removed",
    )
    full_search_table = pd.DataFrame(search.cv_results_).sort_values("rank_test_score")
    full_search_table.insert(0, "Feature_set", "All 50 features")
    pd.concat([full_search_table, url_search_table, proxy_search_table], ignore_index=True).to_csv(
        OUTPUT_DIR / "16_hyperparameter_search_results.csv", index=False,
    )
    importance.reset_index(name="Importance").rename(columns={"index": "Feature"}).to_csv(OUTPUT_DIR / "17_feature_importance.csv", index=False)
    fig, ax = plt.subplots(figsize=(8, 6))
    importance.head(15).sort_values().plot(kind="barh", ax=ax)
    ax.set_title("Random Forest top-15 feature importance")
    ax.set_xlabel("Importance")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "18_feature_importance.png", dpi=180)
    plt.close(fig)

    similarity_features = ["URLSimilarityIndex"]
    similarity_reduced_features = [c for c in X_all.columns if c not in similarity_features]

    similarity_reduced_model = rf_pipeline()
    similarity_reduced_model.fit(
        namespace["X_train"][similarity_reduced_features], namespace["y_train"]
    )
    similarity_reduced_result = evaluate_model(
        "Random Forest (without URLSimilarityIndex)", similarity_reduced_model,
        X_test[similarity_reduced_features], y_test,
    )[0]

    proxy_reduced_model = rf_pipeline()
    proxy_reduced_model.fit(
        namespace["X_train"][proxy_reduced_features], namespace["y_train"]
    )
    proxy_reduced_result = evaluate_model(
        "Random Forest (without five proxy features)", proxy_reduced_model,
        X_test[proxy_reduced_features], y_test,
    )[0]

    # URL-only baseline: structural URL measurements only.
    url_only_model = rf_pipeline()
    url_only_model.fit(namespace["X_train"][url_only_features], namespace["y_train"])
    url_only_result = evaluate_model(
        "Random Forest (URL-only structural features)", url_only_model,
        X_test[url_only_features], y_test,
    )[0]
    url_only_lr_model = namespace["lr_pipeline"]()
    url_only_lr_model.fit(namespace["X_train"][url_only_features], namespace["y_train"])
    url_only_lr_result = evaluate_model(
        "Logistic Regression (URL-only structural features)", url_only_lr_model,
        X_test[url_only_features], y_test,
    )[0]

    # Keep the Section 7 table and figures consistent: both baseline models
    # are shown with all features and with the URL-only structural feature set.
    supervised_results = pd.DataFrame([
        baseline_results.loc["Logistic Regression (baseline)"].to_dict() | {
            "Model": "Logistic Regression (all 50 features)"
        },
        baseline_results.loc["Random Forest (baseline)"].to_dict() | {
            "Model": "Random Forest (all 50 features)"
        },
        url_only_lr_result,
        url_only_result,
    ])
    supervised_results.to_csv(OUTPUT_DIR / "07_baseline_model_results.csv", index=False)

    classification_rows = []
    supervised_specs = [
        ("Logistic Regression (all 50 features)", models["Logistic Regression (baseline)"], X_test),
        ("Random Forest (all 50 features)", models["Random Forest (baseline)"], X_test),
        ("Logistic Regression (URL-only structural features)", url_only_lr_model, X_test[url_only_features]),
        ("Random Forest (URL-only structural features)", url_only_model, X_test[url_only_features]),
    ]
    for name, fitted_model, X_evaluate in supervised_specs:
        predictions = fitted_model.predict(X_evaluate)
        report = classification_report(
            y_test, predictions, labels=[0, 1],
            target_names=["Legitimate", "Phishing"],
            output_dict=True, zero_division=0,
        )
        for class_name in ["Legitimate", "Phishing"]:
            classification_rows.append({
                "Model": name,
                "Class": class_name,
                "Precision": report[class_name]["precision"],
                "Recall": report[class_name]["recall"],
                "F1": report[class_name]["f1-score"],
                "Support": int(report[class_name]["support"]),
            })
    pd.DataFrame(classification_rows).to_csv(OUTPUT_DIR / "07_classification_reports.csv", index=False)

    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    for ax, (name, fitted_model, X_evaluate) in zip(axes.ravel(), supervised_specs):
        predictions = fitted_model.predict(X_evaluate)
        matrix = namespace["confusion_matrix"](y_test, predictions, labels=[0, 1])
        ConfusionMatrixDisplay.from_predictions(
            y_test, predictions, labels=[0, 1],
            display_labels=["Legitimate", "Phishing"], ax=ax, colorbar=False,
            values_format="d",
        )
        ax.set_title(f"{name}\nFP={matrix[0, 1]}, FN={matrix[1, 0]}", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "08_supervised_confusion_matrices.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 6))
    for name, fitted_model, X_evaluate in supervised_specs:
        probability = fitted_model.predict_proba(X_evaluate)[:, 1]
        false_positive_rate, true_positive_rate, _ = roc_curve(y_test, probability)
        ax.plot(
            false_positive_rate, true_positive_rate,
            label=f"{name} (AUC={roc_auc_score(y_test, probability):.4f})",
        )
    ax.plot([0, 1], [0, 1], "--", color="grey", label="Chance")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("ROC curves: full-feature and URL-only models")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "09_supervised_roc_curves.png", dpi=180)
    plt.close(fig)

    reduced_results = pd.DataFrame([
        {"Feature_set": "49 features; URLSimilarityIndex removed", **similarity_reduced_result},
        {"Feature_set": "45 features; five proxy features removed", **proxy_reduced_result},
        {"Feature_set": f"{len(url_only_features)} URL structural features", **url_only_result},
    ])
    reduced_results.to_csv(OUTPUT_DIR / "19_proxy_feature_ablation.csv", index=False)
    similarity_reduced_metrics = {
        key: similarity_reduced_result[key]
        for key in [
            "Accuracy", "Precision_phishing", "Recall_phishing", "F1_phishing",
            "ROC_AUC_phishing", "Specificity_legitimate", "False_positive", "False_negative",
        ]
    }
    proxy_tuned_metrics = {
        key: proxy_tuned_result[key]
        for key in [
            "Accuracy", "Precision_phishing", "Recall_phishing", "F1_phishing",
            "ROC_AUC_phishing", "Specificity_legitimate", "False_positive", "False_negative",
        ]
    }
    url_only_metrics = {
        key: url_only_result[key]
        for key in [
            "Accuracy", "Precision_phishing", "Recall_phishing", "F1_phishing",
            "ROC_AUC_phishing", "Specificity_legitimate", "False_positive", "False_negative",
        ]
    }

    # URL-only CV row: use the same configuration evaluated by url_cv_scores,
    # refit on all training rows, then evaluate once on the untouched test set.
    url_cv_model = rf_pipeline(n_estimators=50, max_depth=16)
    url_cv_model.fit(namespace["X_train"][url_only_features], namespace["y_train"])
    url_cv_result = evaluate_model(
        "RF URL-only with CV", url_cv_model,
        X_test[url_only_features], y_test,
    )[0]
    url_cv_metrics = {
        key: url_cv_result[key]
        for key in [
            "Accuracy", "Precision_phishing", "Recall_phishing", "F1_phishing",
            "ROC_AUC_phishing", "Specificity_legitimate", "False_positive", "False_negative",
        ]
    }
    url_tuned_metrics = {
        key: url_tuned_result[key]
        for key in [
            "Accuracy", "Precision_phishing", "Recall_phishing", "F1_phishing",
            "ROC_AUC_phishing", "Specificity_legitimate", "False_positive", "False_negative",
        ]
    }

    def metric_row(name):
        return final_results.loc[name, [
            "Accuracy", "Precision_phishing", "Recall_phishing",
            "F1_phishing", "ROC_AUC_phishing", "Specificity_legitimate",
            "False_positive", "False_negative",
        ]].to_dict()

    # Exact report table requested in Section 9.4.
    improvement_table = pd.DataFrame([
        {"Model_version": "RF baseline", "Features": "All 50 numeric features", "CV_used": "No", "Tuning_used": "No", **metric_row("Random Forest (baseline)")},
        {"Model_version": "RF URL-only baseline", "Features": f"{len(url_only_features)} URL structural features", "CV_used": "No", "Tuning_used": "No", **url_only_metrics},
        {"Model_version": "RF URL-only with CV", "Features": f"{len(url_only_features)} URL structural features", "CV_used": "Yes", "Tuning_used": "No", **url_cv_metrics},
        {"Model_version": "Tuned RF URL-only", "Features": f"{len(url_only_features)} URL structural features", "CV_used": "Yes", "Tuning_used": "Yes", **url_tuned_metrics},
        {"Model_version": "RF without five proxy features", "Features": f"{len(proxy_reduced_features)} reduced features", "CV_used": "Yes", "Tuning_used": "Yes", **proxy_tuned_metrics},
    ])
    # Keep the six columns required by the assignment as the first columns,
    # while retaining the full metrics for transparent checking and discussion.
    required_columns = ["Model_version", "Features", "CV_used", "Tuning_used", "Accuracy", "F1_phishing"]
    detailed_columns = required_columns + [
        "Precision_phishing", "Recall_phishing", "ROC_AUC_phishing",
        "Specificity_legitimate", "False_positive", "False_negative",
    ]
    improvement_table = improvement_table[detailed_columns]
    improvement_table.to_csv(OUTPUT_DIR / "20_improvement_comparison.csv", index=False)
    error_table = improvement_table[["Model_version", "False_positive", "False_negative"]].copy()
    error_table.to_csv(OUTPUT_DIR / "21_improvement_error_counts.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    score_min = max(0.0, float(improvement_table[["Accuracy", "F1_phishing"]].min().min()) - 0.001)
    improvement_table.set_index("Model_version")[["Accuracy", "F1_phishing"]].plot(
        kind="bar", ax=axes[0], ylim=(score_min, 1.0001), rot=20,
    )
    axes[0].set_title("Scores across feature sets")
    axes[0].set_ylabel("Score")
    error_table.set_index("Model_version")[["False_positive", "False_negative"]].plot(
        kind="bar", ax=axes[1], rot=20,
    )
    axes[1].set_title("Held-out test errors")
    axes[1].set_ylabel("Number of errors")
    axes[1].legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "21_improvement_comparison.png", dpi=180)
    plt.close(fig)

    # Part G: paper comparison. Use baseline models for the closest comparison.
    paper_comparison = pd.DataFrame([
        {
            "Model": "Random Forest",
            "Paper_Accuracy": .9333, "Our_Accuracy": baseline_results.loc["Random Forest (baseline)", "Accuracy"],
            "Paper_Precision": .9231, "Our_Precision": baseline_results.loc["Random Forest (baseline)", "Precision_phishing"],
            "Paper_Recall": .9524, "Our_Recall": baseline_results.loc["Random Forest (baseline)", "Recall_phishing"],
            "Paper_F1": .9375, "Our_F1": baseline_results.loc["Random Forest (baseline)", "F1_phishing"],
            "Paper_ROC_AUC": .9238, "Our_ROC_AUC": baseline_results.loc["Random Forest (baseline)", "ROC_AUC_phishing"],
        },
        {
            "Model": "Logistic Regression",
            "Paper_Accuracy": .6583, "Our_Accuracy": baseline_results.loc["Logistic Regression (baseline)", "Accuracy"],
            "Paper_Precision": .8667, "Our_Precision": baseline_results.loc["Logistic Regression (baseline)", "Precision_phishing"],
            "Paper_Recall": .6118, "Our_Recall": baseline_results.loc["Logistic Regression (baseline)", "Recall_phishing"],
            "Paper_F1": .7172, "Our_F1": baseline_results.loc["Logistic Regression (baseline)", "F1_phishing"],
            "Paper_ROC_AUC": .6610, "Our_ROC_AUC": baseline_results.loc["Logistic Regression (baseline)", "ROC_AUC_phishing"],
        },
    ])
    paper_comparison.to_csv(OUTPUT_DIR / "22_paper_comparison.csv", index=False)

    # Paper-protocol reproduction audit. The paper says to use the original
    # dataset, an 80/20 stratified split, categorical encoding, and 5-fold CV,
    # but it does not publish the seed, exact encoding, hyperparameter grid, or
    # the 120-row test selection implied by its confusion matrices. This is the
    # closest executable protocol using the original rows and all available
    # numeric predictors, without the project's duplicate-URL removal.
    paper_df = raw.copy()
    paper_label_column = [c for c in paper_df.columns if str(c).strip().lower() == "label"][0]
    paper_y = (pd.to_numeric(paper_df[paper_label_column], errors="raise") == 0).astype(int)
    paper_excluded = ["FILENAME", "URL", "Domain", "TLD", "Title", paper_label_column]
    paper_numeric = paper_df.drop(columns=[c for c in paper_excluded if c in paper_df.columns])
    paper_numeric = paper_numeric.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan).astype("float32")
    paper_X_train, paper_X_test, paper_y_train, paper_y_test = namespace["train_test_split"](
        paper_numeric, paper_y, test_size=0.20, stratify=paper_y, random_state=RANDOM_STATE,
    )
    paper_rf = namespace["Pipeline"]([
        ("imputer", namespace["SimpleImputer"](strategy="median")),
        ("classifier", namespace["RandomForestClassifier"](
            n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1,
        )),
    ])
    paper_lr = namespace["Pipeline"]([
        ("imputer", namespace["SimpleImputer"](strategy="median")),
        ("scaler", namespace["StandardScaler"]()),
        ("classifier", namespace["LogisticRegression"](
            max_iter=1200, random_state=RANDOM_STATE,
        )),
    ])
    paper_rf.fit(paper_X_train, paper_y_train)
    paper_lr.fit(paper_X_train, paper_y_train)
    paper_rf_result = evaluate_model(
        "Random Forest (closest paper protocol)", paper_rf, paper_X_test, paper_y_test,
    )[0]
    paper_lr_result = evaluate_model(
        "Logistic Regression (closest paper protocol)", paper_lr, paper_X_test, paper_y_test,
    )[0]
    paper_protocol = pd.DataFrame([
        {
            "Model": "Random Forest",
            "Paper_accuracy": 0.9333,
            "Our_closest_protocol_accuracy": paper_rf_result["Accuracy"],
            "Paper_precision": 0.9231,
            "Our_closest_protocol_precision": paper_rf_result["Precision_phishing"],
            "Paper_recall": 0.9524,
            "Our_closest_protocol_recall": paper_rf_result["Recall_phishing"],
            "Paper_specificity": 0.9123,
            "Our_closest_protocol_specificity": paper_rf_result["Specificity_legitimate"],
            "Paper_F1": 0.9375,
            "Our_closest_protocol_F1": paper_rf_result["F1_phishing"],
            "Our_test_rows": len(paper_y_test),
        },
        {
            "Model": "Logistic Regression",
            "Paper_accuracy": 0.6583,
            "Our_closest_protocol_accuracy": paper_lr_result["Accuracy"],
            "Paper_precision": 0.8667,
            "Our_closest_protocol_precision": paper_lr_result["Precision_phishing"],
            "Paper_recall": 0.6118,
            "Our_closest_protocol_recall": paper_lr_result["Recall_phishing"],
            "Paper_specificity": 0.7714,
            "Our_closest_protocol_specificity": paper_lr_result["Specificity_legitimate"],
            "Paper_F1": 0.7172,
            "Our_closest_protocol_F1": paper_lr_result["F1_phishing"],
            "Our_test_rows": len(paper_y_test),
        },
    ])
    paper_protocol.to_csv(OUTPUT_DIR / "24_paper_protocol_reproduction.csv", index=False)

    # Make the report-facing comparison artifact use the same closest-paper
    # protocol as the detailed audit above, rather than the cleaned/deduplicated
    # project baseline used in the other experiments.
    paper_comparison = paper_protocol.rename(columns={
        "Paper_accuracy": "Paper_Accuracy",
        "Our_closest_protocol_accuracy": "Our_Accuracy",
        "Paper_precision": "Paper_Precision",
        "Our_closest_protocol_precision": "Our_Precision",
        "Paper_recall": "Paper_Recall",
        "Our_closest_protocol_recall": "Our_Recall",
        "Paper_specificity": "Paper_Specificity",
        "Our_closest_protocol_specificity": "Our_Specificity",
        "Paper_F1": "Paper_F1",
        "Our_closest_protocol_F1": "Our_F1",
    })[[
        "Model", "Paper_Accuracy", "Our_Accuracy", "Paper_Precision",
        "Our_Precision", "Paper_Recall", "Our_Recall", "Paper_Specificity",
        "Our_Specificity", "Paper_F1", "Our_F1", "Our_test_rows",
    ]]
    paper_comparison.to_csv(OUTPUT_DIR / "22_paper_comparison.csv", index=False)
    paper_protocol_notes = pd.DataFrame([
        {"Setting": "Dataset rows", "Paper_statement": "235,795 rows", "Implemented": "235,795 original rows; no URL deduplication"},
        {"Setting": "Features", "Paper_statement": "54 features; categorical fields encoded", "Implemented": "50 numeric predictors; exact categorical encoding not specified in paper"},
        {"Setting": "Split", "Paper_statement": "Stratified 80/20", "Implemented": "Stratified 80/20, random_state=42"},
        {"Setting": "Cross-validation", "Paper_statement": "5-fold CV", "Implemented": "Not sufficient to reproduce exact final model because the paper omits the search grid and seed"},
        {"Setting": "Test size", "Paper_statement": "Implied by 80/20: approximately 47,159 rows", "Implemented": "47,159 rows"},
        {"Setting": "Published confusion matrices", "Paper_statement": "Matrices contain 120 observations", "Implemented": "Cannot select the same 120 observations because the paper does not identify them"},
    ])
    paper_protocol_notes.to_csv(OUTPUT_DIR / "25_paper_protocol_notes.csv", index=False)

    artifact_guide = pd.DataFrame([
        {"Artifact": "01_dataset_summary.csv", "Report_section": "4.1 Dataset acquisition", "Use": "Dataset size, labels, and cleaning counts"},
        {"Artifact": "02_descriptive_statistics.csv", "Report_section": "5.1 Descriptive statistics", "Use": "Count, mean, standard deviation, minimum, quartiles, and maximum"},
        {"Artifact": "02_feature_audit.csv", "Report_section": "3.5 Feature-engineering limitations", "Use": "Feature strength and provenance"},
        {"Artifact": "03_similarity_feature_audit.csv", "Report_section": "3.5 Feature-engineering limitations / 11 Discussion", "Use": "Evidence for the similarity-feature concern"},
        {"Artifact": "04_eda_class_distribution.png", "Report_section": "5.2 Class distribution", "Use": "Class-count bar chart"},
        {"Artifact": "05_eda_feature_distributions.png", "Report_section": "5.4 Feature distributions", "Use": "URL, domain, subdomain, special-character, HTTPS, and webpage-code boxplots"},
        {"Artifact": "06_eda_correlation_heatmap.png", "Report_section": "5.5 Correlation analysis", "Use": "Correlation visualization"},
        {"Artifact": "07_baseline_model_results.csv", "Report_section": "7 Supervised results", "Use": "Accuracy, precision, recall, F1, and ROC-AUC"},
        {"Artifact": "07_classification_reports.csv", "Report_section": "7 Supervised results", "Use": "Per-class precision, recall, F1, and support"},
        {"Artifact": "08_supervised_confusion_matrices.png", "Report_section": "7 Supervised results", "Use": "False positives and false negatives"},
        {"Artifact": "09_supervised_roc_curves.png", "Report_section": "7 Supervised results", "Use": "ROC curves and AUC"},
        {"Artifact": "10_cluster_selection_scores.csv / 11_cluster_selection.png", "Report_section": "8.2 Choosing K", "Use": "Elbow and silhouette evidence"},
        {"Artifact": "10_cluster_raw_pca_scatter.png", "Report_section": "8.1 Clustering preparation", "Use": "Unlabelled PCA projection before K-Means assignment"},
        {"Artifact": "12_cluster_profiles.csv / 13_cluster_feature_profiles.csv", "Report_section": "8.4 Cluster interpretation", "Use": "Cluster size and feature profiles"},
        {"Artifact": "14_cluster_pca_visualization.png", "Report_section": "8.3 Cluster visualization", "Use": "PCA cluster plot"},
        {"Artifact": "15_cross_validation_results.csv", "Report_section": "9.1 Cross-validation", "Use": "Fold scores, mean, and standard deviation"},
        {"Artifact": "16_hyperparameter_search_results.csv", "Report_section": "9.2 Hyperparameter tuning", "Use": "Search configurations and scores"},
        {"Artifact": "17_feature_importance.csv / 18_feature_importance.png", "Report_section": "9.3 Feature selection", "Use": "Top-feature ranking"},
        {"Artifact": "19_proxy_feature_ablation.csv", "Report_section": "9.3 Feature selection / 11 Discussion", "Use": "Single-feature, five-proxy, and URL-only ablation results"},
        {"Artifact": "20_improvement_comparison.csv / 21_improvement_comparison.png", "Report_section": "9.4 Improvement comparison", "Use": "Required five-row comparison table plus held-out error figure"},
        {"Artifact": "21_improvement_error_counts.csv", "Report_section": "9.4 Improvement comparison", "Use": "Exact false-positive and false-negative counts"},
        {"Artifact": "22_paper_comparison.csv", "Report_section": "10 Comparison with published paper", "Use": "Paper versus reproduced metrics"},
        {"Artifact": "24_paper_protocol_reproduction.csv / 25_paper_protocol_notes.csv", "Report_section": "10 Comparison with published paper / 11 Discussion", "Use": "Closest executable paper-protocol result and reproducibility limitations"},
    ])
    artifact_guide.to_csv(OUTPUT_DIR / "23_artifact_guide.csv", index=False)
    (OUTPUT_DIR / "README.md").write_text(
        "These are the curated artifacts for the assignment report. Use 23_artifact_guide.csv to map each file to its report section.\n",
        encoding="utf-8",
    )

    print("Curated artifacts written to:", OUTPUT_DIR)
    print("Selected clustering K:", best_k)
    print("Proxy-feature ablation:")
    print(reduced_results.round(4).to_string(index=False))


if __name__ == "__main__":
    namespace = execute_notebook()
    clean_outputs()
    curate(namespace)
