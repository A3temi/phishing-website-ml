"""Explain the report's tuned URL-only Random Forest using permutation SHAP.

Run with the project's numpy, pandas, scikit-learn, and matplotlib dependencies:
    python run_shap_analysis.py /path/to/PhiUSIIL_Phishing_URL_Dataset.csv

The script also accepts the project's GitHub ZIP. Two report-ready figures are
saved next to this script by default. It never visits any URLs in the dataset.
"""

import argparse
from contextlib import contextmanager
from pathlib import Path
from zipfile import ZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline


SEED = 42
TEST_SAMPLE = 200
REFERENCE_SAMPLE = 12
PERMUTATION_PAIRS = 16
DATASET = "PhiUSIIL_Phishing_URL_Dataset.csv"
URL_FEATURES = [
    "URLLength", "DomainLength", "IsDomainIP", "TLDLength", "NoOfSubDomain",
    "HasObfuscation", "NoOfObfuscatedChar", "ObfuscationRatio",
    "NoOfLettersInURL", "LetterRatioInURL", "NoOfDegitsInURL", "DegitRatioInURL",
    "NoOfEqualsInURL", "NoOfQMarkInURL", "NoOfAmpersandInURL",
    "NoOfOtherSpecialCharsInURL", "SpacialCharRatioInURL", "IsHTTPS",
]


@contextmanager
def open_dataset(path):
    if not path.name.lower().endswith(".zip"):
        with path.open("rb") as dataset:
            yield dataset
        return

    with ZipFile(path) as archive:
        matches = [name for name in archive.namelist() if Path(name).name == DATASET]
        if len(matches) != 1:
            raise ValueError(f"Expected one {DATASET} in {path}")
        with archive.open(matches[0]) as dataset:
            yield dataset


def estimate_shap(classifier, subjects, reference):
    """Average marginal contributions over paired forward/reverse feature orders."""
    rng = np.random.default_rng(SEED)
    subject_count, feature_count = subjects.shape
    reference_count = len(reference)
    baseline = classifier.predict_proba(reference)[:, 1].mean()
    totals = np.zeros_like(subjects, dtype=np.float64)

    for pair_index in range(PERMUTATION_PAIRS):
        order = rng.permutation(feature_count)
        for permutation in (order, order[::-1]):
            # All reference rows supply the missing features at each step.
            current = np.broadcast_to(
                reference, (subject_count, reference_count, feature_count)
            ).copy()
            path = np.empty((feature_count, *current.shape), dtype=current.dtype)
            for step, feature in enumerate(permutation):
                current[:, :, feature] = subjects[:, None, feature]
                path[step] = current
            probability = classifier.predict_proba(path.reshape(-1, feature_count))[:, 1]
            step_means = probability.reshape(
                feature_count, subject_count, reference_count
            ).mean(axis=2)
            contributions = np.diff(
                step_means, axis=0, prepend=np.full((1, subject_count), baseline)
            )
            totals[:, permutation] += contributions.T

        if pair_index == PERMUTATION_PAIRS // 2 - 1:
            first_half = totals.copy()

    values = totals / (2 * PERMUTATION_PAIRS)
    half_size = PERMUTATION_PAIRS
    expected = classifier.predict_proba(subjects)[:, 1]
    np.testing.assert_allclose(baseline + values.sum(axis=1), expected, atol=1e-8)
    return baseline, values, first_half / half_size, (totals - first_half) / half_size


def save_global_plot(importance, output):
    top = importance.head(10).sort_values()
    fig, ax = plt.subplots(figsize=(7.4, 4.4), layout="constrained")
    ax.barh(top.index, top * 100, color="#2563A5")
    ax.set_xlabel("Mean absolute SHAP value (percentage points)")
    ax.set_title(f"Feature influence across {TEST_SAMPLE} test records", loc="left")
    fig.savefig(output / "figure_9_5a_shap_feature_importance.png", dpi=250)
    plt.close(fig)


def save_case_plot(contributions, baseline, probability, output):
    largest = contributions.abs().nlargest(8).index
    displayed = contributions.loc[largest]
    displayed = pd.concat([
        displayed, pd.Series({"Other features (sum)": contributions.drop(largest).sum()})
    ]).iloc[::-1]
    bar_colors = np.where(displayed < 0, "#2563A5", "#BA3B39")
    fig, ax = plt.subplots(figsize=(7.4, 4.5), layout="constrained")
    ax.barh(displayed.index, displayed * 100, color=bar_colors)
    ax.axvline(0, color="#333333", linewidth=.8)
    ax.set_xlabel("Contribution to predicted phishing probability (percentage points)")
    ax.set_title(
        f"A missed phishing case · reference {baseline:.1%}, prediction {probability:.1%}",
        loc="left",
    )
    fig.savefig(output / "figure_9_5b_shap_missed_phishing_case.png", dpi=250)
    plt.close(fig)


def main(dataset_path, output):
    output.mkdir(parents=True, exist_ok=True)
    with open_dataset(dataset_path) as dataset:
        all_rows = pd.read_csv(dataset, usecols=["URL", "label", *URL_FEATURES], low_memory=False)

    conflicting = all_rows.groupby("URL", dropna=False)["label"].nunique(dropna=False)
    if conflicting.gt(1).any():
        raise ValueError("Some repeated URLs have conflicting labels.")
    cleaned = all_rows.drop_duplicates(subset="URL", keep="first").reset_index(drop=True)
    target = cleaned["label"].eq(0).astype(int)
    predictors = cleaned[URL_FEATURES].apply(pd.to_numeric, errors="coerce").replace(
        [np.inf, -np.inf], np.nan
    ).astype("float32")
    train, test, train_label, test_label = train_test_split(
        predictors, target, test_size=.2, random_state=SEED, stratify=target
    )
    print(f"Training tuned Random Forest on {len(train):,} records", flush=True)
    model = make_pipeline(
        SimpleImputer(strategy="median"),
        RandomForestClassifier(
            n_estimators=90, max_features=.7, min_samples_leaf=2, max_depth=None,
            random_state=SEED, n_jobs=-1,
        ),
    ).fit(train, train_label)
    prediction = model.predict(test)
    phishing_probability = model.predict_proba(test)[:, 1]
    tn, fp, fn, tp = confusion_matrix(test_label, prediction, labels=[0, 1]).ravel()
    print(
        f"Test rows={len(test):,}, FP={fp}, FN={fn}, F1={f1_score(test_label, prediction):.7%}, "
        f"AUC={roc_auc_score(test_label, phishing_probability):.12f}",
        flush=True,
    )
    if (len(test), fp, fn) != (47074, 17, 108):
        print("The report lists 47,074 test records, 17 false positives, and 108 false negatives.", flush=True)
    ties = np.isclose(phishing_probability, .5, rtol=0, atol=1e-12)
    print(f"Cases near the 0.5 threshold: {int(ties.sum())}", flush=True)

    # Select the middle missed case by predicted phishing probability.
    missed = np.flatnonzero((test_label.to_numpy() == 1) & (prediction == 0))
    missed = missed[np.argsort(phishing_probability[missed], kind="stable")]
    case = int(missed[(len(missed) - 1) // 2])
    sample = test.sample(n=TEST_SAMPLE, random_state=SEED)
    reference = train.sample(n=REFERENCE_SAMPLE, random_state=SEED)
    imputer, classifier = model.steps[0][1], model.steps[1][1]
    subjects = imputer.transform(pd.concat([sample, test.iloc[[case]]]))
    print("Estimating SHAP values from 32 feature orders", flush=True)
    baseline, values, first_half, second_half = estimate_shap(
        classifier, subjects, imputer.transform(reference)
    )

    importance = pd.Series(np.abs(values[:-1]).mean(axis=0), index=URL_FEATURES)
    importance = importance.sort_values(ascending=False)
    case_values = pd.Series(values[-1], index=URL_FEATURES)
    probability = phishing_probability[case]
    save_global_plot(importance, output)
    save_case_plot(case_values, baseline, probability, output)

    for label, block in (("First half", first_half), ("Second half", second_half)):
        order = np.abs(block[:-1]).mean(axis=0).argsort()[::-1]
        print(f"{label} top three:", [URL_FEATURES[int(i)] for i in order[:3]])
    print("Overall top three:", importance.head(3).to_dict())
    print(f"Missed case row index: {test.index[case]}")
    print(f"Reference baseline={baseline:.6%}, phishing probability={probability:.6%}")
    print("Largest negative contributions:", case_values.nsmallest(3).to_dict())
    print(f"Plots saved to {output.resolve()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("dataset", type=Path, help="PhiUSIIL CSV or repository ZIP")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    main(args.dataset, args.output)
