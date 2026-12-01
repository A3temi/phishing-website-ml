import os

os.environ.setdefault('MPLBACKEND', 'Agg')

from pathlib import Path
from zipfile import ZipFile
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, roc_curve, confusion_matrix, ConfusionMatrixDisplay,
                             classification_report, silhouette_score)

RANDOM_STATE = 42
TEST_SIZE = 0.20
MAX_ROWS = None
TUNING_MAX_ROWS = 12000
CLUSTER_MAX_ROWS = 3500

CSV_NAME = 'PhiUSIIL_Phishing_URL_Dataset.csv'
DATA_FILE = Path(__file__).resolve().with_name(CSV_NAME) if '__file__' in globals() else Path(CSV_NAME)

if DATA_FILE.suffix.lower() == '.zip':
    with ZipFile(DATA_FILE) as archive:
        member = next(name for name in archive.namelist() if Path(name).name == CSV_NAME)
        with archive.open(member) as dataset:
            raw = pd.read_csv(dataset, low_memory=False)
else:
    raw = pd.read_csv(DATA_FILE, low_memory=False)

print('Original dataset:', raw.shape)

df = raw.copy()
df.columns = df.columns.astype(str).str.strip()
label_columns = [c for c in df.columns if c.lower() == 'label']
if len(label_columns) != 1:
    raise KeyError(f'Expected one label column (label or Label). Found: {label_columns}. Columns: {df.columns.tolist()}')
df = df.rename(columns={label_columns[0]: 'Label'})
print('Missing values in original dataset:', int(df.isna().sum().sum()))
print('Duplicate full rows:', int(df.duplicated().sum()))
if 'URL' in df.columns:
    duplicated_url_count = int(df.duplicated(subset='URL').sum())
    print('Repeated URL rows:', duplicated_url_count)
    contradictory = df.groupby('URL', dropna=False)['Label'].nunique(dropna=False).gt(1).sum()
    if contradictory:
        raise ValueError(f'{contradictory} URL(s) have conflicting labels. Resolve these before training.')
    df = df.drop_duplicates(subset='URL', keep='first').reset_index(drop=True)
else:
    df = df.drop_duplicates().reset_index(drop=True)

df['Label'] = pd.to_numeric(df['Label'], errors='raise').astype(int)
assert set(df['Label'].unique()) == {0, 1}, 'Unexpected labels: check source dataset.'
# Make phishing the positive class.
df['phishing_target'] = (df['Label'] == 0).astype(int)
text_or_identifier = ['FILENAME', 'URL', 'Domain', 'TLD', 'Title']
feature_candidates = df.drop(columns=['Label', 'phishing_target'] + [c for c in text_or_identifier if c in df.columns])
X_all = feature_candidates.apply(pd.to_numeric, errors='coerce').replace([np.inf, -np.inf], np.nan)
X_all = X_all.loc[:, X_all.notna().any(axis=0)].astype('float32')
y_all = df['phishing_target']
if MAX_ROWS is not None and MAX_ROWS < len(df):
    X_all, _, y_all, _ = train_test_split(X_all, y_all, train_size=MAX_ROWS,
                                           stratify=y_all, random_state=RANDOM_STATE)
    print('DEVELOPMENT SUBSAMPLE enabled:', MAX_ROWS)

print(f'Clean dataset: {len(df):,} unique URLs/rows; {X_all.shape[1]} usable numeric features')
print('Classes: 0=legitimate, 1=phishing')
summary = y_all.value_counts().sort_index().rename(index={0:'Legitimate',1:'Phishing'}).to_frame('Count')
summary['Percentage'] = (summary['Count'] / len(y_all) * 100).round(2)
print(summary)

print(X_all.describe().T.round(3).head(20))
missing = X_all.isna().sum().sort_values(ascending=False)
print('Missing values by feature (nonzero only):')
print(missing[missing > 0].to_frame('missing'))

fig, ax = plt.subplots(figsize=(6, 4))
y_all.map({0:'Legitimate',1:'Phishing'}).value_counts().reindex(['Legitimate','Phishing']).plot(kind='bar', ax=ax, rot=0)
ax.set(title='Website class distribution', xlabel='Website label', ylabel='Count')
fig.tight_layout()
plt.close()

plot_features = [c for c in ['URLLength','DomainLength','NoOfSubDomain','CharContinuationRate'] if c in X_all.columns]
if not plot_features:
    plot_features = X_all.columns[:4].tolist()
eda_rows = X_all.sample(n=min(10000, len(X_all)), random_state=RANDOM_STATE).copy()
eda_rows['Type'] = y_all.loc[eda_rows.index].map({0:'Legitimate',1:'Phishing'})
fig, axes = plt.subplots(1, len(plot_features), figsize=(4.4*len(plot_features), 3.8))
axes = np.atleast_1d(axes)
for ax, name in zip(axes, plot_features):
    eda_rows.boxplot(column=name, by='Type', ax=ax, showfliers=False)
    ax.figure.suptitle('')
    ax.set_title(name); ax.set_xlabel('')
fig.tight_layout()
plt.close()

correlations = X_all.corrwith(y_all).abs().sort_values(ascending=False).dropna()
print('Top 12 |Pearson correlation| with phishing target:')
print(correlations.head(12).rename('abs_correlation').to_frame())
selected_eda = correlations.head(min(12,len(correlations))).index.tolist()
if selected_eda:
    corr_plot = pd.concat([X_all[selected_eda], y_all.rename('phishing_target')], axis=1).corr()
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(corr_plot.to_numpy(), cmap='coolwarm', vmin=-1, vmax=1)
    ax.set_xticks(np.arange(len(corr_plot.columns)), corr_plot.columns, rotation=85, fontsize=8)
    ax.set_yticks(np.arange(len(corr_plot.index)), corr_plot.index, fontsize=8)
    fig.colorbar(im, ax=ax, shrink=.7)
    ax.set_title('Correlation matrix: strongest related features')
    fig.tight_layout()
    plt.close()

X_train, X_test, y_train, y_test = train_test_split(
    X_all, y_all, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y_all)
print('Train:', X_train.shape, 'Test:', X_test.shape)

def rf_pipeline(**model_kwargs):
    args = dict(n_estimators=80, random_state=RANDOM_STATE, n_jobs=-1, min_samples_leaf=2)
    args.update(model_kwargs)
    return Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('classifier', RandomForestClassifier(**args)),
    ])

def lr_pipeline(C=1.0):
    return Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler()),
        ('classifier', LogisticRegression(C=C, max_iter=1200, random_state=RANDOM_STATE)),
    ])

def evaluate_model(name, fitted_model, X_evaluate=X_test, y_evaluate=y_test):
    start = time.perf_counter()
    pred = fitted_model.predict(X_evaluate)
    prob = fitted_model.predict_proba(X_evaluate)[:,1]
    runtime = time.perf_counter() - start
    tn, fp, fn, tp = confusion_matrix(y_evaluate, pred, labels=[0,1]).ravel()
    row = {
        'Model': name,
        'Accuracy': accuracy_score(y_evaluate, pred),
        'Precision_phishing': precision_score(y_evaluate, pred, zero_division=0),
        'Recall_phishing': recall_score(y_evaluate, pred, zero_division=0),
        'F1_phishing': f1_score(y_evaluate, pred, zero_division=0),
        'ROC_AUC_phishing': roc_auc_score(y_evaluate, prob),
        'Specificity_legitimate': tn/(tn+fp) if (tn+fp) else np.nan,
        'False_positive': fp, 'False_negative': fn,
        'Predict_seconds': round(runtime, 3),
    }
    return row, pred, prob

models = {}
results = []
for name, model in [('Random Forest (baseline)', rf_pipeline()),
                    ('Logistic Regression (baseline)', lr_pipeline())]:
    print('Training:', name)
    model.fit(X_train, y_train)
    models[name] = model
    result, predictions, probabilities = evaluate_model(name, model)
    results.append(result)
    print(name, ': Accuracy =', round(result['Accuracy'], 4),
          ' F1(phishing) =', round(result['F1_phishing'], 4))

baseline_results = pd.DataFrame(results).set_index('Model')
print(baseline_results.round(4))

for name in ['Random Forest (baseline)', 'Logistic Regression (baseline)']:
    model = models[name]
    row, pred, prob = evaluate_model(name, model)
    print('\n', name)
    print(classification_report(y_test, pred, labels=[0,1], target_names=['Legitimate','Phishing'], zero_division=0))
    fig, ax = plt.subplots(figsize=(4.6,3.8))
    ConfusionMatrixDisplay.from_predictions(y_test, pred, labels=[0,1],
        display_labels=['Legitimate','Phishing'], ax=ax, colorbar=False)
    ax.set_title(name)
    fig.tight_layout()
    plt.close()

fig, ax = plt.subplots(figsize=(6.5,5))
for name, model in models.items():
    probabilities = model.predict_proba(X_test)[:,1]
    false_positive_rate, true_positive_rate, _ = roc_curve(y_test, probabilities)
    ax.plot(false_positive_rate, true_positive_rate,
            label=f'{name} (AUC={roc_auc_score(y_test,probabilities):.3f})')
ax.plot([0,1],[0,1],'--',label='Chance')
ax.set(xlabel='False positive rate', ylabel='True positive rate', title='ROC curves for phishing detection')
ax.legend(fontsize=8)
fig.tight_layout()
plt.close()

preferred = ['URLLength', 'DomainLength', 'NoOfSubDomain', 'TLDLength',
             'CharContinuationRate', 'URLCharProb', 'NoOfLettersInURL',
             'NoOfDigitsInURL', 'NoOfEqualsInURL', 'NoOfQMarkInURL',
             'NoOfOtherSpecialCharsInURL', 'IsHTTPS']
cluster_features = [c for c in preferred if c in X_train.columns]
if len(cluster_features) < 3:
    cluster_features = X_train.columns[:min(12, X_train.shape[1])].tolist()
print('Clustering features:', cluster_features)

clust_idx = X_train.sample(n=min(CLUSTER_MAX_ROWS,len(X_train)), random_state=RANDOM_STATE).index
X_cluster = X_train.loc[clust_idx, cluster_features].copy()
y_cluster_for_interpretation = y_train.loc[clust_idx].copy()
cluster_imp = SimpleImputer(strategy='median')
cluster_scale = StandardScaler()
Z = cluster_scale.fit_transform(cluster_imp.fit_transform(X_cluster))

ks = range(2,7)
inertia, silhouettes = [], []
for k in ks:
    test_km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE)
    assigned = test_km.fit_predict(Z)
    inertia.append(test_km.inertia_)
    silhouettes.append(silhouette_score(Z, assigned, sample_size=min(1500,len(Z)), random_state=RANDOM_STATE))
cluster_scores = pd.DataFrame({'K':list(ks), 'Inertia':inertia, 'Silhouette':silhouettes})
print(cluster_scores.round(4))
fig, axes = plt.subplots(1,2,figsize=(10,3.8))
axes[0].plot(cluster_scores['K'],cluster_scores['Inertia'],'o-'); axes[0].set(title='Elbow method',xlabel='K',ylabel='Inertia')
axes[1].plot(cluster_scores['K'],cluster_scores['Silhouette'],'o-'); axes[1].set(title='Silhouette scores',xlabel='K',ylabel='Silhouette')
fig.tight_layout()
plt.close()

best_k = int(cluster_scores.loc[cluster_scores['Silhouette'].idxmax(),'K'])
print('Best K by silhouette:', best_k)
kmeans = KMeans(n_clusters=best_k, n_init=10, random_state=RANDOM_STATE)
cluster_ids = kmeans.fit_predict(Z)
cluster_table = pd.DataFrame({'Cluster':cluster_ids, 'Phishing':y_cluster_for_interpretation.to_numpy()})
profile = cluster_table.groupby('Cluster').agg(n_websites=('Phishing','size'),phishing_rate=('Phishing','mean'))
profile['phishing_percent'] = 100*profile['phishing_rate']
print(profile.round(2))

proj = PCA(n_components=2, random_state=RANDOM_STATE).fit_transform(Z)
fig, ax = plt.subplots(figsize=(7,5))
ax.scatter(proj[:,0], proj[:,1], s=8, alpha=.35, color='#4C78A8')
ax.set(title='PCA projection before K-Means', xlabel='PCA component 1', ylabel='PCA component 2')
fig.tight_layout()
plt.close()

colors = ['#4C78A8', '#E45756', '#59A14F', '#F28E2B', '#B279A2', '#76B7B2']
fig, ax = plt.subplots(figsize=(8,5.5))
for cluster_id in sorted(np.unique(cluster_ids)):
    mask = cluster_ids == cluster_id
    rate = 100 * cluster_table.loc[mask, 'Phishing'].mean()
    ax.scatter(proj[mask,0], proj[mask,1], s=12, alpha=.55, color=colors[int(cluster_id) % len(colors)], label=f'Cluster {cluster_id} (n={mask.sum()}, phishing={rate:.1f}%)')
centers = PCA(n_components=2, random_state=RANDOM_STATE).fit(Z).transform(kmeans.cluster_centers_)
ax.scatter(centers[:,0], centers[:,1], marker='X', s=150, color='black', label='Centroids')
ax.set(title=f'K-Means assignments (K={best_k})', xlabel='PCA component 1', ylabel='PCA component 2')
ax.legend(fontsize=8)
fig.tight_layout()
plt.close()

cluster_feature_profile = pd.DataFrame(Z, columns=cluster_features).assign(Cluster=cluster_ids).groupby('Cluster').mean()
print(cluster_feature_profile.round(4))

if len(X_train) > TUNING_MAX_ROWS:
    Xtune, _, ytune, _ = train_test_split(X_train, y_train,
        train_size=TUNING_MAX_ROWS, stratify=y_train, random_state=RANDOM_STATE)
else:
    Xtune, ytune = X_train, y_train
print('CV/tuning data:', Xtune.shape)
cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
cv_scores = cross_val_score(rf_pipeline(n_estimators=50, max_depth=16), Xtune, ytune,
                           cv=cv, scoring='f1', n_jobs=1)
print('3-fold cross-validation F1 (phishing):', np.round(cv_scores,4))
print('CV mean:', round(float(cv_scores.mean()),4), 'CV std:', round(float(cv_scores.std()),4))

search = RandomizedSearchCV(
    estimator=rf_pipeline(),
    param_distributions={
        'classifier__n_estimators':[60,90,120],
        'classifier__max_depth':[12,20,None],
        'classifier__min_samples_leaf':[1,2,4],
        'classifier__max_features':['sqrt', 0.7],
    },
    n_iter=5, cv=cv, scoring='f1', random_state=RANDOM_STATE,
    n_jobs=1, verbose=0, refit=True
)
search.fit(Xtune, ytune)
print('Best parameters:', search.best_params_)
print('Best CV F1:', round(float(search.best_score_),4))

tuned_model = rf_pipeline(**{k.replace('classifier__',''):v for k,v in search.best_params_.items()})
tuned_model.fit(X_train, y_train)
models['Random Forest (tuned)'] = tuned_model
results.append(evaluate_model('Random Forest (tuned)',tuned_model)[0])
print('Held-out test performance:')
print(pd.DataFrame([results[-1]]).round(4))

base_rf = models['Random Forest (baseline)'].named_steps['classifier']
importance = pd.Series(base_rf.feature_importances_, index=X_train.columns).sort_values(ascending=False)
selected_features = importance.head(min(15, len(importance))).index.tolist()
print('Top features:', selected_features)

fig, ax = plt.subplots(figsize=(8,6))
importance.head(15).sort_values().plot(kind='barh',ax=ax)
ax.set(title='Random Forest: top-15 feature importances',xlabel='Feature importance')
fig.tight_layout()
plt.close()

selected_model = rf_pipeline(**{k.replace('classifier__',''):v for k,v in search.best_params_.items()})
selected_model.fit(X_train[selected_features], y_train)
models['Random Forest (top 15 features)'] = selected_model
results.append(evaluate_model('Random Forest (top 15 features)', selected_model,
                              X_test[selected_features],y_test)[0])

print('Test results after selecting features:')
print(pd.DataFrame([results[-1]]).round(4))

final_results = pd.DataFrame(results).set_index('Model')
print(final_results.round(6))
