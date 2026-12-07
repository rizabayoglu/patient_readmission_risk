#%%

""" model training """

# import libraries

import pandas as pd
from cohort import build_cohort
from features import clean_features
from paths import DATA_DIR
from sklearn.model_selection import train_test_split

raw    = pd.read_csv(DATA_DIR / "diabetic_data.csv")  # import the dataset
cohort = build_cohort(raw)                            # build the patient cohort
y      = cohort.pop('target')                         # target variable
X      = clean_features(cohort)                       # features

#%% split the dataset into training and testing sets (75% train, 25% test)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.25, stratify = y, random_state = 42)

#%% compare models using cross-validation

from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.model_selection import cross_validate, StratifiedKFold

num_cols = X_train.select_dtypes(include = ['number']).columns
cat_cols = X_train.select_dtypes(exclude = ['number']).columns

def make_pipe(model, scale):

    scaler = StandardScaler() if scale else 'passthrough'

    pre = ColumnTransformer(transformers = [
            ('num', scaler, num_cols),
            ('cat', OneHotEncoder(handle_unknown = 'ignore', sparse_output = False), cat_cols)
    ])

    return Pipeline([('preprocessor', pre), 
                     ('model', model)])

models = {
          'dummy':    make_pipe(DummyClassifier(strategy = 'prior'), False),    
          'log_reg':  make_pipe(LogisticRegression(max_iter = 1000, class_weight = 'balanced'), True),
          'tree(d5)': make_pipe(DecisionTreeClassifier(max_depth = 5, min_samples_leaf = 100, class_weight = 'balanced', random_state = 42), False),
          'hgb':      make_pipe(HistGradientBoostingClassifier(random_state = 42), False),
          'rf':       make_pipe(RandomForestClassifier(n_estimators = 300, min_samples_leaf = 20, max_features = 'sqrt', class_weight = 'balanced_subsample', n_jobs = -1, random_state = 42), False)
}

cv = StratifiedKFold(n_splits = 5, shuffle = True, random_state = 42)

results = []
fold_results = {}
for model, pipe in models.items():
    r = cross_validate(pipe, X_train, y_train, cv=cv, n_jobs=-1,
                       scoring={'roc_auc': 'roc_auc', 'pr_auc': 'average_precision'})
    fold_results[model] = r
    
    print(f"{model}: ROC AUC = {r['test_roc_auc'].mean():.3f}, SD = {r['test_roc_auc'].std(ddof = 1):.3f}, PR AUC = {r['test_pr_auc'].mean():.3f}, SD = {r['test_pr_auc'].std(ddof = 1):.3f} ")
    
    results.append({
        'model': model,
        'roc_auc_mean': r['test_roc_auc'].mean(),
        'roc_auc_std':  r['test_roc_auc'].std(ddof=1),
        'pr_auc_mean':  r['test_pr_auc'].mean(),
        'pr_auc_std':   r['test_pr_auc'].std(ddof=1)
    })

#%% compare models to logistic regression

for model in ['hgb', 'rf', 'tree(d5)']:
    for m in ['roc_auc', 'pr_auc']:
        d = fold_results[model][f'test_{m}'] - fold_results['log_reg'][f'test_{m}']
        print(f"{model:9s} {m:8s} mean diff {d.mean():+.4f}   wins {(d > 0).sum()}/5")
    