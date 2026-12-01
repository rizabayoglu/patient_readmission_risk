""" 
Usage:
    
"""

import pandas as pd
from cohort import build_cohort
from features import clean_features


from paths import DATA_DIR

raw    = pd.read_csv(DATA_DIR / "diabetic_data.csv")  # import the dataset
cohort = build_cohort(raw)                            # build the patient cohort
y      = cohort.pop('target')                         # target variable
X      = clean_features(cohort)                       # features






