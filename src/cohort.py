""" Build the patient cohort for readmission-risk modeling.

    Keeps the first encounter per patient, removes ineligible records (death or
    hospice discharge, invalid gender), and creates the 30-day readmission target.
    Training only: the API does not use this module.
"""

# import libraries

import pandas as pd
from paths import DATA_DIR

EXCLUDE_DISCHARGE_IDS = [11, 13, 14, 19, 20, 21]   # expired and hospice discharges

def build_cohort(df: pd.DataFrame) -> pd.DataFrame:

    # keeping only the first encounter for each patient as the primary encounter

    df = df.sort_values('encounter_id').drop_duplicates(subset='patient_nbr', keep='first').copy()

    # exclude patients who died or sent to hospice

    df = df[~df['discharge_disposition_id'].isin(EXCLUDE_DISCHARGE_IDS)].copy()

    # drop unknown gender (there is only three patients)

    df = df[df['gender'] != 'Unknown/Invalid'].copy()

    # identify patients who were readmitted within 30 days and create target variable

    df['target'] = (df['readmitted'] == '<30').astype(int)

    # drop encounter_id, patient_nbr columns, readmitted (not useful for prediction)

    df.drop(columns = ['encounter_id', 'patient_nbr', 'readmitted'], inplace = True)
    
    return df

if __name__ == "__main__":
    cohort = build_cohort(pd.read_csv(DATA_DIR / "diabetic_data.csv"))
    print(cohort.shape, cohort['target'].mean()) # expect (69970, 48) and ~0.09    









