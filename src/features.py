"""Feature loading and preprocessing helpers."""

# import libraries

import pandas as pd
import numpy as np
from paths import DATA_DIR

# unknown codes within patient records

UNKNOWN_CODES = {
    'admission_type_id':        [5, 6, 8],
    'discharge_disposition_id': [18, 25, 26],
    'admission_source_id':      [9, 15, 17, 20, 21],
}

# import the IDS codes for admission and discharge

df_adm_type = pd.read_csv(DATA_DIR / "IDS_admission_type_id.csv")
df_dis_disp = pd.read_csv(DATA_DIR / "IDS_discharge_disposition_id.csv")
df_adm_src  = pd.read_csv(DATA_DIR / "IDS_admission_source_id.csv")

def group_icd9(s):
    s     = s.astype(str).str.strip()
    is_ve = s.str.startswith(('V', 'E'))                               # supplementary / external-cause codes
    base  = np.floor(pd.to_numeric(s.where(~is_ve), errors='coerce'))  # 785.4 -> 785; NaN for V/E/Unknown

    conditions = [
        s.eq('Unknown'),
        is_ve,
        base.eq(250),
        base.between(390, 459) | base.eq(785),
        base.between(460, 519) | base.eq(786),
        base.between(520, 579) | base.eq(787),
        base.between(580, 629) | base.eq(788),
        base.between(800, 999),
        base.between(710, 739),
        base.between(140, 239),
    ]
    labels = ['Unknown', 'Other', 'Diabetes', 'Circulatory', 'Respiratory',
              'Digestive', 'Genitourinary', 'Injury', 'Musculoskeletal', 'Neoplasms']
    return pd.Series(np.select(conditions, labels, default='Other'), index=s.index)

def group_specialty(s):
    s = str(s)
    if s == 'Unknown':                             return 'Unknown'
    if s == 'InternalMedicine':                    return 'Internal Medicine'
    if s == 'Family/GeneralPractice':              return 'Family/General Practice'
    if s.startswith('Cardiology'):                 return 'Cardiology'
    if s.startswith('Surgery') or s == 'Surgeon':  return 'Surgery'
    if s == 'Emergency/Trauma':                    return 'Emergency/Trauma'   
    return 'Other'

def clean_features(df: pd.DataFrame) -> pd.DataFrame:

    df = df.copy()

    # replace unknown IDS codes with 'Unknown'

    for col, codes in UNKNOWN_CODES.items():
        df[col] = df[col].replace(codes, 'Unknown')

    # map numeric IDS codes to their corresponding descriptions

    df['admission_source_id']      = df['admission_source_id'].replace(df_adm_src.admission_source_id.values, df_adm_src.description.values)
    df['admission_type_id']        = df['admission_type_id'].replace(df_adm_type.admission_type_id.values, df_adm_type.description.values)
    df['discharge_disposition_id'] = df['discharge_disposition_id'].replace(df_dis_disp.discharge_disposition_id.values, df_dis_disp.description.values)

    # convert '?' to NaN to identify missing values

    df.replace('?', np.nan, inplace = True)

    # nan means the test was not performed for these variables: 'max_glu_serum', 'A1Cresult'
    # convert to 'not measured' and treat it as a separate category for these variables

    for col in ["max_glu_serum", "A1Cresult"]:
        df[col] = df[col].fillna("Not measured").replace("None", "Not measured")

    # handle payer_code and medical_specialty columns

    for col in ['payer_code', 'medical_specialty']:
        df[col] = df[col].fillna("Unknown")

    #% handle missing values with race, diag1, diag2, diag3  

    for col in ['race', 'diag_1', 'diag_2', 'diag_3']:
        df[col] = df[col].fillna("Unknown")

    # reduce cardinality for diag_1, diag_2, diag_3 by grouping ICD-9 codes into broader categories

    for c in ['diag_1', 'diag_2', 'diag_3']:
        df[c] = group_icd9(df[c])    

    # reduce cardinality for medical_specialty

    df['medical_specialty'] = df['medical_specialty'].apply(group_specialty)    

    # drop the weight column (97% missing) and these drugs which has only 1 unique/constant value
    # also drop drugs that have near constant values

    drugs_near_constant = ['acetohexamide', 'chlorpropamide', 'tolbutamide', 'miglitol',
                           'troglitazone', 'tolazamide', 'glipizide-metformin', 'metformin-rosiglitazone', 'metformin-pioglitazone']

    DROP_COLUMNS = ['weight', 'examide', 'citoglipton', 'glimepiride-pioglitazone', *drugs_near_constant]

    df.drop(columns = DROP_COLUMNS, inplace = True, errors = 'ignore')

    return df

if __name__ == "__main__":
    from cohort import build_cohort
    cohort  = build_cohort(pd.read_csv(DATA_DIR / "diabetic_data.csv"))
    cohort.pop('target')
    dataset = clean_features(cohort)
    print(dataset.shape) # expect (69970, 34)