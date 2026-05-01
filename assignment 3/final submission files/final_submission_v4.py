import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import balanced_accuracy_score
import lightgbm as lgb

train = pd.read_csv('train.csv')
test  = pd.read_csv('test.csv')

for df in [train, test]:
    df['Heat_Index'] = df['Temperature_C'] / (df['Humidity'] + 1)
    df['Moisture_Deficit'] = 100 - df['Soil_Moisture']
    df['Rain_Temp_Ratio'] = df['Rainfall_mm'] / (df['Temperature_C'] + 1)
    df['Soil_Rain_Score'] = df['Soil_Moisture'] * df['Rainfall_mm'] / 1000
    df['Temp_Wind'] = df['Temperature_C'] * df['Wind_Speed_kmh']
    df['Evap_Index'] = (df['Temperature_C'] * df['Wind_Speed_kmh']) / (df['Humidity'] + 1)

cat_cols = ['Soil_Type', 'Crop_Type', 'Crop_Growth_Stage', 'Season',
            'Irrigation_Type', 'Water_Source', 'Mulching_Used', 'Region']

for col in cat_cols:
    le = LabelEncoder()
    le.fit(train[col])
    train[col] = le.transform(train[col])
    test[col]  = le.transform(test[col])

target_encoder = LabelEncoder()
y = target_encoder.fit_transform(train['Irrigation_Need'])

all_features = [c for c in train.columns if c not in ['id', 'Irrigation_Need']]
X = train[all_features].values
X_test = test[all_features].values

rng = np.random.RandomState(42)
idx = rng.choice(len(y), 200000, replace=False)
Xs, ys = X[idx], y[idx]

skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

for tr, vl in skf.split(Xs, ys):
    model = lgb.LGBMClassifier(
        n_estimators=300,
        num_leaves=31,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_samples=20,
        class_weight='balanced',
        random_state=42,
        n_jobs=-1,
        verbose=-1
    )
    model.fit(Xs[tr], ys[tr])
    balanced_accuracy_score(ys[vl], model.predict(Xs[vl]))

final_model = lgb.LGBMClassifier(
    n_estimators=300,
    num_leaves=31,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=0.8,
    min_child_samples=20,
    class_weight='balanced',
    random_state=42,
    n_jobs=-1,
    verbose=-1
)

final_model.fit(X, y)

preds = target_encoder.inverse_transform(final_model.predict(X_test))

submission = pd.DataFrame({
    'id': test['id'],
    'Irrigation_Need': preds
})

submission.to_csv('submission_v4.csv', index=False)