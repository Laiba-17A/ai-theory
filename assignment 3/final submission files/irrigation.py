import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import balanced_accuracy_score


print("loading data")
train = pd.read_csv('trial/train.csv')
test  = pd.read_csv('trial/test.csv')


# creating new features
for df in [train, test]:
    df['Heat_Index'] = df['Temperature_C'] / (df['Humidity'] + 1)
    df['Moisture_Deficit'] = 100 - df['Soil_Moisture']
    df['Rain_Temp_Ratio'] = df['Rainfall_mm'] / (df['Temperature_C'] + 1)
    df['Soil_Rain_Score'] = df['Soil_Moisture'] * df['Rainfall_mm'] / 1000


# encoding
cat_cols = ['Soil_Type', 'Crop_Type', 'Crop_Growth_Stage', 'Season',
            'Irrigation_Type', 'Water_Source', 'Mulching_Used', 'Region']

encoders = {}
for col in cat_cols:
    le = LabelEncoder()
    le.fit(train[col])
    train[col] = le.transform(train[col])
    test[col]  = le.transform(test[col])
    encoders[col] = le

target_encoder = LabelEncoder()
y = target_encoder.fit_transform(train['Irrigation_Need'])


# selecting features
top_features = [
    'Soil_Moisture',
    'Crop_Growth_Stage',
    'Temperature_C',
    'Rainfall_mm',
    'Wind_Speed_kmh',
    'Mulching_Used',
    'Heat_Index',
    'Moisture_Deficit',
    'Rain_Temp_Ratio',
    'Soil_Rain_Score'
]

x = train[top_features].values
x_test = test[top_features].values

print(f"\nusing {len(top_features)} features: {top_features}")

print("\nrunning 5-fold cv with best params...")
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_scores = []

for i, (tr, vl) in enumerate(skf.split(x, y), 1):
    m = DecisionTreeClassifier(
        max_depth=7,
        min_samples_split=20,
        class_weight='balanced',
        random_state=42
    )
    m.fit(x[tr], y[tr])
    sc = balanced_accuracy_score(y[vl], m.predict(x[vl]))
    cv_scores.append(sc)
    print(f"  fold {i}: {sc:.4f}")

final_model = DecisionTreeClassifier(
    max_depth=7,
    min_samples_split=20,
    class_weight='balanced',
    random_state=42
)

final_model.fit(x, y)

preds = target_encoder.inverse_transform(final_model.predict(x_test))


submission = pd.DataFrame({
    'id': test['id'],
    'Irrigation_Need': preds
})

submission.to_csv('submission_v2.csv', index=False)

print(f"\nsubmission_v2.csv saved! ({len(submission):,} rows)")
print(submission.head(5).to_string(index=False))