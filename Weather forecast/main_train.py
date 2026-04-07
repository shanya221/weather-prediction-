# ============================================
# ADVANCED WEATHER FORECAST TRAINING SCRIPT
# ============================================

import pandas as pd
import numpy as np
import os
import joblib

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import mean_squared_error, mean_absolute_error, accuracy_score, classification_report
from sklearn.preprocessing import LabelEncoder

from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor, XGBClassifier

# ============================================
# 1. LOAD DATA
# ============================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
file_path = os.path.join(BASE_DIR, "weather_data.csv")

df = pd.read_csv(file_path)
df.columns = df.columns.str.strip().str.lower()

print("Dataset Loaded Successfully")
print("Initial Shape:", df.shape)

# ============================================
# 2. SORT DATA (VERY IMPORTANT - PREVENT LEAKAGE)
# ============================================

df['date_of_record'] = pd.to_datetime(df['date_of_record'])
df = df.sort_values(by=['station_name', 'date_of_record'])

# ============================================
# 3. HANDLE MISSING VALUES
# ============================================

df = df.ffill().bfill()

# ============================================
# 4. FEATURE ENGINEERING (LEAKAGE FIXED)
# ============================================

# Predict tomorrow rainfall
df['rainfall_tomorrow'] = df.groupby('station_name')['rainfall'].shift(-1)

# Predict tomorrow temperature
df['temp_tomorrow'] = df.groupby('station_name')['avg_temp'].shift(-1)

# Rain lag features (PAST DATA ONLY)
df['rain_lag1'] = df.groupby('station_name')['rainfall'].shift(1)
df['rain_lag3'] = df.groupby('station_name')['rainfall'].shift(3)
df['rain_lag5'] = df.groupby('station_name')['rainfall'].shift(5)

# Temperature lag features (PAST DATA ONLY)
df['temp_lag1'] = df.groupby('station_name')['avg_temp'].shift(1)
df['temp_lag3'] = df.groupby('station_name')['avg_temp'].shift(3)
df['temp_lag5'] = df.groupby('station_name')['avg_temp'].shift(5)

# Rolling features
df['rain_3day_avg'] = df.groupby('station_name')['rainfall'].rolling(3).mean().reset_index(0, drop=True)
df['rain_7day_avg'] = df.groupby('station_name')['rainfall'].rolling(7).mean().reset_index(0, drop=True)

df['temp_3day_avg'] = df.groupby('station_name')['avg_temp'].rolling(3).mean().reset_index(0, drop=True)
df['temp_7day_avg'] = df.groupby('station_name')['avg_temp'].rolling(7).mean().reset_index(0, drop=True)

# Rain classification (tomorrow)
df['rain_binary'] = (df['rainfall_tomorrow'] > 0).astype(int)

# Drop rows created by shifting
df = df.dropna()

print("After Feature Engineering:", df.shape)

# ============================================
# 5. ENCODE CATEGORICAL FEATURES
# ============================================

label_cols = ['station_name', 'state', 'district', 'season', 'month']

encoders = {}
for col in label_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    encoders[col] = le

# ============================================
# 6. DEFINE FEATURES
# ============================================

features = [
    'month', 'season', 'station_name', 'state', 'district',
    'min_temp', 'max_temp',
    'wind_speed', 'air_pressure',
    'elevation', 'latitude', 'longitude',
    'rain_lag1', 'rain_lag3', 'rain_lag5',
    'temp_lag1', 'temp_lag3', 'temp_lag5',
    'rain_3day_avg', 'rain_7day_avg',
    'temp_3day_avg', 'temp_7day_avg'
]

X = df[features]

y_rainfall = df['rainfall_tomorrow']
y_temp = df['temp_tomorrow']
y_class = df['rain_binary']

# ============================================
# 7. TRAIN-TEST SPLIT (TIME SAFE)
# ============================================

split_index = int(len(df) * 0.8)

X_train, X_test = X.iloc[:split_index], X.iloc[split_index:]
y_rain_train, y_rain_test = y_rainfall.iloc[:split_index], y_rainfall.iloc[split_index:]
y_temp_train, y_temp_test = y_temp.iloc[:split_index], y_temp.iloc[split_index:]
y_class_train, y_class_test = y_class.iloc[:split_index], y_class.iloc[split_index:]

print("Training Set Size:", X_train.shape)
print("Testing Set Size:", X_test.shape)

# ============================================
# 8. RAINFALL REGRESSION (XGBOOST)
# ============================================

print("\nTraining Rainfall Model...")

rain_model = XGBRegressor(
    n_estimators=200,
    max_depth=6,
    learning_rate=0.1,
    random_state=42
)

rain_model.fit(X_train, y_rain_train)

rain_pred = rain_model.predict(X_test)
rain_rmse = np.sqrt(mean_squared_error(y_rain_test, rain_pred))

# ============================================
# 9. TEMPERATURE MODEL (XGBOOST)
# ============================================

print("Training Temperature Model...")

temp_model = XGBRegressor(
    n_estimators=200,
    max_depth=6,
    learning_rate=0.1,
    random_state=42
)

temp_model.fit(X_train, y_temp_train)

temp_pred = temp_model.predict(X_test)
temp_mae = mean_absolute_error(y_temp_test, temp_pred)

# ============================================
# 10. RAIN CLASSIFICATION (XGBOOST)
# ============================================

print("Training Rain Classification Model...")

class_model = XGBClassifier(
    n_estimators=200,
    max_depth=6,
    learning_rate=0.1,
    random_state=42,
    # use_label_encoder=False,
    eval_metric='logloss'
)

class_model.fit(X_train, y_class_train)

class_pred = class_model.predict(X_test)

accuracy = accuracy_score(y_class_test, class_pred)

# ============================================
# 11. RESULTS
# ============================================

print("\nMODEL EVALUATION")
print("Rainfall RMSE:", rain_rmse)
print("Temperature MAE:", temp_mae)
print("Rain Accuracy:", accuracy)
print(classification_report(y_class_test, class_pred))

# ============================================
# 12. SAVE MODELS
# ============================================

models_dir = os.path.join(BASE_DIR, "models")
os.makedirs(models_dir, exist_ok=True)

joblib.dump(rain_model, os.path.join(models_dir, "rainfall_model.pkl"))
joblib.dump(temp_model, os.path.join(models_dir, "temperature_model.pkl"))
joblib.dump(class_model, os.path.join(models_dir, "rain_classifier.pkl"))
joblib.dump(encoders, os.path.join(models_dir, "encoders.pkl"))

print("\nAdvanced Models Saved Successfully!")