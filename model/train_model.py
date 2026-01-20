import pandas as pd
import numpy as np
import pickle

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error

# =========================
# LOAD DATA
# =========================
data = pd.read_csv("data/train.csv")

# =========================
# BASIC CLEANING
# =========================
data = data.drop(columns=[
    "Item_Identifier",
    "Outlet_Identifier",
    "Outlet_Size",
    "Item_Weight"
], errors="ignore")

# =========================
# FEATURE ENGINEERING
# =========================
data["Outlet_Age"] = 2024 - data["Outlet_Establishment_Year"]
data.drop("Outlet_Establishment_Year", axis=1, inplace=True)

# =========================
# ENCODING CATEGORICAL DATA
# =========================
label_encoders = {}
categorical_cols = data.select_dtypes(include="object").columns

for col in categorical_cols:
    le = LabelEncoder()
    data[col] = le.fit_transform(data[col])
    label_encoders[col] = le

# =========================
# SPLIT FEATURES & TARGET
# =========================
X = data.drop("Item_Outlet_Sales", axis=1)
y = data["Item_Outlet_Sales"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# =========================
# TRAIN MODEL
# =========================
model = RandomForestRegressor(
    n_estimators=200,
    random_state=42
)

model.fit(X_train, y_train)

# =========================
# EVALUATION
# =========================
preds = model.predict(X_test)
rmse = np.sqrt(mean_squared_error(y_test, preds))
print("Model RMSE:", rmse)

# =========================
# SAVE MODEL + ENCODERS
# =========================
with open("model/model.pkl", "wb") as f:
    pickle.dump(model, f)

with open("model/encoders.pkl", "wb") as f:
    pickle.dump(label_encoders, f)

print("Model and encoders saved successfully")
