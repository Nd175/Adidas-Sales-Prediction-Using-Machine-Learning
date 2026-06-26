import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from sklearn.metrics import (
    r2_score,
    mean_absolute_error,
    mean_squared_error
)

# ==========================================================
# LOAD DATASET
# ==========================================================

data = pd.read_excel("Adidas US Sales Datasets.xlsx")

print("\nFirst 5 Records")
print(data.head())

print("\nDataset Information")
print(data.info())

# ==========================================================
# DATA CLEANING
# ==========================================================

data["Invoice Date"] = pd.to_datetime(data["Invoice Date"])

money_columns = [
    "Price per Unit",
    "Total Sales",
    "Operating Profit"
]

for col in money_columns:
    data[col] = (
        data[col]
        .astype(str)
        .str.replace("$", "", regex=False)
        .str.replace(",", "", regex=False)
        .astype(float)
    )

data["Units Sold"] = (
    data["Units Sold"]
    .astype(str)
    .str.replace(",", "", regex=False)
    .astype(int)
)

print("\nCleaned Dataset Information")
print(data.info())

# ==========================================================
# LABEL ENCODING
# ==========================================================

categorical_columns = [
    "Region",
    "Product",
    "Sales Method",
    "Retailer",
    "State",
    "City"
]

encoders = {}

for col in categorical_columns:
    encoder = LabelEncoder()
    data[col] = encoder.fit_transform(data[col])
    encoders[col] = encoder

# ==========================================================
# FEATURE SELECTION
# ==========================================================

X = data[
    [
        "Region",
        "Product",
        "Sales Method",
        "Retailer",
        "Price per Unit",
        "State",
        "City"
    ]
]

y = data["Total Sales"]

# ==========================================================
# TRAIN TEST SPLIT
# ==========================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

# ==========================================================
# MACHINE LEARNING MODELS
# ==========================================================

models = {

    "Linear Regression": LinearRegression(),

    "Decision Tree": DecisionTreeRegressor(
        random_state=42
    ),

    "Random Forest": RandomForestRegressor(
        n_estimators=200,
        random_state=42
    )

}

results = []

trained_models = {}

print("\n================ MODEL PERFORMANCE ================\n")

for name, model in models.items():

    model.fit(X_train, y_train)

    trained_models[name] = model

    predictions = model.predict(X_test)

    r2 = r2_score(y_test, predictions)

    mae = mean_absolute_error(y_test, predictions)

    rmse = np.sqrt(mean_squared_error(y_test, predictions))

    results.append([name, r2, mae, rmse])

    print(f"Model : {name}")
    print(f"R² Score : {r2:.4f}")
    print(f"MAE      : {mae:.2f}")
    print(f"RMSE     : {rmse:.2f}")
    print("-" * 45)

# ==========================================================
# RESULTS TABLE
# ==========================================================

results = pd.DataFrame(
    results,
    columns=[
        "Model",
        "R2 Score",
        "MAE",
        "RMSE"
    ]
)

print("\nModel Comparison")
print(results)

# ==========================================================
# VISUALIZATION
# ==========================================================

plt.figure(figsize=(8,5))

sns.barplot(
    data=results,
    x="Model",
    y="R2 Score"
)

plt.title("Comparison of Machine Learning Models")
plt.xlabel("Models")
plt.ylabel("R² Score")

plt.tight_layout()
plt.show()

# ==========================================================
# BEST MODEL
# ==========================================================

best_model_name = results.loc[
    results["R2 Score"].idxmax(),
    "Model"
]

best_model = trained_models[best_model_name]

print(f"\nBest Performing Model : {best_model_name}")

# ==========================================================
# SAMPLE SALES PREDICTION
# ==========================================================

sample = pd.DataFrame({

    "Region": [
        encoders["Region"].transform(["West"])[0]
    ],

    "Product": [
        encoders["Product"].transform(
            ["Men's Street Footwear"]
        )[0]
    ],

    "Sales Method": [
        encoders["Sales Method"].transform(
            ["Outlet"]
        )[0]
    ],

    "Retailer": [
        encoders["Retailer"].transform(
            ["Foot Locker"]
        )[0]
    ],

    "Price per Unit": [
        60
    ],

    "State": [
        encoders["State"].transform(
            ["California"]
        )[0]
    ],

    "City": [
        encoders["City"].transform(
            ["Los Angeles"]
        )[0]
    ]

})

predicted_sales = best_model.predict(sample)

print("\n========================================")
print("Sales Prediction")
print("========================================")
print(f"Predicted Sales : ${predicted_sales[0]:,.2f}")
print("========================================")