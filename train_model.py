import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import OneHotEncoder
import joblib

# Load the dataset
df = pd.read_csv("used_cars.csv")

# Handle missing values
df = df.dropna()

# Feature Engineering: Calculate Car Age
df["Car_Age"] = 2025 - df["Year"] 

# Drop Year column
df = df.drop(columns=["Year"])

# One-hot encoding for categorical features
encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
encoded_features = encoder.fit_transform(df[["Brand", "Model", "Fuel Type", "Transmission"]])

# Convert to DataFrame
encoded_df = pd.DataFrame(encoded_features, columns=encoder.get_feature_names_out(["Brand", "Model", "Fuel Type", "Transmission"]))

# Combine with numerical columns
df = df.drop(columns=["Brand", "Model", "Fuel Type", "Transmission"])
df = pd.concat([df, encoded_df], axis=1)

# Split dataset into features and target variable
X = df.drop(columns=["Price"])
y = df["Price"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Save Model and Encoder
joblib.dump(model, "used_car_price_model.pkl")
joblib.dump(encoder, "encoder.pkl")

print("Model training complete. Model and encoder saved.")
