from sklearn.preprocessing import OneHotEncoder
import pandas as pd

def preprocess_data(csv_file):
    # Load data
    df = pd.read_csv(csv_file)

    # Handle missing values
    df = df.dropna()

    # Feature Engineering: Calculate Car Age
    df["Car_Age"] = 2025 - df["Year"]

    # Drop Year column
    df = df.drop(columns=["Year"])

    # One-hot encoding for categorical columns
    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    encoded_features = encoder.fit_transform(df[["Brand", "Model", "Fuel Type", "Transmission"]])

    # Convert to DataFrame
    encoded_df = pd.DataFrame(encoded_features, columns=encoder.get_feature_names_out(["Brand", "Model", "Fuel Type", "Transmission"]))

    # Combine with numerical columns
    df = df.drop(columns=["Brand", "Model", "Fuel Type", "Transmission"])
    processed_df = pd.concat([df, encoded_df], axis=1)

    return processed_df

# Example usage
if __name__ == "__main__":
    processed_df = preprocess_data("used_cars.csv")
    print(processed_df.head())
