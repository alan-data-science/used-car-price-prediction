import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge, Lasso
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import logging
from pymongo import MongoClient
import os

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Connect to MongoDB to get training data
try:
    client = MongoClient("mongodb+srv://mohammedadil8745:Adil%406536@cluster0.x3vfpte.mongodb.net/?retryWrites=true&w=majority&appName=Cluster0")
    db = client["used_car_db"]
    collection = db["car_listings"]
    logger.info("Successfully connected to MongoDB")
except Exception as e:
    logger.error(f"Failed to connect to MongoDB: {str(e)}")
    raise

def load_data_from_mongodb():
    """Load car data from MongoDB collection"""
    try:
        # Convert MongoDB collection to DataFrame
        car_data = list(collection.find({}, {
            "_id": 0,  # Exclude MongoDB ID
            "Brand": 1,
            "Model": 1,
            "Year": 1,
            "Mileage": 1,
            "Fuel Type": 1,
            "Transmission": 1,
            "Price": 1,
            "Owners": 1,
            "Color": 1
        }))
        
        df = pd.DataFrame(car_data)
        logger.info(f"Loaded {len(df)} records from MongoDB")
        
        # Basic data validation
        if df.empty:
            raise ValueError("No data retrieved from MongoDB")
        
        if 'Price' not in df.columns:
            raise ValueError("Price column missing from data")
            
        return df
    except Exception as e:
        logger.error(f"Error loading data from MongoDB: {str(e)}")
        raise

def preprocess_data(df):
    """Preprocess and prepare data for model training"""
    logger.info("Preprocessing data...")
    
    # Handle missing values
    df = df.dropna(subset=['Price'])  # Remove rows with missing price
    
    # Fill other missing values appropriately
    df['Year'] = df['Year'].fillna(df['Year'].median())
    df['Mileage'] = df['Mileage'].fillna(df['Mileage'].median())
    df['Owners'] = df['Owners'].fillna(1)
    
    # Fill categorical missing values with 'Unknown'
    categorical_cols = ['Brand', 'Model', 'Fuel Type', 'Transmission', 'Color']
    for col in categorical_cols:
        if col in df.columns:
            df[col] = df[col].fillna('Unknown')
    
    # Feature engineering
    # Add car age feature
    current_year = 2025  # Use current year or max year in dataset
    df['Car_Age'] = current_year - df['Year']
    
    # Add price range category (could be useful for stratified sampling)
    df['Price_Range'] = pd.qcut(df['Price'], q=5, labels=['Very Low', 'Low', 'Medium', 'High', 'Very High'])
    
    # Optionally, remove outliers
    # Keep only cars between 1st and 99th percentile of price
    lower_bound = df['Price'].quantile(0.01)
    upper_bound = df['Price'].quantile(0.99)
    df = df[(df['Price'] >= lower_bound) & (df['Price'] <= upper_bound)]
    
    logger.info(f"Data after preprocessing: {df.shape}")
    return df

def train_models(df):
    """Train multiple models and select the best performing one"""
    logger.info("Preparing data for model training...")
    
    # Define features and target
    X = df.drop(['Price', 'Price_Range'], axis=1)
    y = df['Price']
    
    # Identify categorical and numerical columns
    categorical_cols = X.select_dtypes(include=['object']).columns.tolist()
    numerical_cols = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
    
    logger.info(f"Categorical features: {categorical_cols}")
    logger.info(f"Numerical features: {numerical_cols}")
    
    # Split data into train and test sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    # Create preprocessing steps
    categorical_transformer = Pipeline(steps=[
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])
    
    numerical_transformer = Pipeline(steps=[
        ('scaler', StandardScaler())
    ])
    
    # Combine preprocessing steps
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numerical_transformer, numerical_cols),
            ('cat', categorical_transformer, categorical_cols)
        ]
    )
    
    # Define models to train
    models = {
        'RandomForest': RandomForestRegressor(random_state=42),
        'GradientBoosting': GradientBoostingRegressor(random_state=42),
        'Ridge': Ridge(random_state=42),
        'Lasso': Lasso(random_state=42)
    }
    
    # Dictionary to store model results
    model_results = {}
    best_model_name = None
    best_score = float('-inf')
    
    # Train and evaluate each model
    for model_name, model in models.items():
        logger.info(f"Training {model_name}...")
        
        # Create pipeline with preprocessing and model
        pipeline = Pipeline(steps=[
            ('preprocessor', preprocessor),
            ('model', model)
        ])
        
        # Train model
        pipeline.fit(X_train, y_train)
        
        # Predict on test set
        y_pred = pipeline.predict(X_test)
        
        # Calculate metrics
        r2 = r2_score(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        mae = mean_absolute_error(y_test, y_pred)
        
        logger.info(f"{model_name} - R² Score: {r2:.4f}, RMSE: {rmse:.4f}, MAE: {mae:.4f}")
        
        # Store results
        model_results[model_name] = {
            'pipeline': pipeline,
            'r2': r2,
            'rmse': rmse,
            'mae': mae
        }
        
        # Check if this model is the best so far
        if r2 > best_score:
            best_score = r2
            best_model_name = model_name
    
    # Fine-tune the best model
    logger.info(f"Fine-tuning {best_model_name}...")
    best_pipeline = model_results[best_model_name]['pipeline']
    
    # Define tuning parameters based on best model
    param_grid = {}
    if best_model_name == 'RandomForest':
        param_grid = {
            'model__n_estimators': [100, 200, 300],
            'model__max_depth': [None, 10, 20, 30],
            'model__min_samples_split': [2, 5, 10]
        }
    elif best_model_name == 'GradientBoosting':
        param_grid = {
            'model__n_estimators': [100, 200, 300],
            'model__learning_rate': [0.01, 0.1, 0.2],
            'model__max_depth': [3, 5, 7]
        }
    elif best_model_name in ['Ridge', 'Lasso']:
        param_grid = {
            'model__alpha': [0.1, 1.0, 10.0, 100.0]
        }
    
    # Skip tuning if param_grid is empty
    if param_grid:
        # GridSearchCV for hyperparameter tuning
        grid_search = GridSearchCV(
            best_pipeline,
            param_grid,
            cv=5,
            scoring='r2',
            n_jobs=-1
        )
        grid_search.fit(X_train, y_train)
        
        # Get best model
        best_pipeline = grid_search.best_estimator_
        logger.info(f"Best parameters: {grid_search.best_params_}")
        
        # Evaluate fine-tuned model
        y_pred = best_pipeline.predict(X_test)
        r2 = r2_score(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        mae = mean_absolute_error(y_test, y_pred)
        
        logger.info(f"Fine-tuned {best_model_name} - R² Score: {r2:.4f}, RMSE: {rmse:.4f}, MAE: {mae:.4f}")
    
    # Save encoder separately for future predictions
    encoder = best_pipeline.named_steps['preprocessor'].transformers_[1][1].named_steps['onehot']
    joblib.dump(encoder, 'encoder_new.pkl')
    logger.info("Saved encoder to encoder_new.pkl")
    
    # Save the best model
    joblib.dump(best_pipeline, 'used_car_price_model_new.pkl')
    logger.info(f"Saved best model ({best_model_name}) to used_car_price_model_new.pkl")
    
    return best_pipeline, X_test, y_test

def visualize_results(model, X_test, y_test):
    """Create visualizations of model performance"""
    logger.info("Creating performance visualizations...")
    
    # Make predictions
    y_pred = model.predict(X_test)
    
    # Create directory for visualizations
    os.makedirs('static/visualizations', exist_ok=True)
    
    # Plot 1: Predicted vs Actual
    plt.figure(figsize=(10, 6))
    plt.scatter(y_test, y_pred, alpha=0.5)
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')
    plt.xlabel('Actual Price')
    plt.ylabel('Predicted Price')
    plt.title('Actual vs Predicted Car Prices')
    plt.tight_layout()
    plt.savefig('static/visualizations/actual_vs_predicted.png')
    
    # Plot 2: Residuals plot
    plt.figure(figsize=(10, 6))
    residuals = y_test - y_pred
    plt.scatter(y_pred, residuals, alpha=0.5)
    plt.axhline(y=0, color='r', linestyle='--')
    plt.xlabel('Predicted Price')
    plt.ylabel('Residuals')
    plt.title('Residual Plot')
    plt.tight_layout()
    plt.savefig('static/visualizations/residuals.png')
    
    # Calculate and plot feature importance if possible
    try:
        # Extract the actual model from the pipeline
        estimator = model.named_steps['model']
        
        # Check if model has feature_importances_
        if hasattr(estimator, 'feature_importances_'):
            # Get feature names from preprocessor
            cat_features = model.named_steps['preprocessor'].transformers_[1][1].named_steps['onehot'].get_feature_names_out(
                model.named_steps['preprocessor'].transformers_[1][2]
            )
            num_features = model.named_steps['preprocessor'].transformers_[0][2]
            feature_names = list(num_features) + list(cat_features)
            
            # Get feature importances
            importances = estimator.feature_importances_
            
            # Sort feature importances
            indices = np.argsort(importances)[-15:]  # Top 15 features
            
            # Plot feature importances
            plt.figure(figsize=(12, 8))
            plt.barh(range(len(indices)), importances[indices], align='center')
            plt.yticks(range(len(indices)), [feature_names[i] for i in indices])
            plt.xlabel('Feature Importance')
            plt.title('Top 15 Most Important Features')
            plt.tight_layout()
            plt.savefig('static/visualizations/feature_importance.png')
            
    except Exception as e:
        logger.warning(f"Could not generate feature importance plot: {str(e)}")
    
    logger.info("Saved visualizations to static/visualizations/")

def main():
    """Main function to execute model training pipeline"""
    try:
        # Step 1: Load data from MongoDB
        df = load_data_from_mongodb()
        
        # Step 2: Preprocess data
        df_processed = preprocess_data(df)
        
        # Step 3: Train models and select the best one
        best_model, X_test, y_test = train_models(df_processed)
        
        # Step 4: Visualize results
        visualize_results(best_model, X_test, y_test)
        
        logger.info("Model training complete!")
        
    except Exception as e:
        logger.error(f"Error in model training pipeline: {str(e)}")

if __name__ == "__main__":
    main() 