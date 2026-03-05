import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import logging
from pymongo import MongoClient
import os
import json
from scipy.stats import norm

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Connect to MongoDB
try:
    client = MongoClient("mongodb+srv://mohammedadil8745:Adil%406536@cluster0.x3vfpte.mongodb.net/?retryWrites=true&w=majority&appName=Cluster0")
    db = client["used_car_db"]
    collection = db["car_listings"]
    logger.info("Successfully connected to MongoDB")
except Exception as e:
    logger.error(f"Failed to connect to MongoDB: {str(e)}")
    raise

def load_models():
    """Load the trained models for evaluation"""
    try:
        # Load models (both old and new if available)
        models = {}
        
        # Try to load old model
        try:
            models['old_model'] = joblib.load("used_car_price_model.pkl")
            models['old_encoder'] = joblib.load("encoder.pkl")
            logger.info("Successfully loaded old model")
        except Exception as e:
            logger.warning(f"Could not load old model: {str(e)}")
        
        # Try to load new model
        try:
            models['new_model'] = joblib.load("used_car_price_model_new.pkl")
            models['new_encoder'] = joblib.load("encoder_new.pkl")
            logger.info("Successfully loaded new model")
        except Exception as e:
            logger.warning(f"Could not load new model: {str(e)}")
        
        if not models:
            raise ValueError("No models could be loaded")
        
        return models
    except Exception as e:
        logger.error(f"Error loading models: {str(e)}")
        raise

def get_test_data():
    """Get test data from MongoDB"""
    try:
        # Get a sample of cars for testing
        car_data = list(collection.aggregate([
            {"$sample": {"size": 50}}
        ]))
        
        # Convert to DataFrame
        df = pd.DataFrame(car_data)
        logger.info(f"Loaded {len(df)} test records from MongoDB")
        
        return df
    except Exception as e:
        logger.error(f"Error getting test data: {str(e)}")
        raise

def prepare_prediction_data(df):
    """Prepare data for prediction"""
    # Drop unnecessary columns
    prediction_data = df.copy()
    
    # Make sure all required columns are present
    required_cols = ['Brand', 'Model', 'Fuel Type', 'Transmission']
    for col in required_cols:
        if col not in prediction_data.columns:
            raise ValueError(f"Required column '{col}' missing from data")
    
    return prediction_data

def evaluate_model_performance(models, test_data):
    """Evaluate model performance on test data"""
    results = {}
    
    # Get actual prices
    actual_prices = test_data['Price'].values
    
    # Make directory for visualizations
    os.makedirs('static/model_eval', exist_ok=True)
    
    # Evaluate each model
    for model_name in ['old_model', 'new_model']:
        if model_name not in models:
            continue
        
        model = models[model_name]
        encoder = models[model_name.replace('model', 'encoder')]
        
        logger.info(f"Evaluating {model_name}...")
        
        try:
            # Prepare data for prediction
            X = test_data[['Brand', 'Model', 'Fuel Type', 'Transmission']]
            
            # Make predictions
            if model_name == 'old_model':
                # Old model approach (direct encoding)
                encoded_data = encoder.transform(X)
                if hasattr(encoded_data, 'toarray'):
                    encoded_data = encoded_data.toarray()
                predictions = model.predict(encoded_data)
            else:
                # New model approach (using pipeline)
                # Extract necessary features
                features = []
                if hasattr(model, 'named_steps'):
                    # It's a pipeline
                    # Get feature names from the column transformer
                    preprocessor = model.named_steps['preprocessor']
                    transformers = preprocessor.transformers_
                    
                    # Get numerical and categorical features
                    for _, _, cols in transformers:
                        features.extend(cols)
                
                # Check if we have all required features
                missing_features = [f for f in features if f not in test_data.columns and f in ['Year', 'Mileage', 'Owners', 'Color']]
                
                # If missing features, we need to add them
                for feature in missing_features:
                    if feature == 'Year':
                        test_data[feature] = 2020  # Default value
                    elif feature == 'Mileage':
                        test_data[feature] = 50000  # Default value
                    elif feature == 'Owners':
                        test_data[feature] = 1  # Default value
                    elif feature == 'Color':
                        test_data[feature] = 'Unknown'  # Default value
                
                # Add car age if needed
                if 'Car_Age' in features and 'Car_Age' not in test_data.columns:
                    test_data['Car_Age'] = 2025 - test_data['Year']
                
                # Make prediction
                predictions = model.predict(test_data[features])
            
            # Calculate metrics
            mse = mean_squared_error(actual_prices, predictions)
            rmse = np.sqrt(mse)
            mae = mean_absolute_error(actual_prices, predictions)
            r2 = r2_score(actual_prices, predictions)
            
            # Calculate mean absolute percentage error
            mape = np.mean(np.abs((actual_prices - predictions) / actual_prices)) * 100
            
            # Calculate percentage of predictions within X% of actual
            within_10_percent = np.mean(np.abs((actual_prices - predictions) / actual_prices) < 0.10) * 100
            within_20_percent = np.mean(np.abs((actual_prices - predictions) / actual_prices) < 0.20) * 100
            
            logger.info(f"{model_name} - RMSE: {rmse:.2f}, MAE: {mae:.2f}, R²: {r2:.4f}, MAPE: {mape:.2f}%")
            logger.info(f"{model_name} - Within 10%: {within_10_percent:.2f}%, Within 20%: {within_20_percent:.2f}%")
            
            # Store results
            results[model_name] = {
                'rmse': float(rmse),
                'mae': float(mae),
                'r2': float(r2),
                'mape': float(mape),
                'within_10_percent': float(within_10_percent),
                'within_20_percent': float(within_20_percent),
                'predictions': predictions.tolist(),
                'actual': actual_prices.tolist()
            }
            
            # Plot predicted vs actual
            plt.figure(figsize=(10, 6))
            plt.scatter(actual_prices, predictions, alpha=0.5)
            plt.plot([min(actual_prices), max(actual_prices)], [min(actual_prices), max(actual_prices)], 'r--')
            plt.xlabel('Actual Price')
            plt.ylabel('Predicted Price')
            plt.title(f'{model_name} - Actual vs Predicted Car Prices')
            plt.tight_layout()
            plt.savefig(f'static/model_eval/{model_name}_actual_vs_predicted.png')
            
            # Plot error distribution
            errors = actual_prices - predictions
            plt.figure(figsize=(10, 6))
            sns.histplot(errors, kde=True)
            plt.xlabel('Prediction Error')
            plt.ylabel('Frequency')
            plt.title(f'{model_name} - Error Distribution')
            plt.axvline(x=0, color='r', linestyle='--')
            
            # Plot normal distribution fit
            mu, std = norm.fit(errors)
            xmin, xmax = plt.xlim()
            x = np.linspace(xmin, xmax, 100)
            p = norm.pdf(x, mu, std)
            plt.plot(x, p * len(errors) * (xmax - xmin) / 100, 'k', linewidth=2)
            plt.title(f'{model_name} - Error Distribution (μ={mu:.2f}, σ={std:.2f})')
            plt.tight_layout()
            plt.savefig(f'static/model_eval/{model_name}_error_distribution.png')
            
        except Exception as e:
            logger.error(f"Error evaluating {model_name}: {str(e)}")
            continue
    
    # Compare models if both old and new are available
    if 'old_model' in results and 'new_model' in results:
        improvement = (1 - results['new_model']['rmse'] / results['old_model']['rmse']) * 100
        logger.info(f"RMSE Improvement: {improvement:.2f}%")
        results['comparison'] = {
            'rmse_improvement': float(improvement),
            'r2_improvement': float(results['new_model']['r2'] - results['old_model']['r2']),
            'mae_improvement': float((1 - results['new_model']['mae'] / results['old_model']['mae']) * 100)
        }
        
        # Plot comparison
        plt.figure(figsize=(12, 8))
        metrics = ['rmse', 'mae', 'mape']
        old_values = [results['old_model'][m] for m in metrics]
        new_values = [results['new_model'][m] for m in metrics]
        
        x = np.arange(len(metrics))
        width = 0.35
        
        plt.bar(x - width/2, old_values, width, label='Old Model')
        plt.bar(x + width/2, new_values, width, label='New Model')
        
        plt.xticks(x, [m.upper() for m in metrics])
        plt.ylabel('Value')
        plt.title('Model Comparison')
        plt.legend()
        plt.tight_layout()
        plt.savefig('static/model_eval/model_comparison.png')
    
    # Save results to JSON file
    with open('static/model_eval/evaluation_results.json', 'w') as f:
        json.dump(results, f, indent=4)
    
    logger.info("Saved evaluation results to static/model_eval/evaluation_results.json")
    
    return results

def predict_sample_cars():
    """Make predictions for a few sample cars to compare model behavior"""
    sample_cars = [
        {"Brand": "Toyota", "Model": "Corolla", "Fuel Type": "Petrol", "Transmission": "Manual"},
        {"Brand": "BMW", "Model": "5 Series", "Fuel Type": "Diesel", "Transmission": "Automatic"},
        {"Brand": "Mercedes-Benz", "Model": "C-Class", "Fuel Type": "Petrol", "Transmission": "Automatic"},
        {"Brand": "Honda", "Model": "Civic", "Fuel Type": "Petrol", "Transmission": "Manual"},
        {"Brand": "Hyundai", "Model": "i20", "Fuel Type": "Petrol", "Transmission": "Manual"}
    ]
    
    # Load models
    models = load_models()
    
    # Create DataFrame
    df = pd.DataFrame(sample_cars)
    
    # Results dictionary
    results = {}
    
    # Make predictions with each model
    for model_name in ['old_model', 'new_model']:
        if model_name not in models:
            continue
        
        model = models[model_name]
        encoder = models[model_name.replace('model', 'encoder')]
        
        try:
            # Make predictions
            if model_name == 'old_model':
                # Old model approach
                encoded_data = encoder.transform(df[['Brand', 'Model', 'Fuel Type', 'Transmission']])
                if hasattr(encoded_data, 'toarray'):
                    encoded_data = encoded_data.toarray()
                
                # Check for feature count mismatch and handle it
                expected_features = 27  # From your previous error
                actual_features = encoded_data.shape[1]
                
                if actual_features != expected_features:
                    logger.warning(f"Feature mismatch in {model_name}: expected {expected_features}, got {actual_features}")
                    # Pad with zeros if needed
                    if actual_features < expected_features:
                        padding = np.zeros((encoded_data.shape[0], expected_features - actual_features))
                        encoded_data = np.hstack((encoded_data, padding))
                
                predictions = model.predict(encoded_data)
            else:
                # New model approach (using pipeline)
                # Add necessary features if pipeline expects them
                if hasattr(model, 'named_steps'):
                    # Get feature names from the column transformer
                    preprocessor = model.named_steps['preprocessor']
                    transformers = preprocessor.transformers_
                    
                    # Get all required features
                    required_features = []
                    for _, _, cols in transformers:
                        required_features.extend(cols)
                    
                    # Add missing features
                    for feature in required_features:
                        if feature not in df.columns:
                            if feature == 'Year':
                                df[feature] = 2020
                            elif feature == 'Mileage':
                                df[feature] = 50000
                            elif feature == 'Owners':
                                df[feature] = 1
                            elif feature == 'Color':
                                df[feature] = 'Unknown'
                            elif feature == 'Car_Age':
                                df[feature] = 5
                
                # Make prediction
                predictions = model.predict(df)
            
            # Store results
            model_results = []
            for i, car in enumerate(sample_cars):
                model_results.append({
                    'car': car,
                    'predicted_price': float(predictions[i])
                })
            
            results[model_name] = model_results
            
        except Exception as e:
            logger.error(f"Error making sample predictions with {model_name}: {str(e)}")
    
    # Save results to JSON
    with open('static/model_eval/sample_predictions.json', 'w') as f:
        json.dump(results, f, indent=4)
    
    logger.info("Saved sample predictions to static/model_eval/sample_predictions.json")
    
    # Print comparison table
    if 'old_model' in results and 'new_model' in results:
        print("\nSample Car Prediction Comparison:")
        print("-" * 80)
        print(f"{'Brand':<15} {'Model':<15} {'Fuel Type':<10} {'Transmission':<12} {'Old Model':>15} {'New Model':>15} {'Diff %':>10}")
        print("-" * 80)
        
        for i, car in enumerate(sample_cars):
            old_price = results['old_model'][i]['predicted_price']
            new_price = results['new_model'][i]['predicted_price']
            diff_pct = ((new_price - old_price) / old_price) * 100 if old_price > 0 else float('inf')
            
            print(f"{car['Brand']:<15} {car['Model']:<15} {car['Fuel Type']:<10} {car['Transmission']:<12} {old_price:>15,.2f} {new_price:>15,.2f} {diff_pct:>10.2f}%")
    
    return results

def main():
    """Main function to evaluate models"""
    try:
        # Step 1: Load models
        models = load_models()
        
        # Step 2: Get test data
        test_data = get_test_data()
        
        # Step 3: Evaluate model performance
        evaluation_results = evaluate_model_performance(models, test_data)
        
        # Step 4: Make sample predictions
        sample_predictions = predict_sample_cars()
        
        logger.info("Model evaluation complete!")
        
    except Exception as e:
        logger.error(f"Error in model evaluation: {str(e)}")

if __name__ == "__main__":
    main() 