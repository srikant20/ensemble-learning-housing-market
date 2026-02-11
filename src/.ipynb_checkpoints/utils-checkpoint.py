import pandas as pd
import numpy as np
import joblib
import os
from sklearn.model_selection import train_test_split, GridSearchCV, ShuffleSplit
from sklearn.preprocessing import OneHotEncoder, StandardScaler, PolynomialFeatures
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from sklearn.metrics import mean_squared_error

def preprocess_data(df):
    """
    Preprocess the raw dataset to prepare it for model training.
    Args:
        df (pd.DataFrame): Raw dataset (e.g., Bengaluru_House_Data.csv)
    Returns:
        pd.DataFrame: Processed dataset with selected features and log-transformed price
    """
    try:
        # Copy dataframe to avoid modifying original
        df = df.copy()

        # Handle missing values
        df['location'] = df['location'].fillna('Unknown')
        df['size'] = df['size'].fillna(df['size'].mode()[0])
        df['bath'] = df['bath'].fillna(df['bath'].median())
        
        # Convert 'size' to BHK (e.g., '2 BHK' -> 2)
        df['bhk'] = df['size'].apply(lambda x: int(x.split(' ')[0]) if isinstance(x, str) else x)
        
        # Clean 'total_sqft' (handle ranges and units)
        def convert_sqft_to_num(x):
            try:
                if isinstance(x, str):
                    if '-' in x:
                        low, high = map(float, x.split('-'))
                        return (low + high) / 2
                    return float(x)
                return float(x)
            except:
                return None
        
        df['total_sqft'] = df['total_sqft'].apply(convert_sqft_to_num)
        df = df.dropna(subset=['total_sqft'])
        
        # Create interaction feature
        df['bhk_bath_interaction'] = df['bhk'] * df['bath']
        
        # Filter outliers
        df = df[df['total_sqft'].between(300, 5000)]
        df = df[df['bhk'].between(1, 10)]
        df = df[df['bath'].between(1, 10)]
        df = df[df['price'] > 0]
        
        # Log-transform price
        df['price'] = np.log1p(df['price'])
        
        # Select relevant columns
        selected_columns = ['location', 'total_sqft', 'bath', 'bhk', 'bhk_bath_interaction', 'price']
        df = df[selected_columns]
        
        # Clean location (group rare locations)
        location_counts = df['location'].value_counts()
        df['location'] = df['location'].apply(lambda x: x if location_counts.get(x, 0) >= 10 else 'Other')
        
        return df
    
    except Exception as e:
        print(f"Error in preprocess_data: {e}")
        raise

def predict_price(location, sqft, bath, bhk, model):
    """
    Predict house price for a given location, sqft, bath, and bhk using the specified model.
    Args:
        location (str): Location name
        sqft (float): Total square footage
        bath (float): Number of bathrooms
        bhk (int): Number of bedrooms
        model: Trained model object
    Returns:
        float: Predicted price in Lakhs
    """
    try:
        if sqft < 300 or sqft > 5000:
            raise ValueError("Total Sqft must be between 300 and 5000")
        if bath < 1 or bath > 10:
            raise ValueError("Bathrooms must be between 1 and 10")
        if bhk < 1 or bhk > 10:
            raise ValueError("BHK must be between 1 and 10")

        data = {
            'location': [location],
            'total_sqft': [sqft],
            'bath': [bath],
            'bhk': [bhk],
            'bhk_bath_interaction': [bhk * bath]
        }
        x_df = pd.DataFrame(data)
        log_price = model.predict(x_df)[0]
        return np.expm1(log_price)
    except Exception as e:
        print(f"Prediction Error: {e}")
        return None

def load_model(model_name):
    """
    Load a model from the models directory.
    Args:
        model_name (str): Name of the model (e.g., 'linear_regression', 'best_house_price')
    Returns:
        Trained model object or None if loading fails
    """
    try:
        project_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
        model_path = os.path.join(project_dir, 'models', f'{model_name}_model.pkl')
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file not found at {model_path}")
        model = joblib.load(model_path)
        return model
    except Exception as e:
        print(f"Error loading model {model_name}: {e}")
        return None

def evaluate_models_on_training_and_testing_data(X, y):
    """
    Train and evaluate models, loading existing models if available.
    Args:
        X (pd.DataFrame): Features
        y (pd.Series): Target (log-transformed price)
    Returns:
        tuple: (results dictionary, trained models dictionary)
    """
    try:
        # Define preprocessing pipeline
        categorical_features = ['location']
        numeric_features = ['total_sqft', 'bath', 'bhk', 'bhk_bath_interaction']
        preprocessor = ColumnTransformer(
            transformers=[
                ('num', Pipeline(steps=[
                    ('imputer', SimpleImputer(strategy='median')),
                    ('scaler', StandardScaler()),
                    ('poly', PolynomialFeatures(degree=2, include_bias=False))
                ]), numeric_features),
                ('cat', OneHotEncoder(drop='first', handle_unknown='ignore'), categorical_features)
            ])

        # Define models and parameter grids
        models = {
            'linear_regression': {
                'model': Pipeline([
                    ('preprocessor', preprocessor),
                    ('feature_selection', SelectKBest(score_func=f_regression)),
                    ('regressor', LinearRegression())
                ]),
                'params': {'feature_selection__k': [30, 50, 70]}
            },
            'ridge': {
                'model': Pipeline([
                    ('preprocessor', preprocessor),
                    ('feature_selection', SelectKBest(score_func=f_regression)),
                    ('regressor', Ridge())
                ]),
                'params': {'feature_selection__k': [30, 50, 70], 'regressor__alpha': [0.01, 0.1, 1, 10]}
            },
            'lasso': {
                'model': Pipeline([
                    ('preprocessor', preprocessor),
                    ('feature_selection', SelectKBest(score_func=f_regression)),
                    ('regressor', Lasso(max_iter=10000))
                ]),
                'params': {'feature_selection__k': [30, 50, 70], 'regressor__alpha': [0.0001, 0.001, 0.01, 0.1], 'regressor__selection': ['cyclic', 'random']}
            },
            'decision_tree': {
                'model': Pipeline([
                    ('preprocessor', preprocessor),
                    ('feature_selection', SelectKBest(score_func=f_regression)),
                    ('regressor', DecisionTreeRegressor())
                ]),
                'params': {'feature_selection__k': [30, 50, 70], 'regressor__max_depth': [None, 5, 10], 'regressor__min_samples_split': [2, 5]}
            },
            'random_forest': {
                'model': Pipeline([
                    ('preprocessor', preprocessor),
                    ('feature_selection', SelectKBest(score_func=f_regression)),
                    ('regressor', RandomForestRegressor())
                ]),
                'params': {'feature_selection__k': [30, 50, 70], 'regressor__n_estimators': [50, 100, 200], 'regressor__max_depth': [None, 10, 20], 'regressor__min_samples_split': [2, 5]}
            },
            'gradient_boosting': {
                'model': Pipeline([
                    ('preprocessor', preprocessor),
                    ('feature_selection', SelectKBest(score_func=f_regression)),
                    ('regressor', GradientBoostingRegressor())
                ]),
                'params': {'feature_selection__k': [30, 50, 70], 'regressor__n_estimators': [100, 200], 'regressor__learning_rate': [0.01, 0.05, 0.1], 'regressor__max_depth': [3, 5, 7]}
            },
            'xgboost': {
                'model': Pipeline([
                    ('preprocessor', preprocessor),
                    ('feature_selection', SelectKBest(score_func=f_regression)),
                    ('regressor', XGBRegressor(objective='reg:squarederror', verbosity=0))
                ]),
                'params': {'feature_selection__k': [30, 50, 70], 'regressor__n_estimators': [100, 200], 'regressor__learning_rate': [0.01, 0.05, 0.1], 'regressor__max_depth': [3, 5, 7]}
            },
            'lightgbm': {
                'model': Pipeline([
                    ('preprocessor', preprocessor),
                    ('feature_selection', SelectKBest(score_func=f_regression)),
                    ('regressor', LGBMRegressor(verbose=-1))
                ]),
                'params': {'feature_selection__k': [30, 50, 70], 'regressor__n_estimators': [100, 200], 'regressor__learning_rate': [0.01, 0.05, 0.1], 'regressor__max_depth': [3, 5, 7]}
            }
        }

        # Train and evaluate models
        results = {}
        trained_models = {}
        best_model = None
        best_rmse = float('inf')
        best_model_name = None
        project_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
        models_dir = os.path.join(project_dir, 'models')
        os.makedirs(models_dir, exist_ok=True)

        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

        for model_name, config in models.items():
            model_path = os.path.join(models_dir, f'{model_name}_model.pkl')
            try:
                # Check if model file exists and is valid
                if os.path.exists(model_path):
                    try:
                        model = joblib.load(model_path)
                        # Test model compatibility
                        model.predict(X_train.head(1))
                        print(f'{model_name} - Using existing model from {model_path}')
                        trained_models[model_name] = model
                        # Estimate RMSE using test set
                        y_pred_train = model.predict(X_train)
                        y_pred_test = model.predict(X_test)
                        train_rmse = np.sqrt(mean_squared_error(y_train, y_pred_train))
                        test_rmse = np.sqrt(mean_squared_error(y_test, y_pred_test))
                        results[model_name] = {'train_rmse': train_rmse, 'test_rmse': test_rmse}
                        continue
                    except Exception as e:
                        print(f'{model_name} - Existing model at {model_path} is invalid: {e}. Retraining...')

                # Train model if no valid file exists
                print(f'Training {model_name}...')
                grid_search = GridSearchCV(
                    config['model'],
                    param_grid=config['params'],
                    cv=ShuffleSplit(n_splits=5, test_size=0.2, random_state=0),
                    scoring='neg_mean_squared_error',
                    n_jobs=-1
                )
                grid_search.fit(X_train, y_train)

                # Save model
                joblib.dump(grid_search.best_estimator_, model_path)
                print(f'Saved {model_name} model to {model_path}')

                # Evaluate
                y_pred_train = grid_search.predict(X_train)
                y_pred_test = grid_search.predict(X_test)
                train_rmse = np.sqrt(mean_squared_error(y_train, y_pred_train))
                test_rmse = np.sqrt(mean_squared_error(y_test, y_pred_test))
                results[model_name] = {'train_rmse': train_rmse, 'test_rmse': test_rmse}
                trained_models[model_name] = grid_search.best_estimator_

                # Track best model
                if test_rmse < best_rmse:
                    best_rmse = test_rmse
                    best_model = grid_search.best_estimator_
                    best_model_name = model_name

            except Exception as e:
                print(f'Error with {model_name}: {e}')

        # Save best model
        if best_model is not None:
            best_model_path = os.path.join(models_dir, 'best_house_price_model.pkl')
            joblib.dump(best_model, best_model_path)
            print(f'Saved best model ({best_model_name}) to {best_model_path} with RMSE: {best_rmse:.4f}')
        else:
            print("No models trained. Checking for existing best model...")
            best_model_path = os.path.join(models_dir, 'best_house_price_model.pkl')
            if os.path.exists(best_model_path):
                try:
                    best_model = joblib.load(best_model_path)
                    print(f'Using existing best model from {best_model_path}')
                except Exception as e:
                    print(f'Error loading best model from {best_model_path}: {e}')

        return results, trained_models

    except Exception as e:
        print(f'Error in evaluate_models_on_training_and_testing_data: {e}')
        raise