# Bengaluru House Price Prediction

This project predicts house prices in Bengaluru using a machine learning model trained on the `Bengaluru_House_Data1.csv` dataset. It is designed for Jupyter Notebook users, with separate notebooks for EDA, preprocessing, training, prediction, and visualization. The trained model (`best_house_price_model.pkl`) is reusable to avoid retraining.

## Project Structure
```
bengaluru_house_price_prediction/
│
├── data/
│   ├── Bengaluru_House_Data1.csv  # Input dataset
│   ├── processed_data.csv         # Preprocessed dataset
├── models/
│   ├── best_house_price_model.pkl # Trained model
├── plots/
│   ├── all_models_comparison.png  # Comparison plot of actual vs. predicted prices
├── src/
│   ├── utils.py                   # Utility functions
├── notebooks/
│   ├── 01_eda.ipynb              # Exploratory Data Analysis
│   ├── 02_preprocess.ipynb       # Data preprocessing
│   ├── 03_train_model.ipynb      # Model training and evaluation
│   ├── 04_predict.ipynb          # Prediction using saved model
│   ├── 05_visualize_predictions.ipynb  # Visualize actual vs. predicted prices
├── requirements.txt              # Dependencies
├── README.md                    # This file
└── run_all.sh                   # Script to run all notebooks (optional)
```

## Setup
1. Create the folder structure as shown above.
2. Place `Bengaluru_House_Data1.csv` in the `data/` directory.
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
4. Start Jupyter Notebook:
   ```bash
   jupyter notebook
   ```

## Usage
Run the notebooks in sequence for a complete workflow. Each notebook is modular and can be run independently if prerequisites are met.

### 1. Exploratory Data Analysis
- Open `notebooks/01_eda.ipynb`.
- Run all cells to explore the dataset and generate visualizations.
- **Output**: Visualizations (e.g., histograms, correlation heatmaps).

### 2. Data Preprocessing
- Open `notebooks/02_preprocess.ipynb`.
- Run all cells to preprocess the dataset and save it as `data/processed_data.csv`.
- **Output**: `data/processed_data.csv`.

### 3. Model Training
- Open `notebooks/03_train_model.ipynb`.
- Run all cells to train models, perform GridSearchCV, and save the best model.
- **Output**: `models/best_house_price_model.pkl` and model evaluation metrics.

### 4. Prediction
- Open `notebooks/04_predict.ipynb`.
- Run all cells to load the saved model and make predictions.
- **Example**: Predict price for Basavangudi, 670 sqft, 1 bath, 1 BHK.
- **Output**: Predicted price in Lakhs.

### 5. Visualize Predictions
- Open `notebooks/05_visualize_predictions.ipynb`.
- Run all cells to generate a bar plot comparing actual vs. predicted prices for 10 random test samples across all models.
- **Output**: `plots/all_models_comparison.png` and a table of actual vs. predicted prices.

### Running All Notebooks (Optional)
Use the `run_all.sh` script to execute all notebooks sequentially:
```bash
bash run_all.sh
```

## Notes
- **Reusing the Model**: The `best_house_price_model.pkl` file allows predictions without retraining, preserving accuracy. Run `04_predict.ipynb` or `05_visualize_predictions.ipynb` to use the saved model.
- **Data Consistency**: `processed_data.csv` is required for predictions and visualizations to validate feature columns (e.g., locations).
- **Accuracy**: The model is saved after training, ensuring consistent predictions. Retraining is only needed if the dataset or preprocessing changes.
- **Environment**: Use Jupyter Notebook for interactive analysis. Ensure all dependencies are installed via `requirements.txt`.
- **Plots**: The `all_models_comparison.png` plot is saved in the `plots/` directory and shows actual vs. predicted prices for better model comparison.

## Dependencies
See `requirements.txt` for the full list of required Python libraries.