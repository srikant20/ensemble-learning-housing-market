#!/bin/bash
# Run all Jupyter notebooks sequentially
jupyter nbconvert --to notebook --execute --inplace notebooks/01_eda.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/02_preprocess.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/03_train_model.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/04_predict.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/05_visualize_predictions.ipynb
echo "All notebooks executed successfully."