WOA7015 - Assignment 3: Fetus Health Classification MLP

This repository contains the project for Assignment 3 of the WOA7015 Advanced Machine Learning course. The objective is to build, tune, and analyze a 2-layer Multilayer Perceptron (MLP) using PyTorch to classify fetus health status.

🔬 Project Overview

The main Jupyter Notebook (.ipynb) file implements a complete machine learning pipeline:

Data Preprocessing: Loads the raw CSV data, scales features using StandardScaler, and correctly encodes text labels ('Healthy', 'Preterm') into integers.

MLP Architecture: Defines a 2-layer MLP with ReLU activations and Dropout / Weight Decay for regularization.

Hyperparameter Tuning: Implements a Gridsearch to systematically test 48 combinations of different learning rates, batch sizes, hidden layer dimensions, and regularization strengths.

Model Ranking: Uses a robust metric (final-epoch accuracy) to select the most stable, non-overfitting model.

Analysis: Generates Loss and Accuracy plots for the best-performing model, identifying the optimal "Early Stopping" point.

📂 Files in this Repository

Assignment3_Code(final): The main Google Colab notebook containing all Python code. 

Fetus_trainingdata.csv: The dataset used for training the model.

Fetus_testingdata.csv: The dataset used for evaluating the model.

README.md: This file.

🚀 How to Run

Environment: This project is best run in Google Colab.

Upload Files: Open the .ipynb notebook in Colab. Upload Fetus_trainingdata.csv and Fetus_testingdata.csv to the session's root directory (using the left-side "Files" panel).

Execute: Run all cells in the notebook from top to bottom.

The Gridsearch (Step 5-7) will run first to generate the results table.

Step 8 will then automatically train the best model found and generate the final analysis plots.

🛠️ Dependencies

This project relies on the following Python libraries:

pandas

numpy

torch (PyTorch)

scikit-learn (for StandardScaler)

matplotlib
