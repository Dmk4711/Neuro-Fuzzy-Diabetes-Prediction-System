🧠 Neuro-Fuzzy Diabetes Prediction System
This project is a hybrid intelligent system that combines a Deep Learning model (Neural Network) with a Soft Computing technique (Fuzzy Logic) to predict the likelihood of a patient having diabetes. The system is deployed as an interactive web application using Streamlit.

The core idea is to leverage the pattern-recognition capabilities of neural networks with the interpretability and uncertainty-handling of fuzzy logic, creating a more robust and explainable prediction model.

✨ Features
Hybrid Model: Integrates a TensorFlow/Keras Neural Network with a scikit-fuzzy rule-based inference system.

Data-Driven & Rule-Based: The neural network learns from data, while the fuzzy system applies expert-like rules to handle ambiguous inputs.

Explainable AI (XAI): The web app visualizes the fuzzy logic reasoning, showing how input values (like Glucose, BMI, and Age) are interpreted.

Interactive Web App: A user-friendly interface built with Streamlit that allows for real-time predictions by adjusting patient data.

Modular Codebase: The project is structured into separate modules for data preprocessing, model building, and evaluation.

🚀 Getting Started
Follow these instructions to set up and run the project on your local machine.

1. Prerequisites
Python (Version 3.10 is recommended for compatibility with tensorflow==2.10)

Git (for cloning the repository)

2. Setup and Installation
Step 1: Clone the repository

git clone <your-repository-url>
cd NeuroFuzzy_Diabetes

Step 2: Create and Activate a Virtual Environment
It is highly recommended to use a virtual environment. Use your Python 3.10 installation to create it.

# Replace the path with the actual path to your Python 3.10 executable
& "C:\Path\To\Your\Python310\python.exe" -m venv .venv

# Activate the environment
.\.venv\Scripts\Activate.ps1

Step 3: Install Dependencies
Install all the required packages from the requirements.txt file.

pip install -r requirements.txt

3. Usage
The project has two main parts: training the model and running the interactive application.

Step 1: Train the Model
You must run the training script first. This will process the data, train the neural network, and save the final model to the results/ directory as diabetes_model.h5.

python src/main.py

Step 2: Launch the Streamlit Web App
After the model has been trained and saved, you can launch the interactive web application.

streamlit run app/streamlit_app.py

A new tab will open in your web browser at http://localhost:8501.

📁 Project Structure
NeuroFuzzy_Diabetes/
│
├── app/
│   └── streamlit_app.py        # The interactive web application
│
├── data/
│   └── diabetes.csv            # The dataset
│
├── results/
│   ├── diabetes_model.h5       # The saved, trained model
│   └── confusion_matrix.png    # The evaluation plot
│
├── src/
│   ├── __init__.py
│   ├── preprocess.py           # Data loading and scaling
│   ├── neural_model.py         # Neural network definition
│   ├── fuzzy_module.py         # Fuzzy logic rules and system
│   ├── hybrid_neuro_fuzzy.py   # Logic to combine NN and Fuzzy
│   ├── evaluate.py             # Performance evaluation script
│   └── main.py                 # Main script to train the model
│
└── requirements.txt            # Project dependencies
