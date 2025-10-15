import os
from preprocess import load_data
from neural_model import build_nn
# Corrected import to use the new function name
from hybrid_neuro_fuzzy import hybrid_predict_with_details
from evaluate import evaluate_model

def main():
    """Main function to run the training and evaluation pipeline."""
    data_path = os.path.join('data', 'diabetes.csv')

    print("Loading and preprocessing data...")
    X_train, X_test, y_train, y_test = load_data(data_path)

    print("Building the neural network model...")
    model = build_nn(X_train.shape[1])

    print("Training the model...")
    model.fit(X_train, y_train, epochs=50, batch_size=16, validation_data=(X_test, y_test), verbose=1)
    
    os.makedirs('results', exist_ok=True)
    model.save('results/diabetes_model.h5')
    print("Model saved to results/diabetes_model.h5")

    print("Making predictions with the hybrid neuro-fuzzy model...")
    # Corrected function call to use the new function
    hybrid_predictions = hybrid_predict_with_details(model, X_test)

    print("\n--- Hybrid Model Evaluation ---")
    evaluate_model(y_test, hybrid_predictions)

if __name__ == "__main__":
    main()
