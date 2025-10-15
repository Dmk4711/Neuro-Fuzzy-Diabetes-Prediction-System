from fuzzy_module import create_fuzzy_system
import numpy as np

def hybrid_predict_with_details(model, X_test):
    """
    Performs hybrid prediction.
    - If multiple samples are provided (from main.py), it returns an array of binary predictions.
    - If a single sample is provided (from streamlit_app.py), it returns a detailed dictionary.
    """
    fuzzy_sys = create_fuzzy_system()
    y_pred_nn = model.predict(X_test, verbose=0).flatten()
    
    all_binary_predictions = []
    first_sample_details = {}

    for i, row in enumerate(X_test):
        # Denormalize the values for the fuzzy system
        glucose, bmi, age = row[1]*200, row[5]*50, row[7]*80
        
        try:
            fuzzy_sys.input['glucose'] = glucose
            fuzzy_sys.input['bmi'] = bmi
            fuzzy_sys.input['age'] = age
            fuzzy_sys.compute()
            fuzzy_risk = fuzzy_sys.output['risk']
        except Exception as e:
            # Default to a neutral score if fuzzy rules fail for some reason
            fuzzy_risk = 0.5
            print(f"Fuzzy system warning for input {i}: {e}")


        nn_score = y_pred_nn[i]
        
        final_pred_score = (0.7 * nn_score) + (0.3 * fuzzy_risk)
        binary_prediction = 1 if final_pred_score > 0.5 else 0
        all_binary_predictions.append(binary_prediction)

        # For the Streamlit app, we only need details from the first (and only) sample
        if i == 0:
            first_sample_details = {
                "binary_prediction": binary_prediction,
                "final_score": final_pred_score,
                "nn_score": nn_score,
                "fuzzy_score": fuzzy_risk,
                "fuzzy_inputs": {'glucose': glucose, 'bmi': bmi, 'age': age},
                "fuzzy_system_sim": fuzzy_sys
            }

    # Return the appropriate output based on the number of samples
    if X_test.shape[0] == 1:
        return first_sample_details
    else:
        return np.array(all_binary_predictions)

