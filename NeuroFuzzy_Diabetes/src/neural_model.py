from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout

def build_nn(input_dim):
    model = Sequential([
        Dense(16, activation='relu', input_dim=input_dim),
        Dropout(0.2),
        Dense(8, activation='relu'),
        Dense(1, activation='sigmoid')
    ])
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model

#Train the model

from preprocess import load_data
from neural_model import build_nn

X_train, X_test, y_train, y_test = load_data()
model = build_nn(X_train.shape[1])
model.fit(X_train, y_train, epochs=50, batch_size=16, validation_data=(X_test, y_test))
