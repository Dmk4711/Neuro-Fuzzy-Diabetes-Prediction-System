import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

def load_data(path='data/diabetes.csv'):
    df = pd.read_csv(path)
    X = df.drop('Outcome', axis=1)
    y = df['Outcome']
    scaler = MinMaxScaler()
    X_scaled = scaler.fit_transform(X)
    return train_test_split(X_scaled, y, test_size=0.2, random_state=42)
