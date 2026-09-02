import pandas as pd
import os

from tensorflow.keras.models import Sequential
from tensorflow.keras import layers
from tensorflow.keras.metrics import Precision, RootMeanSquaredError
from tensorflow.keras.callbacks import EarlyStopping
from cycling_manager.registry_2 import save_model


def test_model():
    
    """
    quick model to test mlflow interface
    """
    
    df = pd.read_csv(f'{os.getenv("LOCAL_DATA_PATH")}/raw_data/merged_clean.csv', index_col=0).dropna(subset=['ProfileScore:', 'Vert. meters:', 'result'], how='any')
    X = df[['ProfileScore:', 'Vert. meters:']].to_numpy()
    y = df.result.to_numpy()   
    
    model = Sequential()

    model.add(layers.Dense(10))
    model.add(layers.Dense(1, activation='linear'))

    model.compile(loss='mae', metrics=RootMeanSquaredError())
    
    es = EarlyStopping(monitor='val_root_mean_squared_error', mode='min')

    model.fit(X,y, epochs=10, callbacks=[es], validation_split=0.2)

    params = {
        'test_mae':10
    }

    metrics = {
        'test_metrics':10
    }

    save_model(model, params=params,  metrics=metrics)
    
if __name__=='__main__':
    test_model()