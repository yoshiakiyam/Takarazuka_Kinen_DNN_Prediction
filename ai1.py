import random

random.seed(123)

import pickle

with open('ver0.2data.pickle','rb') as w:
    df = pickle.load(w)

x=df.drop(["着"], axis=1)

y=df['着']

x = x.values.tolist()
y = y.values.tolist()


import pandas as pd
import tensorflow as tf
from tensorflow import keras
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import numpy as np

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=.2)#shuffles given x and y values to train and test


#ver 0.1.1, 155 0.5d 2100 2100 2100 2100 19



def build_model1(para):

    my_model = keras.Sequential()
    my_model.add(keras.layers.Dense(units=22, activation='relu', input_dim=len(x[0])))
    
    my_model.add(keras.layers.Dense(units=50, activation='relu'))
    my_model.add(keras.layers.Dense(units=para, activation='relu'))
    my_model.add(keras.layers.Dense(units=50, activation='relu'))

    my_model.add(keras.layers.Dense(units=19, activation='softmax'))

    my_model.compile(loss='sparse_categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
    
    return my_model


early_stopping = keras.callbacks.EarlyStopping( 
    monitor='val_loss',   # Metric to monitor for improvement
    patience=25,           # Number of epochs with no improvement after which training will be stopped
    verbose=0            # Verbosity mode: 0 - silent, 1 - progress bar, 2 - one line per epoch
)

result={}

start = 50
end = 310
step = 50

values_float = np.arange(0, 1, 0.3).tolist()
values = range(start, end, step)

for param in values:
    param_result=[]
    for i in range(120):
        

        model = build_model1(param)

        model.fit(x_train, y_train, validation_data=(x_test, y_test), epochs=500, batch_size=32,callbacks=[early_stopping])

            
        p=model.evaluate(x_test, y_test)
        param_result.append(p[1])
        
    result[param] = sum(param_result) / len(param_result)

print(result)

