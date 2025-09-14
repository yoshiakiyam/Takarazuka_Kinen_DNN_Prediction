import pandas as pd

df = pd.read_csv("data.csv")

import pickle


import tensorflow as tf

from sklearn.preprocessing import LabelEncoder
label_encoder = LabelEncoder()

df = df[df['タイム']!="0."]

df=df.drop(["タイム","厩舎","着差","上り","1角","2角","3角","4角","前回年",'前回人気','馬名','前回レース','生産者','馬主','父','母','母父'],axis=1)
df=df[df["前回着順"] != "-"]




import numpy as np

def NormalizeData(data):
    return (data - np.min(data)) / (np.max(data) - np.min(data))

col_to_normalize = ["枠","馬","斤量",'年齢',"人気","単","馬体重","場体重変化","馬数","前回着順","前回月","前回日","前回距離"]

for i in col_to_normalize:  
    df[i]= NormalizeData(df[i].astype(int))

    

#df = pd.get_dummies(df)

#df["騎手"] = label_encoder.fit_transform(df["騎手"])
#df["父系"] = label_encoder.fit_transform(df["父系"])
#df["母父系"] = label_encoder.fit_transform(df["母父系"])
#df["前回場所"] = label_encoder.fit_transform(df["前回場所"])
#df["場所"] = label_encoder.fit_transform(df["場所"])
df=df.drop(['父系','母父系','前回場所','騎手'],axis=1)
df = pd.get_dummies(df)

with open('ver0.2data.pickle','wb') as w:
    pickle.dump(df,w)
    
    
