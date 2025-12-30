# -*- coding: utf-8 -*-
"""
Created on Thu Dec 19 09:31:53 2024

@author: unique
"""

import numpy as np
import pickle

loaded_model = pickle.load(open('G:/New folder/Deploying ml models/parkinsons_model.sav', 'rb'))

input_data= (195.07600,206.89600,192.05500,0.00289,0.00001,0.00166,0.00168,0.00498,0.01098,0.09700,0.00563,0.00680,0.00802,0.01689,0.00339,26.77500,0.422229,0.741367,-7.348300,0.177551,1.743867,0.085569)  
input_data_as_numpy_array = np.asarray(input_data)
input_data_reshaped = input_data_as_numpy_array.reshape(1,-1)

prediction = loaded_model.predict(input_data_reshaped)
print(prediction)
if(prediction[0] == 0):
  print("The Person does not have Parkinsons Disease")
else:
  print("The Person has Parkinsons")