# -*- coding: utf-8 -*-
"""
Created on Wed Dec 18 19:06:18 2024

@author: unique
"""

import numpy as np
import pickle

loaded_model = pickle.load(open('G:/New folder/Deploying ml models/heart_disease_model.sav', 'rb'))

input_data = (45,1,0,115,260,0,0,185,0,0,2,0,2)
input_data_as_numpy_array= np.asarray(input_data)
input_data_reshaped = input_data_as_numpy_array.reshape(1,-1)
prediction =loaded_model.predict(input_data_reshaped)
print(prediction)
if (prediction[0]== 0):
  print('The Person does not have a Heart Disease')
else:
  print('The Person has Heart Disease')