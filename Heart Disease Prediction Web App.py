# -*- coding: utf-8 -*-
"""
Created on Wed Dec 18 19:14:07 2024

@author: unique
"""

import numpy as np
import pickle
import streamlit as st

loaded_model = pickle.load(open('G:/New folder/Deploying ml models/heart_disease_model.sav', 'rb'))

def heartdisease_prediction(input_data):
    
    input_data_as_numpy_array= np.asarray(input_data)
    
    input_data_reshaped = input_data_as_numpy_array.reshape(1,-1)
    
    prediction =loaded_model.predict(input_data_reshaped)
    
    print(prediction)
    
    if (prediction[0]== 0):
      print('The Person does not have a Heart Disease')
    else:
      print('The Person has Heart Disease')
    
def main():
    st.title('Heart Disease Prediction Web App')    
    
    
    
    age=st.text_input('Age Of the Person')
    sex=st.text_input('Sex Of the Person')
    cp=st.text_input('CP Value')
    trestbps=st.text_input('trestbps Value')
    chol=st.text_input('Chol Value')
    fbs=st.text_input('Fbs Value')
    restecg=st.text_input('Restecg Value')
    thalach=st.text_input('Thalach Value')
    exang=st.text_input('Exang Value')
    oldpeak=st.text_input('Oldpeak Value')
    slope=st.text_input('Slope Value')
    ca=st.text_input('Ca Value')
    thal=st.text_input('Thal Value')
    
    diagnosis = ''
    
    if st.button('Heart Disease Test Result'):
        diagnosis = heartdisease_prediction([age,sex,cp,trestbps,chol,fbs,restecg,thalach,exang,oldpeak,slope,ca,thal])
        
    st.success(diagnosis)        
    
if __name__ == "__main__":
    main()
