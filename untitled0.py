# -*- coding: utf-8 -*-
"""
Created on Fri Dec 27 12:09:43 2024

@author: unique
"""

import pickle
from flask import Flask, request, jsonify
import pandas as pd
from geopy.distance import geodesic

# Initialize Flask app
app = Flask(__name__)


with open('fare_model.pkl', 'rb') as file:
    model = pickle.load(file)

@app.route('/')
def home():
    return "Welcome to the Fare Prediction API!"

# Define the prediction route
@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get the input JSON data from the request
        data = request.get_json()
        
        # Extract the input features from the request
        pickup_latitude = data['pickup_latitude']
        pickup_longitude = data['pickup_longitude']
        dropoff_latitude = data['dropoff_latitude']
        dropoff_longitude = data['dropoff_longitude']
        passenger_count = data['passenger_count']
        hour_of_day = data['hour_of_day']
        day_of_week = data['day_of_week']

        # Calculate distance
        pickup_coordinates = (pickup_latitude, pickup_longitude)
        dropoff_coordinates = (dropoff_latitude, dropoff_longitude)
        distance = geodesic(pickup_coordinates, dropoff_coordinates).km
        
        # Prepare the input data for prediction
        input_data = pd.DataFrame([{
            'distance': distance,
            'hour_of_day': hour_of_day,
            'day_of_week': day_of_week,
            'passenger_count': passenger_count
        }])

        # Make the prediction using the trained model
        predicted_fare = model.predict(input_data)[0]
        
        # Return the predicted fare as a JSON response
        return jsonify({'predicted_fare': predicted_fare})

    except Exception as e:
        return jsonify({'error': str(e)}), 400


if __name__ == '__main__':
    app.run(debug=True)
