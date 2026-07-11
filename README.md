Smart Courier Recommendation System

Overview

The Smart Courier Recommendation System is a machine learning-based application that recommends the most suitable courier partner for a shipment based on delivery characteristics. The system predicts delivery cost and processing time for multiple courier partners and ranks them to recommend the best available option.

The project consists of two applications:

- A Flask web application for courier recommendation.
- A Streamlit dashboard for interactive visualization and analysis of courier performance.

Objectives

The primary objectives of this project are:

- Predict delivery cost using machine learning.
- Predict courier processing time.
- Compare multiple courier partners for the same shipment.
- Recommend the best courier based on predicted performance.
- Provide an interactive dashboard for business analysis.

Features

- Delivery cost prediction
- Processing time prediction
- Courier partner comparison
- Performance score calculation
- Automated courier recommendation
- Interactive Streamlit dashboard
- Delivery route visualization using Leaflet maps
- Interactive charts using Plotly

Machine Learning Models

The system uses supervised machine learning models trained on courier shipment data.

Models included:

- Delivery Cost Prediction Model
- Processing Time Prediction Model

The trained models are stored using Joblib and are loaded during application execution.

Technology Stack

Programming Language

- Python

Machine Learning

- XGBoost
- Scikit-learn
- Joblib
- NumPy
- Pandas

Web Framework

- Flask

Dashboard

- Streamlit

Visualization

- Plotly

Maps

- Leaflet
- OpenStreetMap

Project Structure

Smart-Courier-Recommendation-System
│
├── app.py
├── dashboard.py
├── models
│   ├── delivery_cost_model.pkl
│   ├── delivery_time_model.pkl
│   └── label_encoders.pkl
│
├── templates
├── static
├── requirements.txt
└── README.md

Installation

Clone the repository

```bash
git clone https://github.com/7604diya/Smart-Courier-Recommendation-System.git
```

Navigate to the project directory

```bash
cd Smart-Courier-Recommendation-System
```

Install the required packages

```bash
pip install -r requirements.txt
```

Running the Application

Run the Flask application

```bash
python app.py
```

Run the Streamlit dashboard

```bash
streamlit run dashboard.py
```

Dashboard

The Streamlit dashboard provides:

- Best courier recommendation
- Predicted delivery cost
- Estimated processing time
- Courier ranking table
- Cost comparison
- Processing time comparison
- Delivery route visualization

Future Enhancements

Possible improvements include:

- Real-time shipment tracking
- Traffic-aware route optimization
- Google Maps API integration
- User authentication
- Shipment history
- Model retraining with live data
- REST API integration

Author

Diya
