# Smart Courier Recommendation & AI Shipment Intelligence System

## Project Overview

The Smart Courier Recommendation & AI Shipment Intelligence System is an AI-powered logistics application that predicts delivery cost and processing time using Machine Learning models and recommends the most suitable courier partner for a shipment.

The application also integrates a Large Language Model (LLM) to provide shipment risk analysis, logistics recommendations, and cost optimization suggestions.

---

## Features

- Delivery Cost Prediction using Machine Learning
- Shipment Processing Time Prediction
- Smart Courier Recommendation Engine
- Courier Performance Scoring
- Interactive Delivery Route Visualization
- AI Shipment Intelligence
- Shipment Risk Analysis
- Packaging Recommendations
- Cost Optimization Suggestions
- Courier Rankings
- Download Courier Rankings as CSV
- Interactive Analytics Dashboard using Streamlit

---

## Machine Learning Models

| Model | Purpose |
|--------|---------|
| XGBoost Regressor | Delivery Cost Prediction |
| XGBoost Regressor | Processing Time Prediction |

---

## AI Shipment Intelligence

The system integrates Groq Llama 3.3 to analyze shipment details and provide intelligent logistics insights.

The AI considers:

- Courier Partner
- Predicted Delivery Cost
- Predicted Processing Time
- Package Type
- Package Weight
- Distance
- Weather Condition
- Vehicle Type

The AI generates:

- Overall Shipment Risk
- Potential Delivery Risks
- Packaging Recommendations
- Cost Optimization Suggestions

---

## Technology Stack

### Frontend

- HTML
- CSS
- JavaScript
- Leaflet.js

### Backend

- Flask
- Python

### Machine Learning

- XGBoost
- Scikit-learn
- Pandas
- NumPy

### AI

- Groq API
- Llama 3.3 70B Versatile

### Dashboard

- Streamlit
- Plotly

---

## Project Structure

```
Smart-Courier-Recommendation-System/
│
├── app.py
├── dashboard.py
├── ai_risk.py
├── requirements.txt
│
├── models/
│   ├── cost_model.pkl
│   ├── time_model.pkl
│
├── templates/
│   ├── index.html
│   ├── results.html
│
├── static/
│
└── README.md
```

---

## Installation

Clone the repository

```bash
git clone https://github.com/7604diya/Smart-Courier-Recommendation-System.git
```

Move to the project directory

```bash
cd Smart-Courier-Recommendation-System
```

Install the required dependencies

```bash
pip install -r requirements.txt
```

Set your Groq API Key

### Windows

```bash
setx GROQ_API_KEY "YOUR_API_KEY"
```

### Linux/macOS

```bash
export GROQ_API_KEY="YOUR_API_KEY"
```

---

## Running the Application

### Flask Application

```bash
python app.py
```

Open:

```
http://127.0.0.1:5000
```

### Streamlit Dashboard

```bash
streamlit run dashboard.py
```

---

## Dashboard

The analytics dashboard includes:

- Courier Performance Analysis
- Delivery Cost Distribution
- Processing Time Analysis
- Weather Analysis
- Vehicle Distribution
- Courier Rankings
- CSV Report Download

---

## Future Enhancements

- Real-Time Courier APIs
- Live Shipment Tracking
- Weather API Integration
- Dynamic Route Optimization
- AI Risk Score Visualization
- Customer Chatbot
- Cloud Deployment

---

## Screenshots

Add screenshots of the following pages:

- Home Page
- Courier Recommendation Page
- AI Shipment Intelligence Popup
- Analytics Dashboard

---


## License

This project is developed for educational and portfolio purposes.
