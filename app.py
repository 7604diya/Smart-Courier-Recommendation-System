from flask import Flask, render_template, request

from flask import Flask, render_template

from ai_risk import generate_risk_analysis

import pandas as pd
import numpy as np
import joblib

app = Flask(__name__)

cost_model = joblib.load("models/delivery_cost_model.pkl")
time_model = joblib.load("models/delivery_time_model.pkl")
label_encoders = joblib.load("models/label_encoders.pkl")

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/recommend", methods=["POST"])
def recommend():

    
    package_type = request.form["package_type"]
    vehicle_type = request.form["vehicle_type"]
    delivery_mode = request.form["delivery_mode"]
    if delivery_mode == "express":
           expected_delivery = "Within 6-12 Hours"
    elif delivery_mode == "same day":
           expected_delivery = "Within 24 Hours"
    elif delivery_mode == "standard":
           expected_delivery = "Within 3-5 Days"
    elif delivery_mode == "two day":
           expected_delivery = "Within 2 Days"
    else:
           expected_delivery = "Not Available"
    region = request.form["region"]
    weather = request.form["weather_condition"]
    distance = float(request.form["distance_km"])
    weight = float(request.form["package_weight_kg"])

    
    package_type = label_encoders["package_type"].transform([package_type])[0]
    vehicle_type = label_encoders["vehicle_type"].transform([vehicle_type])[0]
    delivery_mode = label_encoders["delivery_mode"].transform([delivery_mode])[0]
    region = label_encoders["region"].transform([region])[0]
    weather = label_encoders["weather_condition"].transform([weather])[0]

    
    encoded_input = {
        "package_type": package_type,
        "vehicle_type": vehicle_type,
        "delivery_mode": delivery_mode,
        "region": region,
        "weather_condition": weather,
        "distance_km": distance,
        "package_weight_kg": weight
    }

    
    encoded_input["weight_category_Medium"] = int(2 <= weight < 5)
    encoded_input["weight_category_Heavy"] = int(5 <= weight < 15)
    encoded_input["weight_category_Very Heavy"] = int(15 <= weight < 30)
    encoded_input["weight_category_Bulk"] = int(weight >= 30)

    
    encoded_input["distance_category_Near"] = int(25 <= distance < 75)
    encoded_input["distance_category_Medium"] = int(75 <= distance < 150)
    encoded_input["distance_category_Far"] = int(150 <= distance < 250)
    encoded_input["distance_category_Very Far"] = int(distance >= 250)

    
    results = []

    for courier in label_encoders["delivery_partner"].classes_:

             partner = label_encoders["delivery_partner"].transform([courier])[0]

             model_input = encoded_input.copy()
             model_input["delivery_partner"] = partner

   
             cost_df = pd.DataFrame([model_input])
             cost_df = cost_df[cost_model.feature_names_in_]

    
             time_df = pd.DataFrame([model_input])
             time_df = time_df[time_model.feature_names_in_]

             predicted_cost = float(cost_model.predict(cost_df)[0])
             predicted_time = float(time_model.predict(time_df)[0])

             print(f"{courier} -> Cost: {predicted_cost:.2f}, Time: {predicted_time:.2f}")

             results.append({"Courier": courier,"Predicted Cost": round(predicted_cost, 2),"Predicted Time": round(max(predicted_time, 0.5), 2)})

    result_df = pd.DataFrame(results)    

    result_df["Cost Score"] = (result_df["Predicted Cost"].max() - result_df["Predicted Cost"]) / (result_df["Predicted Cost"].max() - result_df["Predicted Cost"].min() + 1e-6)
    result_df["Time Score"] = (result_df["Predicted Time"].max() - result_df["Predicted Time"]) / (result_df["Predicted Time"].max() - result_df["Predicted Time"].min() + 1e-6)
    result_df["Performance Score"] = (0.5 * result_df["Time Score"] +0.5 * result_df["Cost Score"]) * 100
    result_df["Stars"] = result_df["Performance Score"].apply(
    lambda x: "⭐⭐⭐⭐⭐" if x >= 80 else
              "⭐⭐⭐⭐" if x >= 60 else
              "⭐⭐⭐" if x >= 40 else
              "⭐⭐" if x >= 20 else
              "⭐")

    result_df = result_df.sort_values(by="Performance Score",ascending=False)

    best = result_df.iloc[0]
 
    risk_analysis = generate_risk_analysis(
    courier=best["Courier"],
    cost=best["Predicted Cost"],
    processing_time=best["Predicted Time"],
    package_type=request.form["package_type"],
    weight=request.form["package_weight_kg"],
    distance=request.form["distance_km"],
    weather=request.form["weather_condition"],
    vehicle=request.form["vehicle_type"])

    recommendations = []

    if best["Predicted Time"] == result_df["Predicted Time"].min():
               recommendations.append("✔ Fastest among all couriers")

    if best["Predicted Cost"] <= result_df["Predicted Cost"].mean():
               recommendations.append("✔ Competitive pricing")

    if best["Performance Score"] >= 0:
               recommendations.append("✔ Recommended by smart courier system")

    result_df.reset_index(drop=True, inplace=True)

    display_df = result_df[[
    "Courier",
    "Predicted Cost",
    "Predicted Time",
    "Performance Score",
    "Stars"]]

    return render_template(
    "results.html",
    best=best,
    expected_delivery=expected_delivery,
    delivery_mode=request.form["delivery_mode"],
    recommendations=recommendations,
    table=display_df.to_html(index=False),risk_analysis=risk_analysis
)

if __name__ == "__main__":
    app.run(debug=True)


