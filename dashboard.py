import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px


# ---------------- PAGE CONFIG ---------------- #

st.set_page_config(
    page_title="Smart Courier Recommendation Dashboard",
    page_icon="📦",
    layout="wide"
)

# ---------------- LOAD MODELS ---------------- #

cost_model = joblib.load("models/delivery_cost_model.pkl")
time_model = joblib.load("models/delivery_time_model.pkl")
label_encoders = joblib.load("models/label_encoders.pkl")

# ---------------- CSS ---------------- #

st.markdown("""
<style>

/* Main Background */
.stApp{
    background: linear-gradient(135deg,#EAF4FF,#F8FBFF);
}

/* Sidebar */
section[data-testid="stSidebar"]{
    background:#4873F7;
}

/* Sidebar text */
section[data-testid="stSidebar"] *{
    color:black;
}

/* Buttons */
.stButton>button{
    background:#007BFF;
    color:white;
    border-radius:12px;
    border:none;
    padding:12px;
    font-size:16px;
    font-weight:bold;
    width:100%;
}

.stButton>button:hover{
    background:#0056b3;
    color:white;
}

/* Selectboxes */
div[data-baseweb="select"]{
    border-radius:10px;
}

/* Sliders */
.stSlider{
    padding-top:10px;
    padding-bottom:10px;
}

/* Metrics */
div[data-testid="stMetric"]{
    background:white;
    border-radius:15px;
    padding:15px;
    box-shadow:0 6px 20px rgba(0,0,0,.12);
}

/* Dataframe */
div[data-testid="stDataFrame"]{
    border-radius:15px;
    overflow:hidden;
}

/* Headings */
h1{
    color:#0E3A59;
    font-weight:700;
}

h2,h3{
    color:#2459FF;
}
</style>
""", unsafe_allow_html=True)


# ---------------- TITLE ---------------- #

st.title("📦 Smart Courier Recommendation Dashboard")

st.write(
    "A Smart recommendation system that predicts the most suitable courier partner based on delivery requirements."
)

st.divider()

# ---------------- SIDEBAR ---------------- #

st.sidebar.header("📋 Delivery Details")

package_type = st.sidebar.selectbox(
    "Package Type",
    label_encoders["package_type"].classes_
)

vehicle_type = st.sidebar.selectbox(
    "Vehicle Type",
    label_encoders["vehicle_type"].classes_
)

delivery_mode = st.sidebar.selectbox(
    "Delivery Mode",
    label_encoders["delivery_mode"].classes_
)

region = st.sidebar.selectbox(
    "Region",
    label_encoders["region"].classes_
)

weather = st.sidebar.selectbox(
    "Weather",
    label_encoders["weather_condition"].classes_
)

distance = st.sidebar.slider(
    "Distance (km)",
    1.0,
    50.0,
    10.0
)

weight = st.sidebar.slider(
    "Package Weight (kg)",
    0.5,
    30.0,
    2.0
)

predict = st.sidebar.button("🚚 Recommend Courier")

if predict:

    # ---------------- Encode Inputs ---------------- #

    package_type_encoded = label_encoders["package_type"].transform([package_type])[0]
    vehicle_type_encoded = label_encoders["vehicle_type"].transform([vehicle_type])[0]
    delivery_mode_encoded = label_encoders["delivery_mode"].transform([delivery_mode])[0]
    region_encoded = label_encoders["region"].transform([region])[0]
    weather_encoded = label_encoders["weather_condition"].transform([weather])[0]

    # ---------------- Feature Dictionary ---------------- #

    encoded_input = {

        "package_type": package_type_encoded,
        "vehicle_type": vehicle_type_encoded,
        "delivery_mode": delivery_mode_encoded,
        "region": region_encoded,
        "weather_condition": weather_encoded,
        "distance_km": distance,
        "package_weight_kg": weight

    }

    # ---------------- Weight Categories ---------------- #

    encoded_input["weight_category_Medium"] = int(2 <= weight < 5)
    encoded_input["weight_category_Heavy"] = int(5 <= weight < 10)
    encoded_input["weight_category_Very Heavy"] = int(10 <= weight < 20)
    encoded_input["weight_category_Bulk"] = int(weight >= 20)

    # ---------------- Distance Categories ---------------- #

    encoded_input["distance_category_Near"] = int(5 <= distance < 10)
    encoded_input["distance_category_Medium"] = int(10 <= distance < 20)
    encoded_input["distance_category_Far"] = int(20 <= distance < 40)
    encoded_input["distance_category_Very Far"] = int(distance >= 40)

    # ---------------- Predict Every Courier ---------------- #

    results = []

    for courier in label_encoders["delivery_partner"].classes_:

        partner = label_encoders["delivery_partner"].transform([courier])[0]

        model_input = encoded_input.copy()

        model_input["delivery_partner"] = partner

        input_df = pd.DataFrame([model_input])

        input_df = input_df[cost_model.feature_names_in_]

        predicted_cost = cost_model.predict(input_df)[0]

        predicted_time = time_model.predict(input_df)[0]

        # Avoid negative display values
        predicted_time = max(predicted_time, 0.01)

        results.append({

            "Courier": courier,
            "Predicted Cost": round(predicted_cost, 2),
            "Predicted Time": round(predicted_time, 2)

        })

    # ---------------- Ranking ---------------- #

    result_df = pd.DataFrame(results)

    result_df["Cost Score"] = (
        result_df["Predicted Cost"].max() -
        result_df["Predicted Cost"]
    ) / (
        result_df["Predicted Cost"].max() -
        result_df["Predicted Cost"].min() +
        1e-6
    )

    result_df["Time Score"] = (
        result_df["Predicted Time"].max() -
        result_df["Predicted Time"]
    ) / (
        result_df["Predicted Time"].max() -
        result_df["Predicted Time"].min() +
        1e-6
    )

    result_df["Performance Score"] = (
        0.5 * result_df["Cost Score"] +
        0.5 * result_df["Time Score"]
    ) * 100

    result_df = result_df.sort_values(
        by="Performance Score",
        ascending=False
    )

    result_df.reset_index(drop=True, inplace=True)

    best = result_df.iloc[0]
    # ============================================================
    # KPI CARDS
    # ============================================================

    st.divider()

    st.subheader("🏆 Best Courier Recommendation")

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        st.metric(
            "🏆 Best Courier",
            best["Courier"].title()
        )

    with c2:
        st.metric(
            "💰 Estimated Cost",
            f"₹{best['Predicted Cost']:.2f}"
        )

    with c3:
        minutes = max(1, int(best["Predicted Time"] * 60))
        st.metric(
            "⏱ Processing Time",
            f"{minutes} min"
        )

    with c4:
        st.metric(
            "🚚 Couriers Compared",
            len(result_df)
        )

    st.divider()

    # ============================================================
    # PREPARE TABLE
    # ============================================================

    display_df = result_df.copy()

    display_df["Processing Time (Minutes)"] = (
        display_df["Predicted Time"] * 60
    ).round().astype(int)

    medals = ["🥇","🥈","🥉","4️⃣","5️⃣","6️⃣","7️⃣","8️⃣","9️⃣"]

    display_df.insert(
        0,
        "Rank",
        medals[:len(display_df)]
    )

    display_df = display_df[
        [
            "Rank",
            "Courier",
            "Predicted Cost",
            "Processing Time (Minutes)"
        ]
    ]

    # ============================================================
    # FIRST ROW
    # ============================================================

    left,right = st.columns(2)

    with left:

        st.subheader("💰 Cost Comparison")

        fig = px.bar(

            display_df,

            x="Courier",

            y="Predicted Cost",

            color="Predicted Cost",

            text="Predicted Cost",

            template="plotly_white"

        )

        fig.update_layout(
            height=420
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    with right:

        st.subheader("⏱ Processing Time")

        fig = px.bar(

            display_df,

            x="Courier",

            y="Processing Time (Minutes)",

            color="Processing Time (Minutes)",

            text="Processing Time (Minutes)",

            template="plotly_white"

        )

        fig.update_layout(
            height=420
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    # ============================================================
    # SECOND ROW
    # ============================================================

    left,right = st.columns([1.2,1])

    with left:

        st.subheader("📊 Cost vs Processing Time")

        fig = px.scatter(

            display_df,

            x="Predicted Cost",

            y="Processing Time (Minutes)",

            color="Courier",

            size="Predicted Cost",

            hover_name="Courier",

            template="plotly_white"

        )

        fig.update_layout(
            height=450
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    with right:

        st.subheader("🏅 Courier Rankings")

        st.dataframe(

            display_df,

            hide_index=True,

            use_container_width=True,

            height=450

        )
    st.divider()

# =====================================================
# MAP + PIE CHART
# =====================================================

    st.divider()

    
    st.subheader("🗺 Delivery Route")

    import streamlit.components.v1 as components

    map_html = """
    <!DOCTYPE html>
    <html>

    <head>

    <link rel="stylesheet"href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css"/>

    <link rel="stylesheet"href="https://unpkg.com/leaflet-routing-machine@latest/dist/leaflet-routing-machine.css"/>

    <style>

    html,body{margin:0;padding:0;}

    #map{width:100%;height:500px;}

    </style>

    </head>

    <body>

    <div id="map"></div>

    <script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>

    <script src="https://unpkg.com/leaflet-routing-machine@latest/dist/leaflet-routing-machine.js"></script>

    <script>

    var map = L.map('map').setView([17.3850,78.4867],11);

    L.tileLayer(
        'https://tile.openstreetmap.org/{z}/{x}/{y}.png',
        {
            maxZoom:19
        }
        ).addTo(map);

    L.Routing.control({

    waypoints:[
            L.latLng(17.3850,78.4867),
            L.latLng(17.5204,78.4052)
        ],

     draggableWaypoints:false,
        addWaypoints:false,
        show:false,

     lineOptions:{
            styles:[
            {
                color:"#007BFF",
                weight:6
            }]
        }

        }).addTo(map);

      var truck = L.marker([17.3850,78.4867]).addTo(map);

      </script>

      </body>

      </html>
      """
    components.html(map_html, height=400)

    st.divider()

    col1, col2 = st.columns(2)

    with col1:

         st.subheader("📦 Project Summary")

         st.success(f"""### Best Courier

         🚚 **{best['Courier'].title()}**

         💰 Estimated Cost: **₹{best['Predicted Cost']:.2f}**

         ⏱ Processing Time: **{int(best['Predicted Time']*60)} Minutes**""")

    with col2:

          st.subheader("📥 Download Report")

          csv = display_df.to_csv(index=False)

    st.download_button(
        "⬇ Download Courier Rankings",
        csv,
        "Courier_Rankings.csv",
        "text/csv"
    )

# =====================================================
# FOOTER
# =====================================================

    st.divider()

    st.markdown("""
    <center>


    Built using <b>Machine Learning | Streamlit | Plotly | Leaflet | Python</b>

    <br><br>

    </center>
    """, unsafe_allow_html=True)
 
