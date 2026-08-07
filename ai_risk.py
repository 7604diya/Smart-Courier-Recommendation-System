import os
from groq import Groq

client = Groq(
    api_key=os.getenv("GROQ_API_KEY")
)
def generate_risk_analysis(courier, cost, processing_time,
                           package_type, weight,
                           distance, weather, vehicle):

    prompt = f"""
You are an AI logistics expert.

Analyze this shipment.

Courier: {courier}
Predicted Cost: ₹{cost}
Predicted Processing Time: {processing_time} hours
Package Type: {package_type}
Weight: {weight} kg
Distance: {distance} km
Weather: {weather}
Vehicle: {vehicle}

Return ONLY HTML.

Use this format exactly:

<div class="risk-level">
<h4>🛡 Overall Risk</h4>
<p>...</p>
</div>

<div class="risk-box">
<h4>⚠ Potential Risks</h4>
<ul>
<li>...</li>
<li>...</li>
</ul>
</div>

<div class="recommend-box">
<h4>✅ Recommendations</h4>
<ul>
<li>...</li>
<li>...</li>
</ul>
</div>

<div class="cost-box">
<h4>💰 Cost Optimization</h4>
<ul>
<li>...</li>
</ul>
</div>

Return only HTML.
"""
    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ],
        temperature=0.5,
        max_tokens=300
    )

    return response.choices[0].message.content

