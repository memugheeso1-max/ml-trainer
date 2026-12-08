from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

_SYMPTOM_COLUMNS = [
    "fever",
    "high_fever",
    "chills",
    "cough",
    "dry_cough",
    "sore_throat",
    "runny_nose",
    "sneezing",
    "body_aches",
    "fatigue",
    "headache",
    "throbbing_headache",
    "light_sensitivity",
    "nausea",
    "vomiting",
    "diarrhea",
    "abdominal_pain",
    "shortness_of_breath",
    "wheezing",
    "chest_tightness",
    "loss_of_taste_or_smell",
    "sinus_pressure",
    "watery_eyes",
    "itchy_eyes",
    "skin_rash",
    "itchy_skin",
    "painful_urination",
    "frequent_urination",
    "heartburn",
    "ear_pain",
    "eye_redness",
    "joint_pain",
    "dizziness",
]

# Disease -> (core symptoms ~90%, secondary symptoms ~45%)
_DISEASE_PROFILES: dict[str, tuple[list[str], list[str]]] = {
    "Common Cold": (["runny_nose", "sneezing", "sore_throat", "cough"], ["fatigue", "headache", "fever"]),
    "Influenza (Flu)": (["high_fever", "fever", "body_aches", "fatigue", "chills"], ["cough", "headache", "sore_throat"]),
    "COVID-19": (["fever", "dry_cough", "fatigue", "loss_of_taste_or_smell"], ["shortness_of_breath", "body_aches", "sore_throat", "headache"]),
    "Seasonal Allergies": (["sneezing", "runny_nose", "itchy_eyes", "watery_eyes"], ["itchy_skin", "sinus_pressure", "fatigue"]),
    "Strep Throat": (["sore_throat", "fever", "high_fever"], ["headache", "chills", "body_aches", "nausea"]),
    "Acute Bronchitis": (["cough", "chest_tightness", "fatigue"], ["shortness_of_breath", "wheezing", "fever", "sore_throat"]),
    "Pneumonia": (["high_fever", "fever", "cough", "shortness_of_breath", "chest_tightness"], ["chills", "fatigue", "body_aches"]),
    "Asthma Flare-up": (["wheezing", "shortness_of_breath", "chest_tightness", "dry_cough"], ["fatigue"]),
    "Migraine": (["throbbing_headache", "headache", "light_sensitivity", "nausea"], ["dizziness", "vomiting", "fatigue"]),
    "Tension Headache": (["headache", "fatigue"], ["dizziness", "sinus_pressure"]),
    "Sinusitis": (["sinus_pressure", "headache", "runny_nose"], ["fever", "fatigue", "cough", "sore_throat"]),
    "Gastroenteritis": (["nausea", "vomiting", "diarrhea", "abdominal_pain"], ["fever", "fatigue", "chills"]),
    "Food Poisoning": (["nausea", "vomiting", "diarrhea", "abdominal_pain"], ["dizziness", "fever"]),
    "Acid Reflux (GERD)": (["heartburn", "chest_tightness", "nausea"], ["dry_cough", "sore_throat", "abdominal_pain"]),
    "Urinary Tract Infection": (["painful_urination", "frequent_urination", "abdominal_pain"], ["fever", "chills", "fatigue"]),
    "Dehydration": (["dizziness", "fatigue", "headache"], ["nausea", "dry_cough"]),
    "Dengue Fever": (["high_fever", "fever", "joint_pain", "body_aches", "headache"], ["skin_rash", "nausea", "fatigue"]),
    "Eczema / Dermatitis": (["skin_rash", "itchy_skin"], ["eye_redness"]),
    "Conjunctivitis (Pink Eye)": (["eye_redness", "itchy_eyes", "watery_eyes"], ["runny_nose", "sneezing"]),
    "Ear Infection": (["ear_pain", "fever"], ["headache", "dizziness", "sore_throat"]),
}

SAMPLE_CATALOG: list[dict[str, Any]] = [
    {
        "id": "symptom_analyzer",
        "name": "Symptom Analyzer (Disease Prediction)",
        "category": "Healthcare (Educational)",
        "description": "320 patient symptom profiles across 20 common conditions with 33 symptom indicators.",
        "recommended_target": "Disease",
        "icon": ":material/medical_services:",
        "keywords": ["symptom", "disease", "diagnosis", "health", "medical", "illness", "sick", "doctor", "condition"],
    },
    {
        "id": "student_performance",
        "name": "Student Performance",
        "category": "Education",
        "description": "48 student records with study hours, attendance, previous marks, final score, and pass/fail result.",
        "recommended_target": "Result",
        "icon": ":material/school:",
        "keywords": ["student", "study", "exam", "grade", "pass", "fail", "top", "marks", "score", "gpa"],
    },
    {
        "id": "house_prices",
        "name": "House Prices",
        "category": "Real Estate",
        "description": "150 property listings with square footage, bedrooms, age, neighborhood tier, and sale price.",
        "recommended_target": "Price_USD",
        "icon": ":material/home:",
        "keywords": ["house", "home", "real estate", "property", "rent", "price", "housing", "apartment"],
    },
    {
        "id": "customer_churn",
        "name": "Customer Churn",
        "category": "Business",
        "description": "160 subscription accounts with tenure, monthly charges, contract type, support tickets, and churn.",
        "recommended_target": "Churn",
        "icon": ":material/person_off:",
        "keywords": ["churn", "customer", "cancel", "subscription", "retention", "telecom", "user"],
    },
    {
        "id": "weather_rain",
        "name": "Weather & Rain Forecast",
        "category": "Weather",
        "description": "160 daily weather observations with temperature, humidity, pressure, wind, and next-day rain.",
        "recommended_target": "Rain_Tomorrow",
        "icon": ":material/weather_mix:",
        "keywords": ["weather", "rain", "temperature", "climate", "forecast", "humidity", "storm"],
    },
    {
        "id": "gold_market",
        "name": "Gold Market Trend",
        "category": "Finance",
        "description": "180 trading days of gold price indicators (Open, Close, MA_7, MA_30, Volatility) and next-day trend.",
        "recommended_target": "Next_Day_Trend",
        "icon": ":material/candlestick_chart:",
        "keywords": ["gold", "stock", "market", "price", "crash", "crypto", "bitcoin", "finance", "trading"],
    },
]


def get_sample_catalog() -> list[dict[str, Any]]:
    return list(SAMPLE_CATALOG)


def match_sample_for_prompt(prompt: str) -> str | None:
    if not prompt:
        return None
    text = prompt.casefold()
    best_id: str | None = None
    best_hits = 0
    for item in SAMPLE_CATALOG:
        hits = sum(1 for kw in item["keywords"] if kw in text)
        if hits > best_hits:
            best_hits = hits
            best_id = item["id"]
    return best_id


def _build_symptom_dataset() -> pd.DataFrame:
    rng = np.random.default_rng(42)
    rows: list[dict[str, Any]] = []
    for disease, (core, secondary) in _DISEASE_PROFILES.items():
        for _ in range(16):
            row = {sym: 0 for sym in _SYMPTOM_COLUMNS}
            for sym in core:
                row[sym] = int(rng.random() < 0.90)
            for sym in secondary:
                row[sym] = int(rng.random() < 0.45)
            # Ensure at least 2 core symptoms are active so profiles remain recognizable
            if sum(row[s] for s in core) == 0:
                row[core[0]] = 1
            # Occasional background noise symptom
            for sym in _SYMPTOM_COLUMNS:
                if sym not in core and sym not in secondary and rng.random() < 0.025:
                    row[sym] = 1
            row["Disease"] = disease
            rows.append(row)
    df = pd.DataFrame(rows)
    return df.sample(frac=1.0, random_state=42).reset_index(drop=True)


def _build_student_dataset() -> pd.DataFrame:
    rng = np.random.default_rng(101)
    study = np.round(rng.uniform(0.5, 10.0, 48), 1)
    attendance = np.round(np.clip(45 + study * 5.2 + rng.normal(0, 7, 48), 35, 100), 0).astype(int)
    prev_marks = np.round(np.clip(28 + study * 6.5 + rng.normal(0, 8, 48), 20, 99), 0).astype(int)
    assignments = np.clip(np.round(2 + study * 0.8 + rng.normal(0, 1.2, 48)), 0, 10).astype(int)
    sleep = np.round(rng.uniform(4.5, 8.5, 48), 1)
    final_score = np.round(
        np.clip(0.35 * prev_marks + 0.35 * attendance + 2.5 * study + 1.5 * assignments + rng.normal(0, 4, 48), 15, 100),
        1,
    )
    result = np.where(final_score >= 60, "Pass", "Fail")
    return pd.DataFrame({
        "Study_Hours": study,
        "Attendance_Pct": attendance,
        "Previous_Marks": prev_marks,
        "Assignments_Completed": assignments,
        "Sleep_Hours": sleep,
        "Final_Score": final_score,
        "Result": result,
    })


def _build_house_dataset() -> pd.DataFrame:
    rng = np.random.default_rng(202)
    n = 150
    area = rng.integers(650, 4200, n)
    bedrooms = np.clip(np.round(area / 750 + rng.normal(0, 0.5, n)), 1, 6).astype(int)
    bathrooms = np.clip(np.round(bedrooms * 0.75 + rng.normal(0, 0.4, n)), 1, 5).astype(int)
    age = rng.integers(0, 60, n)
    distance = np.round(rng.uniform(1.0, 35.0, n), 1)
    tier = rng.choice(["Budget", "Mid", "Prime"], size=n, p=[0.35, 0.45, 0.20])
    garage = rng.choice(["Yes", "No"], size=n, p=[0.65, 0.35])
    tier_mult = np.where(tier == "Prime", 1.45, np.where(tier == "Mid", 1.12, 0.85))
    garage_bonus = np.where(garage == "Yes", 18000, 0)
    price = np.round(
        (area * 165 * tier_mult + bedrooms * 12000 + bathrooms * 9500 - age * 1100 - distance * 2200 + garage_bonus + rng.normal(0, 15000, n)),
        -2,
    ).clip(65000, None)
    return pd.DataFrame({
        "Area_SqFt": area,
        "Bedrooms": bedrooms,
        "Bathrooms": bathrooms,
        "House_Age": age,
        "Distance_Km": distance,
        "Neighborhood_Tier": tier,
        "Has_Garage": garage,
        "Price_USD": price.astype(int),
    })


def _build_churn_dataset() -> pd.DataFrame:
    rng = np.random.default_rng(303)
    n = 160
    tenure = rng.integers(1, 72, n)
    monthly = np.round(rng.uniform(20, 120, n), 2)
    contract = rng.choice(["Month-to-month", "One year", "Two year"], size=n, p=[0.55, 0.25, 0.20])
    tickets = rng.integers(0, 8, n)
    autopay = rng.choice(["Yes", "No"], size=n, p=[0.55, 0.45])
    internet = rng.choice(["Fiber", "DSL", "None"], size=n, p=[0.5, 0.35, 0.15])
    risk = (
        (contract == "Month-to-month").astype(float) * 1.4
        + (tenure < 12).astype(float) * 1.1
        + (tickets >= 4).astype(float) * 1.3
        + (monthly > 85).astype(float) * 0.7
        + (autopay == "No").astype(float) * 0.5
        + rng.normal(0, 0.65, n)
    )
    churn = np.where(risk > 2.2, "Yes", "No")
    return pd.DataFrame({
        "Tenure_Months": tenure,
        "Monthly_Charges": monthly,
        "Contract_Type": contract,
        "Support_Tickets": tickets,
        "Auto_Pay": autopay,
        "Internet_Service": internet,
        "Churn": churn,
    })


def _build_weather_dataset() -> pd.DataFrame:
    rng = np.random.default_rng(404)
    n = 160
    min_temp = np.round(rng.uniform(5, 26, n), 1)
    max_temp = np.round(min_temp + rng.uniform(4, 15, n), 1)
    humidity = np.round(rng.uniform(30, 98, n), 0).astype(int)
    pressure = np.round(rng.uniform(992, 1028, n), 1)
    wind = np.round(rng.uniform(4, 48, n), 1)
    clouds = np.round(np.clip(humidity * 0.85 + rng.normal(0, 14, n), 0, 100), 0).astype(int)
    score = (humidity - 65) * 0.05 + (1012 - pressure) * 0.14 + (clouds - 55) * 0.03 + rng.normal(0, 0.6, n)
    rain = np.where(score > 0.6, "Yes", "No")
    return pd.DataFrame({
        "Min_Temp_C": min_temp,
        "Max_Temp_C": max_temp,
        "Humidity_Pct": humidity,
        "Pressure_hPa": pressure,
        "Wind_Speed_Kmh": wind,
        "Cloud_Cover_Pct": clouds,
        "Rain_Tomorrow": rain,
    })


def _build_gold_dataset() -> pd.DataFrame:
    rng = np.random.default_rng(505)
    n = 210
    returns = rng.normal(0.0005, 0.011, n)
    close = 2150.0 * np.exp(np.cumsum(returns))
    df = pd.DataFrame({"Close": close})
    df["Prev_Close"] = df["Close"].shift(1)
    df["Open"] = np.round(df["Prev_Close"] * (1 + rng.normal(0, 0.002, n)), 2)
    df["High"] = np.round(np.maximum(df["Open"], df["Close"]) * (1 + rng.uniform(0.001, 0.009, n)), 2)
    df["Low"] = np.round(np.minimum(df["Open"], df["Close"]) * (1 - rng.uniform(0.001, 0.009, n)), 2)
    df["Close"] = np.round(df["Close"], 2)
    df["Volume"] = rng.integers(90000, 320000, n)
    df["Return_1d_Pct"] = np.round(df["Close"].pct_change() * 100, 3)
    df["MA_7"] = np.round(df["Close"].rolling(7).mean(), 2)
    df["MA_30"] = np.round(df["Close"].rolling(30).mean(), 2)
    df["Volatility_7d"] = np.round(df["Return_1d_Pct"].rolling(7).std(), 3)
    df["Next_Day_Close"] = df["Close"].shift(-1)
    df["Next_Day_Trend"] = np.where(df["Next_Day_Close"] >= df["Close"], "Up", "Down")
    df = df.dropna().reset_index(drop=True)
    return df[[
        "Prev_Close", "Open", "High", "Low", "Close", "Volume",
        "Return_1d_Pct", "MA_7", "MA_30", "Volatility_7d",
        "Next_Day_Close", "Next_Day_Trend",
    ]]


def load_sample_dataset(sample_id: str) -> tuple[pd.DataFrame, dict[str, Any]]:
    builders = {
        "symptom_analyzer": _build_symptom_dataset,
        "student_performance": _build_student_dataset,
        "house_prices": _build_house_dataset,
        "customer_churn": _build_churn_dataset,
        "weather_rain": _build_weather_dataset,
        "gold_market": _build_gold_dataset,
    }
    if sample_id not in builders:
        sample_id = "student_performance"
    meta = next((item for item in SAMPLE_CATALOG if item["id"] == sample_id), SAMPLE_CATALOG[1])
    return builders[sample_id](), dict(meta)
