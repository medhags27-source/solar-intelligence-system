

import time
import pvlib
import numpy as np
import pandas as pd
import psycopg2
from datetime import datetime, timedelta
from xgboost import XGBRegressor
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────
# DATABASE CONFIG — same as simulator
# ─────────────────────────────────────────
DB_CONFIG = {
    "host": "localhost",
    "database": "solar_db",
    "user": "postgres",
    "password": "1234",  # ← change this
    "port": 5432
}

# ─────────────────────────────────────────
# LOCATION — Bengaluru coordinates
# ─────────────────────────────────────────
LATITUDE  = 12.9716
LONGITUDE = 77.5946
ALTITUDE  = 920  # meters above sea level

# house max capacity (kW) — 3 panels × 0.5kW each
HOUSE_CAPACITY = 1.5

# ─────────────────────────────────────────
# STEP 1: GET SUN POSITION using pvlib
# tells us where the sun is now and in 20 mins
# ─────────────────────────────────────────
def get_sun_position(minutes_ahead=0):
    target_time = datetime.utcnow() + timedelta(minutes=minutes_ahead)
    times = pd.DatetimeIndex([target_time], tz="UTC")
    location = pvlib.location.Location(LATITUDE, LONGITUDE, altitude=ALTITUDE)
    solar_position = location.get_solarposition(times)
    clearsky = location.get_clearsky(times)

    elevation   = float(solar_position["elevation"].iloc[0])
    azimuth     = float(solar_position["azimuth"].iloc[0])
    ghi         = float(clearsky["ghi"].iloc[0])  # global horizontal irradiance

    return {
        "elevation": round(elevation, 2),
        "azimuth": round(azimuth, 2),
        "ghi": round(ghi, 2),
        "minutes_ahead": minutes_ahead
    }

# ─────────────────────────────────────────
# STEP 2: TRAIN XGBoost MODEL
# trains on historical sensor data from DB
# predicts efficiency % for each panel
# ─────────────────────────────────────────
def train_model(cursor):
    cursor.execute("""
        SELECT 
            sunlight_intensity, temperature, dust_level,
            shadow_coverage_pct, efficiency_pct
        FROM sensor_readings
        ORDER BY recorded_at DESC
        LIMIT 500
    """)
    rows = cursor.fetchall()

    if len(rows) < 10:
        print("  ⚠️  Not enough data to train yet — need at least 10 readings")
        return None, None

    df = pd.DataFrame(rows, columns=[
        "sunlight", "temperature", "dust", "shadow", "efficiency"
    ])

    X = df[["sunlight", "temperature", "dust", "shadow"]]
    y = df["efficiency"]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    model = XGBRegressor(n_estimators=50, max_depth=4, learning_rate=0.1, random_state=42)
    model.fit(X_scaled, y)

    print(f"  🧠 Model trained on {len(rows)} readings")
    return model, scaler

# ─────────────────────────────────────────
# STEP 3: PREDICT FUTURE EFFICIENCY
# uses sun position 20 mins ahead + current conditions
# ─────────────────────────────────────────
def predict_efficiency(model, scaler, reading, future_sun):
    future_sunlight = future_sun["ghi"]
    # low sun elevation = more shadow risk
    shadow_risk = max(0, reading["shadow_coverage_pct"] * (1 + (30 - future_sun["elevation"]) / 100))
    shadow_risk = min(shadow_risk, 100)

    features = np.array([[
        future_sunlight,
        reading["temperature"],
        reading["dust_level"],
        shadow_risk
    ]])
    features_scaled = scaler.transform(features)
    predicted_efficiency = float(model.predict(features_scaled)[0])
    predicted_efficiency = max(0, min(100, predicted_efficiency))

    current_efficiency = reading["efficiency_pct"]
    drop = current_efficiency - predicted_efficiency

    return {
        "predicted_efficiency": round(predicted_efficiency, 2),
        "efficiency_drop": round(drop, 2),
        "shadow_risk": round(shadow_risk, 2),
        "predicted_loss_kw": round((drop / 100) * HOUSE_CAPACITY / 3, 4)
    }

# ─────────────────────────────────────────
# STEP 4: FLAG SURPLUS / DEFICIT per house
# ─────────────────────────────────────────
def get_house_energy_status(cursor):
    cursor.execute("SELECT * FROM house_energy_summary")
    rows = cursor.fetchall()
    colnames = [desc[0] for desc in cursor.description]
    houses = [dict(zip(colnames, row)) for row in rows]
    return houses

# ─────────────────────────────────────────
# STEP 5: DECIDE REDISTRIBUTION
# match surplus houses with deficit houses
# ─────────────────────────────────────────
def decide_redistribution(houses):
    surplus_houses = [h for h in houses if h["energy_status"] == "surplus"]
    deficit_houses = [h for h in houses if h["energy_status"] == "deficit"]
    transfers = []

    for deficit in deficit_houses:
        for surplus in surplus_houses:
            needed  = float(deficit["expected_output_kw"]) - float(deficit["current_output_kw"])
            available = float(surplus["current_output_kw"]) - float(surplus["expected_output_kw"]) * 0.8
            transfer_amt = round(min(needed, available), 4)

            if transfer_amt > 0:
                transfers.append({
                    "source_house_id": surplus["house_id"],
                    "dest_house_id":   deficit["house_id"],
                    "energy_kw":       transfer_amt,
                    "reason": f"Predicted deficit in {deficit['house_name']}"
                })

    return transfers

# ─────────────────────────────────────────
# STEP 6: WRITE FORECASTS TO DATABASE
# ─────────────────────────────────────────
def write_forecasts(cursor, conn, panel_id, forecast_time, prediction, obstruction_type):
    cursor.execute("""
        INSERT INTO shadow_forecasts
        (panel_id, forecast_time, shadow_coverage_pct, predicted_loss_kw, obstruction_type, confidence_score)
        VALUES (%s, %s, %s, %s, %s, %s)
    """, (
        panel_id,
        forecast_time,
        prediction["shadow_risk"],
        prediction["predicted_loss_kw"],
        obstruction_type,
        round(min(1.0, prediction["predicted_efficiency"] / 100), 2)
    ))
    conn.commit()

def write_redistribution(cursor, conn, transfer):
    cursor.execute("""
        INSERT INTO redistribution_log
        (source_house_id, dest_house_id, transfer_time, energy_transferred_kw, trigger_reason, status)
        VALUES (%s, %s, %s, %s, %s, %s)
    """, (
        transfer["source_house_id"],
        transfer["dest_house_id"],
        datetime.now(),
        transfer["energy_kw"],
        transfer["reason"],
        "completed"
    ))
    conn.commit()

# ─────────────────────────────────────────
# MAIN LOOP
# ─────────────────────────────────────────
def run_ml_engine():
    print("🧠 ML Engine Starting...")
    print("📡 Connecting to PostgreSQL...")

    try:
        conn   = psycopg2.connect(**DB_CONFIG)
        cursor = conn.cursor()
        print("✅ Connected!\n")
    except Exception as e:
        print(f"❌ Connection failed: {e}")
        return

    cycle = 0
    while True:
        cycle += 1
        print(f"─── ML Cycle {cycle} | {datetime.now().strftime('%H:%M:%S')} ───")

        # get sun position now and 20 mins ahead
        sun_now    = get_sun_position(minutes_ahead=0)
        sun_future = get_sun_position(minutes_ahead=20)
        print(f"  ☀️  Sun now: elevation {sun_now['elevation']}° | GHI {sun_now['ghi']} W/m²")
        print(f"  🔮 Sun +20min: elevation {sun_future['elevation']}° | GHI {sun_future['ghi']} W/m²")

        # train model on latest data
        model, scaler = train_model(cursor)

        if model is not None:
            # get latest readings for all panels
            cursor.execute("SELECT * FROM latest_panel_readings")
            readings = cursor.fetchall()
            colnames = [desc[0] for desc in cursor.description]
            readings = [dict(zip(colnames, row)) for row in readings]

            forecast_time = datetime.now() + timedelta(minutes=20)

            for reading in readings:
                prediction = predict_efficiency(model, scaler, reading, sun_future)

                # write forecast to DB
                write_forecasts(
                    cursor, conn,
                    reading["panel_id"],
                    forecast_time,
                    prediction,
                    reading["obstruction_type"]
                )

                status = "⚠️  DROP!" if prediction["efficiency_drop"] > 15 else "✅ stable"
                print(f"  Panel {reading['panel_id']:02d} | {reading['house_name']} | "
                      f"predicted efficiency: {prediction['predicted_efficiency']}% | "
                      f"drop: {prediction['efficiency_drop']}% | {status}")

            # check house surplus/deficit
            print("\n  🏘️  House Energy Status:")
            houses = get_house_energy_status(cursor)
            for h in houses:
                emoji = "🟢" if h["energy_status"] == "surplus" else "🔴"
                print(f"  {emoji} {h['house_name']} | output: {h['current_output_kw']} kW | status: {h['energy_status']}")

            # decide and log redistribution
            transfers = decide_redistribution(houses)
            if transfers:
                print("\n  ⚡ Redistribution Decisions:")
                for t in transfers:
                    write_redistribution(cursor, conn, t)
                    src = next(h["house_name"] for h in houses if h["house_id"] == t["source_house_id"])
                    dst = next(h["house_name"] for h in houses if h["house_id"] == t["dest_house_id"])
                    print(f"  → {src} sends {t['energy_kw']} kW to {dst}")
            else:
                print("\n  ✅ No redistribution needed this cycle")

        print()
        time.sleep(5)

# ─────────────────────────────────────────
# RUN
# ─────────────────────────────────────────
if __name__ == "__main__":
    try:
        run_ml_engine()
    except KeyboardInterrupt:
        print("\n🛑 ML Engine stopped.")