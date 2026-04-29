"""
SENSOR SIMULATOR — Suma's Part
Generates fake real-time solar panel data every 5 seconds
and inserts it into PostgreSQL database.

Team: Solar Predictive Intelligence System
"""

import time
import random
import psycopg2
from datetime import datetime
import math

# ─────────────────────────────────────────
# DATABASE CONFIG — change these to match your PostgreSQL setup
# ─────────────────────────────────────────
DB_CONFIG = {
    "host": "localhost",
    "database": "solar_db",       # your database name
    "user": "postgres",           # your postgres username
    "password": "1234",  # your postgres password
    "port": 5432
}

# ─────────────────────────────────────────
# 12 PANELS — spread across 4 houses (3 panels each)
# ─────────────────────────────────────────
PANELS = [
    {"panel_id": 1,  "house_id": 1, "house_name": "House A", "orientation": "south"},
    {"panel_id": 2,  "house_id": 1, "house_name": "House A", "orientation": "south"},
    {"panel_id": 3,  "house_id": 1, "house_name": "House A", "orientation": "east"},
    {"panel_id": 4,  "house_id": 2, "house_name": "House B", "orientation": "south"},
    {"panel_id": 5,  "house_id": 2, "house_name": "House B", "orientation": "south"},
    {"panel_id": 6,  "house_id": 2, "house_name": "House B", "orientation": "west"},
    {"panel_id": 7,  "house_id": 3, "house_name": "House C", "orientation": "south"},
    {"panel_id": 8,  "house_id": 3, "house_name": "House C", "orientation": "east"},
    {"panel_id": 9,  "house_id": 3, "house_name": "House C", "orientation": "south"},
    {"panel_id": 10, "house_id": 4, "house_name": "House D", "orientation": "south"},
    {"panel_id": 11, "house_id": 4, "house_name": "House D", "orientation": "west"},
    {"panel_id": 12, "house_id": 4, "house_name": "House D", "orientation": "south"},
]

# ─────────────────────────────────────────
# HELPER: simulate sun intensity based on time of day
# peaks at noon, low at morning/evening
# ─────────────────────────────────────────
def get_sun_intensity():
    hour = datetime.now().hour
    # bell curve peaking at 12pm
    intensity = max(0, 1000 * math.sin(math.pi * (hour - 6) / 12))
    noise = random.uniform(-50, 50)
    return round(max(0, intensity + noise), 2)

# ─────────────────────────────────────────
# HELPER: simulate shadow events randomly
# some panels randomly get hit by shadows
# ─────────────────────────────────────────
def get_shadow_coverage(panel_id):
    # panels 3, 6, 9 are more shadow-prone (near trees/buildings)
    shadow_prone = [3, 6, 9]
    if panel_id in shadow_prone:
        # 40% chance of shadow event
        if random.random() < 0.4:
            return round(random.uniform(30, 80), 2)  # 30-80% shadow
    # all panels have small chance of shadow
    if random.random() < 0.15:
        return round(random.uniform(10, 40), 2)
    return round(random.uniform(0, 10), 2)  # minimal shadow

# ─────────────────────────────────────────
# HELPER: calculate energy output
# based on sunlight, shadow, dust, temperature
# ─────────────────────────────────────────
def calculate_output(sunlight, shadow_pct, dust_pct, temp):
    max_output = 0.5  # each panel max 0.5 kW (500W)
    
    # losses
    shadow_loss = shadow_pct / 100
    dust_loss = dust_pct / 200        # dust halves its % as loss factor
    temp_loss = max(0, (temp - 25) * 0.004)  # panels lose 0.4% per °C above 25
    sun_factor = sunlight / 1000
    
    output = max_output * sun_factor * (1 - shadow_loss) * (1 - dust_loss) * (1 - temp_loss)
    noise = random.uniform(-0.02, 0.02)
    return round(max(0, output + noise), 4)

# ─────────────────────────────────────────
# HELPER: determine obstruction type
# ─────────────────────────────────────────
def get_obstruction_type(shadow_pct):
    if shadow_pct < 10:
        return "none"
    elif shadow_pct < 30:
        return "time_of_day"
    elif shadow_pct < 60:
        return "tree"
    else:
        return "building"

# ─────────────────────────────────────────
# MAIN: connect to DB and insert data every 5 seconds
# ─────────────────────────────────────────
def simulate():
    print("🌞 Solar Sensor Simulator Starting...")
    print("📡 Connecting to PostgreSQL...")
    
    try:
        conn = psycopg2.connect(**DB_CONFIG)
        cursor = conn.cursor()
        print("✅ Connected to database!\n")
    except Exception as e:
        print(f"❌ Database connection failed: {e}")
        print("Make sure PostgreSQL is running and DB_CONFIG is correct!")
        return

    print("📊 Sending data every 5 seconds... (Press Ctrl+C to stop)\n")
    
    cycle = 0
    while True:
        cycle += 1
        timestamp = datetime.now()
        print(f"─── Cycle {cycle} | {timestamp.strftime('%H:%M:%S')} ───")
        
        for panel in PANELS:
            # generate realistic sensor values
            sunlight     = get_sun_intensity()
            temperature  = round(random.uniform(28, 45), 2)   # °C
            dust_level   = round(random.uniform(0, 25), 2)    # %
            shadow_pct   = get_shadow_coverage(panel["panel_id"])
            energy_out   = calculate_output(sunlight, shadow_pct, dust_level, temperature)
            expected_out = calculate_output(sunlight, 0, 0, 25)  # ideal conditions
            efficiency   = round((energy_out / expected_out * 100) if expected_out > 0 else 0, 2)
            obstruction  = get_obstruction_type(shadow_pct)

            # insert into sensor_readings table
            try:
                cursor.execute("""
                    INSERT INTO sensor_readings 
                    (panel_id, house_id, recorded_at, sunlight_intensity, 
                     temperature, dust_level, shadow_coverage_pct, 
                     actual_output_kw, expected_output_kw, efficiency_pct, obstruction_type)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                """, (
                    panel["panel_id"],
                    panel["house_id"],
                    timestamp,
                    sunlight,
                    temperature,
                    dust_level,
                    shadow_pct,
                    energy_out,
                    expected_out,
                    efficiency,
                    obstruction
                ))
                
                print(f"  Panel {panel['panel_id']:02d} | {panel['house_name']} | "
                      f"☀️ {sunlight:6.1f} W/m² | "
                      f"🌡️ {temperature}°C | "
                      f"🌫️ shadow {shadow_pct}% | "
                      f"⚡ {energy_out:.4f} kW | "
                      f"📈 {efficiency}% efficiency")
                      
            except Exception as e:
                print(f"  ❌ Error inserting Panel {panel['panel_id']}: {e}")
                conn.rollback()
                continue

        conn.commit()
        print(f"✅ All 12 panels recorded\n")
        time.sleep(5)

# ─────────────────────────────────────────
# RUN
# ─────────────────────────────────────────
if __name__ == "__main__":
    try:
        simulate()
    except KeyboardInterrupt:
        print("\n🛑 Simulator stopped.")