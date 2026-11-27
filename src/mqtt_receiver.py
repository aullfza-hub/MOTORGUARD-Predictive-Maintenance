
import paho.mqtt.client as mqtt
import json
import csv
from pathlib import Path
from datetime import datetime

# ==========================================
# 1. MQTT CONFIGURATION
# ==========================================

BROKER = "broker.hivemq.com"
PORT = 1883
TOPIC = "motorguard/esp32/vibration"

PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_DIR / "Data"
CSV_FILE = DATA_DIR / "live_vibration.csv"

DATA_DIR.mkdir(parents=True, exist_ok=True)

HEADERS = [
    "timestamp",
    "acceleration_x",
    "acceleration_y",
    "acceleration_z",
    "vibration_g",
    "condition"
]

# ==========================================
# 2. PREPARE CSV (SAFE HEADER MIGRATION)
# ==========================================

if CSV_FILE.exists() and CSV_FILE.stat().st_size > 0:
    with open(CSV_FILE, "r", newline="") as file:
        reader = csv.DictReader(file)
        old_rows = list(reader)
        old_headers = reader.fieldnames or []

    if old_headers != HEADERS:
        for row in old_rows:
            for header in HEADERS:
                row.setdefault(header, "")

        with open(CSV_FILE, "w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=HEADERS)
            writer.writeheader()
            writer.writerows(old_rows)
else:
    with open(CSV_FILE, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=HEADERS)
        writer.writeheader()

# ==========================================
# 3. MQTT CALLBACKS
# ==========================================

print("MOTORGUARD MQTT DATA LOGGER")
print("CSV File:", CSV_FILE)

def on_connect(client, userdata, flags, reason_code, properties):
    if reason_code == 0:
        print("\nMQTT Broker Connected!")
        print("Subscribed to:", TOPIC)
        client.subscribe(TOPIC)
    else:
        print("MQTT connection failed:", reason_code)


def on_message(client, userdata, msg):
    try:
        data = json.loads(msg.payload.decode())

        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        ax = float(data["ax"])
        ay = float(data["ay"])
        az = float(data["az"])
        vibration = float(data["vibration_g"])
        condition = str(data["condition"])

        row = {
            "timestamp": timestamp,
            "acceleration_x": ax,
            "acceleration_y": ay,
            "acceleration_z": az,
            "vibration_g": vibration,
            "condition": condition
        }

        with open(CSV_FILE, "a", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=HEADERS)
            writer.writerow(row)

        print("\n===== MOTORGUARD SENSOR DATA =====")
        print("Time:", timestamp)
        print("Acceleration X:", ax, "m/s²")
        print("Acceleration Y:", ay, "m/s²")
        print("Acceleration Z:", az, "m/s²")
        print("Synthetic Vibration:", vibration, "g")
        print("Condition:", condition)
        print("Status: Saved to CSV")
        print("=================================")

    except (json.JSONDecodeError, KeyError, ValueError) as error:
        print("Invalid sensor message:", error)


# ==========================================
# 4. START MQTT CLIENT
# ==========================================

client = mqtt.Client(
    mqtt.CallbackAPIVersion.VERSION2,
    client_id="MOTORGUARD_Python_Receiver"
)

client.on_connect = on_connect
client.on_message = on_message

print("\nConnecting to MQTT Broker...")

client.connect(BROKER, PORT, 60)
client.loop_forever()