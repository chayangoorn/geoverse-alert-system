# main.py
from fastapi import FastAPI, BackgroundTasks
from contextlib import asynccontextmanager
import numpy as np
import pandas as pd
import requests
import smtplib
from influxdb_client import InfluxDBClient
from email.mime.text import MIMEText
import os
from dotenv import load_dotenv
from process_signal import process_acc_signal, simulate_earthquake_signal
import asyncio
from datetime import datetime, timedelta

load_dotenv()

# ENV vars
INFLUX_URL = os.getenv("INFLUX_URL")
INFLUX_TOKEN = os.getenv("INFLUX_TOKEN")
ORG = os.getenv("INFLUX_ORG")
BUCKET = os.getenv("INFLUX_BUCKET")
LINE_CHANNEL_TOKEN = os.getenv("LINE_CHANNEL_TOKEN")
last_alert_time = {
    "EW": datetime.min,
    "NS": datetime.min
}
ALERT_COOLDOWN_SECONDS = 30

client = InfluxDBClient(url=INFLUX_URL, token=INFLUX_TOKEN, org=ORG)
query_api = client.query_api()

stop_event = asyncio.Event()

def fetch_latest_data(duration_secs=10):
    query = f'''
    from(bucket: "{BUCKET}")
      |> range(start: -{duration_secs}s)
      |> filter(fn: (r) => r["_measurement"] == "Vibration")
      |> filter(fn: (r) => r["building"] == "CE")
      |> filter(fn: (r) => r["floor"] == "FL1")
      |> filter(fn: (r) => r["_field"] == "Value_x" or r["_field"] == "Value_y" or r["_field"] == "Value_z")
      |> pivot(rowKey:["_time"], columnKey: ["_field"], valueColumn: "_value")
      |> keep(columns: ["_time", "Value_x", "Value_y", "Value_z"])
      |> sort(columns: ["_time"])
    '''
    
    df = query_api.query_data_frame(query)
    
    if isinstance(df, pd.DataFrame) and not df.empty:
        return df["Value_x"].dropna().to_numpy(), df["Value_y"].dropna().to_numpy(), df["Value_z"].dropna().to_numpy()
    else:
        return [], [], []
    


def analyze_and_alert_task():
    #x_data, y_data, z_data = fetch_latest_data(10)

    x_data = simulate_earthquake_signal(level_g=0.8)
    y_data = simulate_earthquake_signal(level_g=0.7)

    if len(x_data) >= 600 and len(y_data) >= 600:  # Value_x → EW, Value_y → NS
        classified_ew = process_acc_signal(x_data, 100)
        classified_ns = process_acc_signal(y_data, 100)

        print("\n🟦 EW Peaks:")
        for p in classified_ew:
            print(f"  {p['level']} @ {p['period']:.2f}s = {p['value']:.3f}g")

            if p["ratio"] >= 0.2:
                # ตั้งหัวเรื่องแจ้งเตือนตามระดับ
                if p["ratio"] < 0.4:
                    subject = "🟡 แจ้งเตือนแผ่นดินไหวระดับอ่อน (EW)"
                elif p["ratio"] < 0.75:
                    subject = "🟠 แจ้งเตือนแผ่นดินไหวระดับปานกลาง (EW)"
                elif p["ratio"] < 1.0:
                    subject = "🔴 แจ้งเตือนแผ่นดินไหวระดับรุนแรง (EW)"
                elif p["ratio"] < 1.25:
                    subject = "🚨 เกินค่ามาตรฐาน DPT (EW)"
                else:
                    subject = "💥 แผ่นดินไหวรุนแรงมาก! (EW)"

                body = f"""
    พบสัญญาณในทิศทาง EW ที่มีค่า spectral acceleration = {p['value']:.3f}g
    เทียบกับค่ามาตรฐาน DPT = {p['reference']:.3f}g
    ช่วงคาบเวลา: {p['period']:.2f} วินาที
    ระดับความรุนแรง: {p['level']}
    """

                now = datetime.utcnow()
                if now - last_alert_time["EW"] > timedelta(seconds=ALERT_COOLDOWN_SECONDS):
                    send_email_alert(subject, body)
                    send_line_alert(f"{subject}\n\n{body}")
                    last_alert_time["EW"] = now
                else:
                    print("⏳ ข้ามการแจ้งเตือน EW: ยังอยู่ในช่วง cooldown")

        print("\n🟥 NS Peaks:")
        for p in classified_ns:
            print(f"  {p['level']} @ {p['period']:.2f}s = {p['value']:.3f}g")

            if p["ratio"] >= 0.2:
                if p["ratio"] < 0.4:
                    subject = "🟡 แจ้งเตือนแผ่นดินไหวระดับอ่อน (NS)"
                elif p["ratio"] < 0.75:
                    subject = "🟠 แจ้งเตือนแผ่นดินไหวระดับปานกลาง (NS)"
                elif p["ratio"] < 1.0:
                    subject = "🔴 แจ้งเตือนแผ่นดินไหวระดับรุนแรง (NS)"
                elif p["ratio"] < 1.25:
                    subject = "🚨 เกินค่ามาตรฐาน DPT (NS)"
                else:
                    subject = "💥 แผ่นดินไหวรุนแรงมาก! (NS)"

                body = f"""
    พบสัญญาณในทิศทาง NS ที่มีค่า spectral acceleration = {p['value']:.3f}g
    เทียบกับค่ามาตรฐาน DPT = {p['reference']:.3f}g
    ช่วงคาบเวลา: {p['period']:.2f} วินาที
    ระดับความรุนแรง: {p['level']}
    """

                now = datetime.utcnow()
                if now - last_alert_time["NS"] > timedelta(seconds=ALERT_COOLDOWN_SECONDS):
                    send_email_alert(subject, body)
                    send_line_alert(f"{subject}\n\n{body}")
                    last_alert_time["NS"] = now
                else:
                    print("⏳ ข้ามการแจ้งเตือน NS: ยังอยู่ในช่วง cooldown")

        return (classified_ew, classified_ns)

    else:
        return ([], [])


def send_line_alert(message: str):
    url = "https://api.line.me/v2/bot/message/push"
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {LINE_CHANNEL_TOKEN}"
    }
    payload = {
        "to": "Cc886deb212e3733e6e0a3e50cb4b9c7e", #group test
        #"U4d6df08239f24a799fa6cb833138605c",  #paetong
        "messages": [
            {
                "type": "text",
                "text": message
            }
        ]
    }

    response = requests.post(url, headers=headers, json=payload)
    if response.status_code != 200:
        print(f"❌ LINE Push Failed: {response.status_code} - {response.text}")
    else:
        print("✅ LINE Push Sent")

def send_email_alert(subject, body):
    msg = MIMEText(body)
    msg["Subject"] = subject
    msg["From"] = os.getenv("EMAIL_FROM")
    msg["To"] = os.getenv("EMAIL_TO")

    with smtplib.SMTP(os.getenv("SMTP_HOST"), port=int(os.getenv("SMTP_PORT"))) as server:
        server.starttls()
        server.login(os.getenv("EMAIL_FROM"), os.getenv("EMAIL_PASS"))
        server.send_message(msg)

async def monitor_loop():
    print("🚀 Monitoring task started...")
    while not stop_event.is_set():
        try:
            classified_data = analyze_and_alert_task()
        except Exception as e:
            print(f"⚠️ Error in monitor loop: {e}")
        await asyncio.sleep(1)

    print("🛑 Monitoring task stopped.")

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    print("🚀 Application is starting up...")
    task = asyncio.create_task(monitor_loop())

    yield  # Lifespan active

    # Shutdown
    print("🔻 Application is shutting down...")
    stop_event.set()
    await task  # Wait for the loop to end gracefully


app = FastAPI(lifespan=lifespan)

@app.get("/")
async def read_root():
    return {"message": "Monitoring loop is running"}
