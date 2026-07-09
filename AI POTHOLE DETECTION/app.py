import streamlit as st
import cv2
import time
import numpy as np
from ultralytics import YOLO
import winsound

# ---------------- UI ----------------
st.title("🚁 AI-Based Real-Time Pothole Detection System")
st.write("Detects potholes and alerts when they are in the path using computer vision.")

start = st.button("▶ Start Detection")
stop = st.button("⏹ Stop")

frame_window = st.image([])
status = st.empty()

# ---------------- MODEL ----------------
model = YOLO("runs/detect/train4/weights/best.pt")

# ---------------- CAMERA ----------------
cap = cv2.VideoCapture(0)

# ---------------- CONTROL ----------------
run = False
if start:
    run = True
if stop:
    run = False

last_beep_time = 0
cooldown = 2

# ---------------- MAIN LOOP ----------------
while run:
    ret, frame = cap.read()
    if not ret:
        status.error("Camera not working")
        break

    # Detection
    results = model(frame, conf=0.25)
    boxes = results[0].boxes
    annotated = results[0].plot()

    frame_width = frame.shape[1]

    pothole_detected = False
    in_path = False

    if boxes is not None and len(boxes) > 0:
        pothole_detected = True

        for box in boxes:
            x1, y1, x2, y2 = box.xyxy[0]
            center_x = (x1 + x2) / 2

            if frame_width * 0.3 < center_x < frame_width * 0.7:
                in_path = True

    # ---------------- STATUS ----------------
    if pothole_detected:
        if in_path:
            status.error("🚨 DANGER: Pothole in Path!")
            if current_time - last_beep_time > cooldown:
                winsound.Beep(1000, 300)  # frequency, duration
                last_beep_time = current_time
        else:
            status.warning("⚠️ Pothole Detected")
    else:
        status.success("✅ Road Clear")

    # ---------------- FPS ----------------
    current_time = time.time()
    fps = 1 / (current_time - last_beep_time + 1e-5)

    cv2.putText(annotated, f"FPS: {int(fps)}", (20, 150),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)

    # ---------------- DISPLAY ----------------
    frame_window.image(annotated, channels="BGR")

# ---------------- CLEANUP ----------------
cap.release()