import cv2
import time
import winsound
from ultralytics import YOLO

model = YOLO("runs/detect/train4/weights/best.pt")


cap = cv2.VideoCapture("road_video_2.mp4")  

# Beep control
last_beep_time = 0
cooldown = 2  

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame, imgsz=640 , conf=0.10)
    boxes = results[0].boxes

    # Draw boxes
    annotated = results[0].plot()

    frame_width = frame.shape[1]

    if boxes is not None and len(boxes) > 0:
        cv2.putText(annotated, "WARNING: POTHOLE DETECTED!", (30, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)

        for box in boxes:
            x1, y1, x2, y2 = box.xyxy[0]

            center_x = (x1 + x2) / 2

            if frame_width * 0.3 < center_x < frame_width * 0.7:
                cv2.putText(annotated, "DANGER: POTHOLE IN PATH!", (30, 100),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)

                # 🔊 Beep with cooldown
                current_time = time.time()
                if current_time - last_beep_time > cooldown:
                    winsound.Beep(1000, 300) 
                    last_beep_time = current_time

    cv2.imshow("AI Pothole Detection System", annotated)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()