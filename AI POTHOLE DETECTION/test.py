import cv2
from ultralytics import YOLO

model = YOLO("runs/detect/train4/weights/best.pt")

results = model("test.jpg", show=True)


img = results[0].plot()

cv2.imshow("Result", img)
cv2.waitKey(0)  
cv2.destroyAllWindows()