import re
import sys
from datetime import datetime

import cv2
import easyocr
from ultralytics import YOLO

from src.data_loader import add_observation

VEHICLES = [2, 3, 5, 7]


def recognize(image_path, checkpoint):
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(image_path)
    detector = YOLO("yolov8n.pt")
    reader = easyocr.Reader(["en"])
    found = []
    for box in detector(image, classes=VEHICLES)[0].boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        for _, text, confidence in reader.readtext(image[y1:y2, x1:x2]):
            plate = re.sub(r"[^A-Z0-9-]", "", text.upper())
            if confidence > 0.4 and any(c.isdigit() for c in plate) and len(plate) >= 4:
                add_observation(plate, checkpoint, datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
                found.append((detector.names[int(box.cls)], plate, round(float(confidence), 2)))
    return found


if __name__ == "__main__":
    print(recognize(sys.argv[1], sys.argv[2]))
