import cv2
import re
import os
import tempfile
import numpy as np
from ultralytics import YOLO
from paddleocr import PaddleOCR


class NumberPlateReader():

    def __init__(self):
        self.model = YOLO("model/weights/best.pt")
        self.ocr = PaddleOCR(use_angle_cls=False, lang='en')


    async def read_number_plate(self, image):
        nparr = np.frombuffer(image, np.uint8)
        orig = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        if orig is None:
            return None

        results = self.model(orig)

        if results is None:
            return None

        for box in results[0].boxes:
            x_min, y_min, x_max, y_max = map(int, box.xyxy[0].tolist())
            roi = orig[y_min:y_max, x_min:x_max]

            if roi.size == 0:
                continue

            gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
            _, th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

            proc = cv2.cvtColor(th, cv2.COLOR_GRAY2RGB)

            res = self.ocr.ocr(proc)

            if res and len(res) > 0:
                num = res[0]["rec_texts"]
                scores = res[0]["rec_scores"]

                if len(scores) < 2:
                    print(len(scores))
                    if scores[0] > 0.90:
                        num = " ".join(num)
                        number = re.sub(r'[^a-zA-Z0-9]', '', num)
                        return number

        return None