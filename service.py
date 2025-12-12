import cv2
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from ultralytics import YOLO
from transformers import TrOCRProcessor, VisionEncoderDecoderModel
import re
import torch

class NumberPlateReader():

    def __init__(self):
        self.model = YOLO("best.pt")

        self.processor = TrOCRProcessor.from_pretrained("microsoft/trocr-base-printed")
        self.ocr_model = VisionEncoderDecoderModel.from_pretrained("microsoft/trocr-base-printed")


        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.ocr_model.to(self.device)


    async def clean_text(self, text):
        if not text:
            return None
        text = text.upper()
        text = re.sub(r"[^A-Z0-9]", "", text)
        return text if text else None

    async def run_trocr(self, image_np):
        pil_img = Image.fromarray(image_np)

        pixel_values = self.processor(
            pil_img, return_tensors="pt"
        ).pixel_values.to(self.device)

        generated_ids = self.ocr_model.generate(
            pixel_values,
            num_beams=2,
            max_length=12,
            early_stopping=True
        )

        text = self.processor.batch_decode(
            generated_ids, skip_special_tokens=True
        )[0]

        return await self.clean_text(text)

    async def recognize_plate(self, img):
        if isinstance(img, Image.Image):
            img = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)

        if not isinstance(img, np.ndarray):
            return None

        results = self.model(img)[0]
        detections = results.boxes

        plate_boxes = [b for b in detections if int(b.cls[0]) == 0]
        number_boxes = [b for b in detections if int(b.cls[0]) == 1]

        if len(plate_boxes) == 0:
            return None

        if len(plate_boxes) > 1:
            return None

        if len(number_boxes) == 0:
            return None

        number_boxes_sorted = sorted(
            number_boxes,
            key=lambda b: (b.xyxy[0][1], b.xyxy[0][0])
        )

        cropped_segments = []
        for b in number_boxes_sorted:
            x1, y1, x2, y2 = map(int, b.xyxy[0].tolist())
            crop = img[y1:y2, x1:x2]
            crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            cropped_segments.append(crop)

        max_h = max(seg.shape[0] for seg in cropped_segments)

        normalized_segments = []
        for seg in cropped_segments:
            h, w = seg.shape[:2]
            scale = max_h / h
            resized = cv2.resize(seg, (int(w * scale), max_h))
            normalized_segments.append(resized)

        final_concat = np.hstack(normalized_segments)

        plate_number = await self.run_trocr(final_concat)

        return plate_number
