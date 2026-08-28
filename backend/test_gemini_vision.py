import os
import json
import time
import cv2
import numpy as np
from dotenv import load_dotenv
from google import genai
from google.genai import types
from PIL import Image

load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")
client = genai.Client(api_key=api_key)

# Create a test synthetic image with notebook and pen
img = np.zeros((480, 640, 3), dtype=np.uint8)
img[:] = (230, 230, 230)
# Draw notebook
cv2.rectangle(img, (100, 100), (350, 400), (40, 40, 180), -1)
cv2.putText(img, "NOTEBOOK", (120, 250), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
# Draw pen
cv2.rectangle(img, (420, 150), (450, 380), (20, 180, 20), -1)
cv2.putText(img, "PEN", (420, 260), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)

rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
pil_img = Image.fromarray(rgb)

prompt = """You are the visual perception module of ASTRA, an offline experiment-monitoring assistant.
Analyze the supplied camera frame.
This is a real workstation experiment.
Detect only objects that are actually visible in the image.

Priority objects:
1. notebook
2. pen
3. person's hands
4. person
5. phone
6. desk/table

For every detected object return:
- label (lowercase, e.g. 'notebook', 'pen', 'person', 'left_hand', 'right_hand', 'phone', 'desk')
- confidence (float between 0.0 and 1.0)
- box_2d ([ymin, xmin, ymax, xmax] as integers from 0 to 1000)

Return ONLY valid JSON matching this schema:
{
  "objects": [
    {
      "label": "notebook",
      "confidence": 0.95,
      "box_2d": [ymin, xmin, ymax, xmax]
    }
  ]
}
"""

models_to_test = ["gemini-3.6-flash", "gemini-3.7-flash", "gemini-flash-latest", "gemini-3.5-flash", "gemini-2.5-flash-lite"]

for m in models_to_test:
    try:
        t0 = time.time()
        response = client.models.generate_content(
            model=m,
            contents=[pil_img, prompt],
            config=types.GenerateContentConfig(
                response_mime_type="application/json"
            )
        )
        latency_ms = (time.time() - t0) * 1000.0
        print(f"\n[SUCCESS] Model '{m}' ({latency_ms:.1f} ms):")
        print(response.text)
        break
    except Exception as e:
        print(f"[FAIL] Model '{m}': {e}")
