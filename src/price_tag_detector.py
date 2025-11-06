from ultralytics import YOLO
import cv2
import os

# Load the YOLO model
MODEL_PATH = os.path.join("model", "price_tag.pt")
model = YOLO(MODEL_PATH)

# Folder containing test images
TEST_IMAGES_DIR = os.path.join("dataset", "test", "images")

# Folder to save detection results
OUTPUT_DIR = os.path.join("results", "detections")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Loop through all images in the test folder
for filename in os.listdir(TEST_IMAGES_DIR):
    if filename.lower().endswith((".jpg", ".jpeg", ".png")):
        img_path = os.path.join(TEST_IMAGES_DIR, filename)

        # Perform detection (inference)
        results = model.predict(source=img_path, save=False, conf=0.29)

        # Draw bounding boxes on the image
        for r in results:
            annotated_frame = r.plot()  # Image with bounding boxes
            output_path = os.path.join(OUTPUT_DIR, filename)
            cv2.imwrite(output_path, annotated_frame)

print("✅ Detection complete. Results are saved in 'results/detections/' folder.")
