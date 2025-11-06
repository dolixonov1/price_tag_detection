from ultralytics import YOLO
import os

# Base directory
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Paths for the model, dataset, and evaluation results
MODEL_PATH = os.path.join(BASE_DIR, "model", "price_tag.pt")
DATA_PATH = os.path.join(BASE_DIR, "dataset", "data.yaml")
EVAL_SAVE_DIR = os.path.join(BASE_DIR, "results", "evaluation")

# Create the evaluation folder if it doesn't exist
os.makedirs(EVAL_SAVE_DIR, exist_ok=True)

# Load the YOLO model
model = YOLO(MODEL_PATH)

# Perform evaluation on the test dataset
metrics = model.val(
    data=DATA_PATH,
    split="test",
    project=EVAL_SAVE_DIR,  # Save results in this folder only
    name="",                # Do not create additional subfolder
    save_json=True          # Save metrics in JSON format
)

# Print final results
print(" Evaluation complete! Results are saved in 'results/evaluation' folder.")
print(metrics)
