# Upper Arm CGM Point Placement using YOLOv8 Pose

This project uses **YOLOv8 Pose** to learn and predict the optimal **upper-arm point** (around the tricep region) for placing a **Continuous Glucose Monitoring (CGM)** device. The pipeline builds a custom arm dataset from COCO keypoints, converts it to YOLO format, trains a pose model, and exports it for deployment.

---

## 🧠 Project Overview

- Input: Person images with COCO keypoint annotations  
- Goal: Detect the upper-arm region and estimate a **33% point between the shoulder and elbow**, approximating the CGM placement area  
- Output:  
  - Bounding box around the upper arm  
  - Keypoints (shoulder, elbow)  
  - Derived CGM point on the upper arm  

All of this is implemented end-to-end in a single, reproducible Jupyter notebook.

---

## 📓 Notebook Workflow

The notebook:

1. **Loads COCO 2017 keypoints dataset**
   - Uses `person_keypoints_train2017.json` and `person_keypoints_val2017.json`
   - Filters valid persons with enough keypoints and non-crowd annotations

2. **Extracts arm segments**
   - Uses COCO keypoints for:
     - Right shoulder / right elbow  
     - Left shoulder / left elbow  
   - Filters arms based on length / visibility thresholds for cleaner data

3. **Computes CGM point**
   - For each arm, calculates the point at **33% of the line from shoulder to elbow**
   - Constructs an upper-arm bounding box based on these endpoints

4. **Visualizes samples**
   - Shows:
     - Original COCO image  
     - Shoulder–elbow segment  
     - Computed CGM point  
     - Upper-arm bounding box  

5. **Builds a YOLO-format dataset**
   - Creates a custom dataset structure:
     - `images/train`, `images/val`, `images/test`
     - `labels/train`, `labels/val`, `labels/test`
   - Writes annotations in **YOLO keypoint format**
   - Generates a config file `arm.yaml` describing the dataset for Ultralytics YOLO

6. **Packages dataset**
   - Zips the dataset as `arm_dataset.zip` for easy download or reuse

7. **Trains YOLOv8 Pose**
   - Loads a YOLOv8 pose model (e.g. `yolov8*-pose.pt`)
   - Trains on the custom arm dataset using the Ultralytics API:
     - Custom data YAML (`arm.yaml`)
     - Configurable epochs, image size, batch size
   - Stores training runs under `runs/arm_yolov8n_pose` (or similar)

8. **Evaluates model**
   - Validates the trained model on the test split
   - Computes standard YOLO metrics (precision/recall/mAP, etc.)

9. **Exports model**
   - Exports the trained pose model to **TensorFlow Lite FP16** format for deployment on edge devices:
     - e.g. `model.export(format="tflite", half=True, imgsz=416, nms=True)`

---

## 🗂 Repository Contents

Typical repo layout:

```text
.
├── upper-arm-point-placement-using-yolov8.ipynb   # Main notebook
├── README.md                                      # Project documentation
└── web.py                                         #websockets
└──test_client.py                                  # test client
