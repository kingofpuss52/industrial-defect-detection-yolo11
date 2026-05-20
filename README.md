# 🏭 Automated Visual Inspection System using YOLO11 & Streamlit

![Web App Dashboard Screenshot](dashboard.png)

An end-to-end, production-ready Computer Vision application designed for automated surface defect detection in industrial steel manufacturing. This project implements the **YOLO11 Nano** architecture to detect, classify, and analyze macro and micro-level surface defects through an intelligent web-based dashboard that automatically tracks training versions.

---

## 🚀 Key Features

* **State-of-the-Art Detection:** Powered by the fine-tuned YOLO11 Nano model, optimized for high-speed edge deployment on manufacturing lines.
* **Smart Version Auto-Detection:** The web app dynamically scans the `Automated Visual Inspection` directory, automatically loading the `best.pt` model from the **latest training run folder** (`yolo11_visual_inspect_v*`) based on creation time. No manual code updates required between experiments.
* **Dynamic Confidence Thresholding:** Real-time adjustable confidence slider via Streamlit to adapt to fluctuating factory floor lighting conditions and minimize false positives.
* **Automated Analytical Dashboard:** Generates a structured Pandas data summary counting defect types by quantity and priority on every uploaded sample.
* **Flexible CLI Data Pipeline:** Upgraded data engineering script using `argparse` to parse Pascal VOC XML annotations, clear zero-value bounding boxes, fix inverted coordinates, and build adaptive `data.yaml` files using relative paths.

---

## 📊 Dataset & Model Evaluation

![Training Results](results.png)

The model was trained and validated on the **NEU Surface Defect Database (NEU-DET)**, which contains hot-rolled steel strip images covering 6 distinct classes: `crazing`, `inclusion`, `patches`, `pitted_surface`, `rolled-in_scale`, and `scratches`.

### Benchmark Metrics (50 Epochs Baseline)

* **Overall Performance:** Overall `mAP@0.5` reached **75.8%**.
* **Macro-Defect Strongholds:** High-contrast defects achieved superior accuracy:
* `patches`: **94.0%**
* `scratches`: **85.7%**
* `pitted_surface`: **83.0%**
* `inclusion`: **82.8%**
* **Micro-Defect Resolution:** Fine textures like `crazing` (50.9%) tend to drop at high confidence metrics. Our integrated
* **Dynamic Threshold Control** resolves this domain gap in production by exposing hidden boundaries at ultra-low limits (`0.03 - 0.05`).
  ![Normalized Confusion Matrix](confusion_matrix_normalized.png)

---

## 📦 Installation & Project Setup

### 1. Project Structure

Ensure your project workspace is organized as follows:

```text
├── Automated Visual Inspection/
│   ├── yolo11_visual_inspect_v1/
│   ├── yolo11_visual_inspect_v12/
│   └── yolo11_visual_inspect_v15/     <-- Web App auto-detects this newest weights folder
│       └── weights/
│           └── best.pt
├── datasets/
│   └── NEU-DET/
├── app.py
└── prepare_dataset.py
```

### 2. Environmental Setup

Install dependencies via terminal:

```bash
pip install ultralytics streamlit opencv-python pandas numpy
```

### 3. Run Flexible Data Conversion (Pascal VOC to YOLO)

* Run automatically using relative paths (if dataset is inside ```datasets/```):
  
  ```bash
  python prepare_dataset.py
  ```

* Run with custom dataset location without altering code:
  
  ```bash
  python prepare_dataset.py --data-dir "your_custom_dataset_path"
  ```

### 4. Run the Web App

Run the web app via terminal:

```bash
streamlit run app.py
```

Open your browser and navigate to a given URL and port (usually ```http://127.0.0.1:8501```). The system banner will display which training run version is actively deployed in real-time.

## 🖥️ UI Control Guide

1. **Drop Zone:** Drag and drop any industrial steel plate image.
2. **Sensitivity Control:** Slide down to ```0.03``` to ```0.05``` for micro-defects, or slide up to ```> 0.25``` for rigid validation of macro-defects.
3. **Analytics:** Read the dynamically rendered **Quality Control Table** below the image to log defect density metrics automatically.
