# Bullet Hole Detection and Ballistics Analysis System (Marksman)

---

## 1. Abstract and Introduction

### Abstract
**Marksman** is an automated computer vision and ballistics analysis platform developed for detecting 4.5 mm airgun pellet impacts on paper targets, computing deterministic geometric grouping metrics, and generating visual diagnostics and downloadable audit reports. Traditional manual target evaluation relies on physical calipers or scoring gauges, which is time-consuming, susceptible to parallax and human measurement error, and lacks structured digital record-keeping. To address these limitations, this project integrates a custom-trained **YOLOv8s** (You Only Look Once, version 8 Small) object detection model with a modular geometric analysis engine (`backend/analysis/target_engine.py`), an interactive **Streamlit** web dashboard (`frontend/app.py`), and an automated multi-page PDF report generator (`backend/analysis/report_generator.py`).

The detector is trained on a validated dataset of 518 annotated paper target images (414 training images and 104 validation images) for a single object class (`bullet_hole`, class ID `0`) at an input resolution of `640 × 640` pixels. Over 100 training epochs with Automatic Mixed Precision (AMP) and target-specific data augmentation, the model achieved a peak validation **mAP@50 of 0.71971** and **mAP@50-95 of 0.49671** at epoch 87 (with **Precision = 0.6231** and **Recall = 0.70705**), and concluded epoch 100 with **mAP@50 = 0.71315**, **mAP@50-95 = 0.49422**, **Precision = 0.69106**, and **Recall = 0.647**. Following detection, the analysis engine computes impact offsets ($\Delta X, \Delta Y$), radial distances, Mean Impact Point (MIP), Radial RMS ($D_{\text{RMS}}$), Group RMS Spread ($S_{\text{RMS}}$), and Maximum Pairwise Spread ($E_{\text{spread}}$) relative to a user-calibrated target center.

### Keywords
*Bullet Hole Detection, YOLOv8s, Computer Vision, Object Detection, Airgun Ballistics, Mean Impact Point (MIP), Radial RMS, Group Dispersion, Streamlit, Deep Learning.*

### Introduction
In recreational, training, and competitive airgun shooting, shooters fire multiple 4.5 mm pellets into standardized paper targets to evaluate shot grouping tightness and calibrate sight zeroing (windage and elevation). Quantitative assessment of these groupings requires accurate localization of each pellet hole and mathematical summarization of spatial dispersion. Manual measurement with calipers or optical gauges is slow and difficult to archive consistently across sessions.

The **Marksman** system automates this workflow end-to-end. A user uploads a photograph of a paper target through the Streamlit interface (or evaluates a known synthetic scenario in the Synthetic Demo Gallery), calibrates the physical bullseye center $(C_x, C_y)$, and runs YOLOv8s inference. Detected bounding boxes are converted into center coordinates, passed to the framework-agnostic ballistics engine, and rendered into annotated target diagrams, polar distribution charts, Cartesian offset plots, CSV exports, and a two-page PDF audit report.

### Problem Statement
Manual analysis of paper airgun targets suffers from three primary challenges:
1. **Measurement Subjectivity and Parallax:** Visual estimation or manual caliper placement introduces operator-dependent error.
2. **Coupled Centering Assumptions:** Naive automated tools often assume the optical center of a photograph coincides with the physical bullseye, distorting radial accuracy metrics when targets are photographed off-center.
3. **Lack of Structured Deliverables:** Manual scoring rarely produces standardized coordinate logs, dispersion statistics, or archival reports.

Marksman solves these challenges by combining deep-learning-based pellet hole localization with explicit target-center calibration and deterministic geometric analytics.

### Key Features
- **Dual Operational Modes:** Supports both **Live AI Analysis** (YOLOv8s inference on uploaded target photographs) and a **Synthetic Demo Gallery** (mathematically exact ground-truth coordinates for baseline verification).
- **Modular Target Analysis Engine (`backend/analysis/target_engine.py`):** Computes per-impact offsets, radial distances, MIP, $D_{\text{RMS}}$, $S_{\text{RMS}}$, and Extreme Spread ($E_{\text{spread}}$) independently of the UI.
- **Target Center Calibration:** Decouples optical image centers from physical bullseye coordinates via preset defaults or bounded pixel inputs $(X, Y)$.
- **Visual Diagnostics Dashboard (`backend/analysis/visualizer.py`):** Renders numbered impact overlays, bullseye crosshairs, MIP diamond markers, dispersion circles, polar plots, and Cartesian offset charts.
- **Automated Export Deliverables:** One-click downloads for per-impact CSV, summary metrics CSV, and a two-page PDF audit report (`backend/analysis/report_generator.py`) built with `matplotlib`'s native PDF backend.

---

## 2. Aim, Objectives and Scope

### Aim
To design, train, validate, and deploy an end-to-end computer vision and ballistics analysis system capable of accurately detecting 4.5 mm airgun pellet holes on paper targets and computing standardized spatial grouping metrics through an interactive web interface.

### Objectives
1. **Dataset Curation and Validation:** Prepare and structurally validate an annotated YOLO-format dataset of paper target images (`backend/dataset/`) with zero missing labels, zero orphan labels, and valid normalized coordinates.
2. **Model Training:** Train a YOLOv8s object detector (`backend/training/train.py`) at `640 × 640` resolution using GPU acceleration, AMP, and geometry-preserving augmentations.
3. **Deterministic Analytics Engine:** Implement a pure-Python/NumPy geometric engine (`backend/analysis/target_engine.py`) to compute MIP, $D_{\text{RMS}}$, $S_{\text{RMS}}$, and $E_{\text{spread}}$.
4. **Interactive Frontend & Reporting:** Build a Streamlit dashboard (`frontend/app.py`) with target center calibration, visual diagnostics, and CSV/PDF export capabilities.
5. **Verification:** Validate the mathematical engine, exports, and integration pipeline using an automated `unittest` suite (`backend/tests/`).

### Scope of the Project
The system is scoped to **4.5 mm airgun pellet impacts on paper targets** captured as standard raster images (`.jpg`, `.jpeg`, `.png`). All spatial measurements are computed in **image pixel space ($\text{px}$)** relative to a calibrated target center $(C_x, C_y)$. Illustrative ring scoring is provided strictly for synthetic benchmark demonstration and is explicitly segregated from official ISSF (International Shooting Sport Federation) scoring rules.

### Assumptions
- Input images are reasonably sharp, well-lit photographs of paper targets where pellet holes are visually distinguishable.
- All pellet holes belong to a single detection class (`bullet_hole`, class ID `0`).
- Pixel-space metrics accurately reflect relative grouping geometry when the camera plane is approximately parallel to the target plane (minimal perspective skew).
- The user provides or verifies the calibrated target center $(C_x, C_y)$ when the bullseye is not at the image center.

### Expected User Interaction

| User Action | System Response | Output / Artifact |
| :--- | :--- | :--- |
| Launch application (`run_frontend.bat` or `streamlit run frontend/app.py`) | Initializes Streamlit UI and loads `backend/models/best.pt` | Interactive web dashboard |
| Select **Synthetic Demo Gallery** | Loads predefined ground-truth impact coordinates | Baseline metrics, plots, and illustrative scores |
| Upload target photo in **Live AI Analysis** | Validates image dimensions and prepares inference pipeline | Preview of uploaded target image |
| Adjust **Target Center Calibration** $(C_x, C_y)$ | Updates reference origin for all radial and offset calculations | Recalculated $\Delta X, \Delta Y, r_i, D_{\text{RMS}}$ |
| Run detection & analysis | Executes YOLOv8s inference and `analyze_target_impacts()` | Annotated target, polar/Cartesian plots, tables |
| Click Export (CSV / PDF) | Generates structured CSVs or 2-page PDF via `report_generator.py` | Downloadable `.csv` and `.pdf` files |

---

## 3. Requirements

### 3.1 Software Requirements

| Component | Package / Tool | Version / Specification | Purpose |
| :--- | :--- | :--- | :--- |
| Programming Language | Python | 3.10 – 3.12 (Tested on 3.11 / 3.12) | Core backend, training, and UI |
| Deep Learning / Detection | `ultralytics` | `8.4.145` | YOLOv8s training, validation, and inference |
| Web Dashboard | `streamlit` | `1.63.0` | Interactive frontend UI |
| Data Manipulation | `pandas` | `2.2.3` | Tabular impact logs and CSV exports |
| Computer Vision | `opencv-python` | `4.11.0.86` | Image I/O, annotation, and preprocessing |
| Image Handling | `pillow` | `11.1.0` | PIL image loading in Streamlit |
| Visualization & PDF | `matplotlib` | `>=3.8.0` | Polar/Cartesian charts and 2-page PDF export |
| Testing Framework | `unittest` (stdlib) | Built-in | Automated unit, integration, and export tests |

### 3.2 Hardware Requirements
- **Training Environment:** NVIDIA CUDA-capable GPU (e.g., 6 GB VRAM) for `batch=8` at `imgsz=640` with `amp=True` (CPU fallback is explicitly aborted in `backend/training/train.py` due to slow training speed).
- **Inference & Dashboard Environment:** Standard multi-core CPU (x86_64) with at least 8 GB RAM; GPU optional for real-time inference.
- **Storage:** ~500 MB for repository, dataset, model weights (`best.pt` at ~21.5 MB in `experiment_01_yolov8s_640` and ~6.2 MB baseline in `backend/models/best.pt`), and virtual environment dependencies.

### 3.3 Data / Input Fields

| Field / Parameter | Type | Format / Range | Description |
| :--- | :--- | :--- | :--- |
| Target Image | Raster Image | `.jpg`, `.jpeg`, `.png` | Photograph of paper airgun target |
| YOLO Label Row | Text (`.txt`) | `class_id x_center y_center width height` | Normalized `[0, 1]` bounding box; `class_id = 0` |
| Target Center $(C_x, C_y)$ | Float Tuple | Bounded by image `(width, height)` in px | Calibrated physical bullseye coordinates |
| Confidence Threshold | Float | `0.0` – `1.0` | Minimum YOLO confidence to accept a detection |

### 3.4 Dataset Overview
The dataset is stored in `backend/dataset/` and configured via `backend/dataset/data.yaml`:
- **Training Split:** 414 images and 414 corresponding `.txt` label files (`images/train`, `labels/train`).
- **Validation Split:** 104 images and 104 corresponding `.txt` label files (`images/val`, `labels/val`).
- **Total Dataset Size:** 518 images (80% train / 20% validation split).
- **Classes:** Single class (`0: bullet_hole`).

### 3.5 Running the Project
1. **Windows 1-Click Launch:** Double-click `run_frontend.bat` from the project root to create/activate `.venv`, install `backend/requirements.txt`, and start Streamlit.
2. **Manual CLI Launch:**
   ```bash
   python -m venv .venv
   .venv\Scripts\activate
   pip install -r backend\requirements.txt
   streamlit run frontend\app.py
   ```
3. **CLI Inference:**
   ```bash
   python backend\inference\inference.py --image <path_to_image>
   ```
4. **Automated Test Suite:**
   ```bash
   python -m unittest discover -s backend/tests
   ```

---

## 4. Theory and Key Concepts

### Computer Vision and Object Detection
Object detection combines **image classification** (identifying *what* is in an image) with **localization** (predicting *where* it is via bounding boxes). Unlike two-stage detectors (such as Faster R-CNN) that first generate region proposals and then classify them, **YOLOv8** (You Only Look Once, version 8) is a **single-stage, anchor-free detector** that predicts bounding box coordinates, objectness/class probabilities, and Distribution Focal Loss (DFL) box distributions in a single forward pass.

### YOLOv8s Architecture Diagram
```text
+-------------------+     +-----------------------+     +------------------------+
|  Input Image      | --> |  CSPDarknet Backbone  | --> |  PANet / FPN Neck      |
|  (640 x 640 x 3)  |     |  (C2f Feature Maps)   |     |  (Multi-Scale Fusion)  |
+-------------------+     +-----------------------+     +------------------------+
                                                                    |
                                                                    v
+-------------------+     +-----------------------+     +------------------------+
|  Ballistics       | <-- |  NMS & Box Filtering  | <-- |  Decoupled Head        |
|  Engine (x, y)    |     |  (Confidence, IoU)    |     |  (Box + Cls + DFL)     |
+-------------------+     +-----------------------+     +------------------------+
```

### Model Variant Comparison

| Model Variant | Parameters / Size | Speed (Latency) | Small-Object Accuracy | Suitability for Marksman |
| :--- | :--- | :--- | :--- | :--- |
| **YOLOv8n (Nano)** | ~3.2M | Fastest | Moderate | Baseline / lightweight CPU |
| **YOLOv8s (Small)** | ~11.2M (`21.5 MB` `best.pt`) | Fast (GPU/CPU) | High at `640px` | **Selected:** Optimal balance for 6 GB VRAM & 4.5 mm holes |
| **YOLOv8m / l** | ~25.9M – 43.7M | Slower | Very High | Higher VRAM cost; unnecessary for single-class 640px |

### Evaluation Metrics
- **Intersection over Union (IoU):** Measures overlap between predicted box $B_p$ and ground-truth box $B_{gt}$:
  $$\text{IoU} = \frac{\text{Area}(B_p \cap B_{gt})}{\text{Area}(B_p \cup B_{gt})}$$
- **Precision ($P$):** Fraction of predicted bullet holes that are true positives: $P = \frac{TP}{TP + FP}$.
- **Recall ($R$):** Fraction of actual bullet holes correctly detected: $R = \frac{TP}{TP + FN}$.
- **mAP@50:** Mean Average Precision computed at an IoU threshold of $0.50$.
- **mAP@50-95:** Mean Average Precision averaged across IoU thresholds from $0.50$ to $0.95$ in steps of $0.05$ (stricter localization metric).

### Overfitting, Underfitting, and Baseline Comparison
- **Underfitting** occurs when a model has insufficient capacity or resolution (e.g., training at `320px` instead of `640px`, which blurs small 4.5 mm pellet holes).
- **Overfitting** occurs when training loss continues to decrease while validation loss rises. Marksman mitigates overfitting using `patience=20` early stopping, `fliplr=0.5`, controlled rotation (`degrees=10.0`), and HSV color jitter.
- **Baseline Comparison:** The repository includes `yolov8n.pt` and `yolov8s.pt` pretrained weights alongside `backend/models/best.pt` and `backend/runs/experiment_01_yolov8s_640/weights/best.pt`.

---

## 5. Dataset and Data Preparation

### Preparation and Preprocessing Steps
1. **Image Collection:** Paper target photographs were collected and organized into `Marksman Training Data/` and `backend/dataset/`.
2. **Annotation:** Bounding boxes were labeled in YOLO normalized format (`class_id x_center y_center width height`) for class `0` (`bullet_hole`).
3. **Train/Validation Split:** The 518 images were split 80/20 into 414 training images and 104 validation images.
4. **Structural Validation (`project_workspace/audit/validate_dataset.py`):** An automated audit script verified image-label pairing, row formatting, class IDs, coordinate bounds, and non-zero box dimensions.

### Dataset Size and Class Balance
- **Train Split:** 414 images, 414 label files.
- **Validation Split:** 104 images, 104 label files.
- **Class Balance:** Single-class detection (`0: bullet_hole`), eliminating inter-class imbalance. Background paper, target rings, and lighting variations serve as negative space.

### Example Directory Layout
```text
backend/dataset/
├── data.yaml
├── images/
│   ├── train/   (414 .jpg/.png files)
│   └── val/     (104 .jpg/.png files)
└── labels/
    ├── train/   (414 .txt files)
    └── val/     (104 .txt files)
```

### Data Quality Checklist (Verified from `dataset_validation_report.txt`)

| Check Item | Measured Result | Status |
| :--- | :--- | :--- |
| Train Split Pairing | 414 images, 414 labels | Pass |
| Validation Split Pairing | 104 images, 104 labels | Pass |
| Orphan Labels (no image) | 0 | Pass |
| Missing Labels (no label) | 0 | Pass |
| Invalid Rows (not 5 values) | 0 | Pass |
| Invalid Class IDs (not 0) | 0 | Pass |
| Invalid Coordinates (out of `[0, 1]`) | 0 | Pass |
| Zero-Dimension Boxes (`w/h <= 0`) | 0 | Pass |

---

## 6. Methodology and Workflow

### Overall System Workflow
```text
[1. Target Photo Upload] --> [2. Center Calibration (Cx, Cy)] --> [3. YOLOv8s Inference]
                                                                            |
[6. CSV / PDF Export]    <-- [5. Visual Diagnostics]          <-- [4. Ballistics Engine]
```

### Step-by-Step Method
1. **Image Acquisition:** User uploads a target image in `frontend/app.py` (or passes `--image` to `backend/inference/inference.py`).
2. **Target Center Calibration:** User sets $(C_x, C_y)$ via preset defaults or manual pixel sliders bounded by image width and height.
3. **Object Detection:** YOLOv8s predicts bounding boxes $(x_1, y_1, x_2, y_2)$ and confidence scores.
4. **Center Extraction:** Each bounding box is converted to its center point $(X_i, Y_i) = (\frac{x_1+x_2}{2}, \frac{y_1+y_2}{2})$.
5. **Geometric Analytics:** `analyze_target_impacts()` computes $\Delta X_i, \Delta Y_i, r_i$, MIP $(\bar{X}, \bar{Y})$, $D_{\text{RMS}}$, $S_{\text{RMS}}$, and $E_{\text{spread}}$.
6. **Visualization & Export:** `visualizer.py` renders the annotated target, polar plot, and Cartesian offset plot; `report_generator.py` compiles the two-page PDF audit report.

### Stage Summary Table

| Stage | Module / File | Input | Output |
| :--- | :--- | :--- | :--- |
| 1. Data Validation | `project_workspace/audit/validate_dataset.py` | `backend/dataset/` | `dataset_validation_report.txt` |
| 2. Model Training | `backend/training/train.py` | `data.yaml`, `yolov8s.pt` | `experiment_01_yolov8s_640/weights/best.pt` |
| 3. Inference | `frontend/app.py` / `inference.py` | Target image, `best.pt` | Bounding boxes, confidences |
| 4. Ballistics Math | `backend/analysis/target_engine.py` | Impact $(X_i, Y_i)$, $(C_x, C_y)$ | `GroupMetrics` dataclass |
| 5. Visualization | `backend/analysis/visualizer.py` | `GroupMetrics`, image | Matplotlib figures |
| 6. Reporting | `backend/analysis/report_generator.py` | `GroupMetrics`, figures | 2-page PDF report |

---

## 7. Implementation Logic

### Key Code Snippets (Verified from Repository)

**1. Training Pipeline (`backend/training/train.py`):**
```python
model = YOLO("yolov8s.pt")
results = model.train(
    data=str(DATA_YAML),
    project=str(RUNS_DIR),
    name="experiment_01_yolov8s_640",
    device=device,
    epochs=100,
    patience=20,
    batch=8,
    imgsz=640,
    amp=True,
    optimizer="auto",
    degrees=10.0,
    translate=0.1,
    scale=0.2,
    shear=0.0,
    perspective=0.0,
    flipud=0.0,
    fliplr=0.5,
)
```

**2. Ballistics Data Structures (`backend/analysis/target_engine.py`):**
```python
@dataclass(frozen=True)
class ImpactRecord:
    """Detailed geometric data for an individual projectile impact."""
    index: int
    x: float
    y: float
    offset_x: float
    offset_y: float
    radial_distance: float
    illustrative_score: Optional[int] = None
    confidence: Optional[float] = None
```

### Training vs. Inference Path
```text
TRAINING PATH:
  data.yaml (414 train / 104 val) --> train.py (YOLOv8s, 100 epochs, 640px) --> best.pt + results.csv

INFERENCE PATH:
  Target Image --> best.pt (YOLOv8s) --> (x1, y1, x2, y2, conf) --> Center (X, Y) --> target_engine.py --> UI / PDF
```

### Output Fields Table

| Output Field | Type | Unit | Description |
| :--- | :--- | :--- | :--- |
| `Total Impacts` | `int` | count | Number of detected or synthetic shots ($N$) |
| `Mean Impact Point (X, Y)` | `tuple[float, float]` | $\text{px}$ | Center of mass $(\bar{X}, \bar{Y})$ |
| `Radial RMS (D_RMS)` | `float` | $\text{px}$ | RMS distance from calibrated center $(C_x, C_y)$ |
| `Group RMS Spread (S_RMS)` | `float` | $\text{px}$ | RMS dispersion around MIP |
| `Max Spread (Extreme Spread)` | `float` | $\text{px}$ | Maximum pairwise distance between any two shots |

### Common Implementation Errors

| Error / Pitfall | Cause | Prevention in Marksman |
| :--- | :--- | :--- |
| `CUDA out of memory` | Batch size too large for 6 GB VRAM at `640px` | Set `batch=8` and `amp=True` in `train.py` |
| Distorted hole geometry | Aggressive `shear` or `perspective` augmentation | Explicitly set `shear=0.0`, `perspective=0.0` |
| Optical vs. bullseye mismatch | Assuming center is `(width/2, height/2)` | Interactive Target Center Calibration in `app.py` |
| `ModuleNotFoundError: backend` | Running `app.py` from `frontend/` | `sys.path.insert(0, str(ROOT_DIR))` in `app.py` |

---

## 8. Model Training and Evaluation

### Train / Validation Split
- **Training:** 414 images (80%)
- **Validation:** 104 images (20%)
- **Test:** Evaluated via held-out validation metrics and CLI inference outputs in `backend/inference/outputs/`.

### Hyperparameters and Training Settings (`backend/training/train.py`)

| Parameter | Value | Rationale |
| :--- | :--- | :--- |
| Base Weights | `yolov8s.pt` | Balances accuracy and speed for 6 GB VRAM |
| Image Size (`imgsz`) | `640` | Preserves small 4.5 mm pellet hole features |
| Epochs / Patience | `100` / `20` | Sufficient ceiling with early-stopping guard |
| Batch Size | `8` | Fits 6 GB VRAM with `amp=True` |
| Optimizer | `auto` | Ultralytics automatic optimizer selection |
| Augmentation | `degrees=10.0, fliplr=0.5, shear=0.0` | Preserves circular hole geometry |

### Actual Measured Training Results (`backend/runs/experiment_01_yolov8s_640/results.csv`)

| Checkpoint | Epoch | Precision ($P$) | Recall ($R$) | mAP@50 | mAP@50-95 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Initial | 1 | `0.15922` | `0.57108` | `0.12465` | `0.05725` |
| **Best mAP@50** | **87** | **`0.62310`** | **`0.70705`** | **`0.71971`** | **`0.49671`** |
| Final | 100 | `0.69106` | `0.64700` | `0.71315` | `0.49422` |

Total training duration for 100 epochs was **4,447.67 seconds** (~74.13 minutes).

### Evaluation Checklist
- [x] Dataset structurally validated (0 missing/orphan labels).
- [x] Training completed all 100 epochs without NaN losses.
- [x] Validation mAP@50 improved from `0.12465` (epoch 1) to `0.71971` (epoch 87).
- [x] Automated `unittest` suite (`backend/tests/`) executed to verify engine, exports, and integration.

---

## 9. Prediction / Detection Output Analysis

### Worked Example (Illustrative Scenario)
*(Note: The following numerical example is **illustrative** to demonstrate the deterministic ballistics formulas.)*

Suppose 3 pellet holes are detected on an `800 × 800 px` target with calibrated center $(C_x, C_y) = (400, 400)$:
- Shot 1: $(410, 400) \rightarrow \Delta X_1 = +10, \Delta Y_1 = 0, r_1 = 10.0\text{ px}$
- Shot 2: $(390, 400) \rightarrow \Delta X_2 = -10, \Delta Y_2 = 0, r_2 = 10.0\text{ px}$
- Shot 3: $(400, 420) \rightarrow \Delta X_3 = 0, \Delta Y_3 = +20, r_3 = 20.0\text{ px}$

Computed metrics:
- **MIP:** $(\bar{X}, \bar{Y}) = (400.0, 406.67)\text{ px}$
- **Radial RMS ($D_{\text{RMS}}$):** $\sqrt{\frac{10^2 + 10^2 + 20^2}{3}} = \sqrt{200} \approx 14.14\text{ px}$
- **Extreme Spread ($E_{\text{spread}}$):** $\max(20.0, \sqrt{10^2+20^2}) = \sqrt{500} \approx 22.36\text{ px}$

### Interpreting Detections and Confidence Scores

| Scenario | Confidence Behavior | Interpretation & Action |
| :--- | :--- | :--- |
| Clean, isolated pellet hole | High (`> 0.70`) | Reliable detection; included in ballistics |
| Overlapping / ragged group | Moderate (`0.35 – 0.65`) | Partial occlusion; adjust confidence slider if needed |
| Paper tear / shadow artifact | Low (`< 0.30`) | Filtered out by default confidence threshold |

---

## 10. Results and Discussion

### What the System Demonstrates
Marksman demonstrates that a single-stage object detector (**YOLOv8s**) trained on 414 domain-specific target images can reliably localize 4.5 mm airgun pellet holes (`mAP@50 = 0.71971`), and that coupling deep learning with a deterministic geometric engine produces actionable, reproducible ballistics diagnostics.

### Practical Interpretation
- **Zeroing vs. Grouping:** By separating **Radial RMS ($D_{\text{RMS}}$)** (distance from calibrated bullseye) from **Group RMS Spread ($S_{\text{RMS}}$)** (tightness around MIP), shooters can distinguish between *sight misalignment* (tight $S_{\text{RMS}}$, large $D_{\text{RMS}}$) and *shooter/pellet dispersion* (large $S_{\text{RMS}}$).

### Strengths and Weaknesses

| Strengths | Weaknesses |
| :--- | :--- |
| End-to-end automated pipeline (detection $\rightarrow$ math $\rightarrow$ PDF) | Measurements are in pixels ($\text{px}$), not physical millimeters ($\text{mm}$) |
| Explicit target center calibration decouples camera centering | Overlapping ("keyhole") multi-shot tears can reduce recall |
| Modular, framework-agnostic `target_engine.py` with unit tests | Sensitive to extreme perspective skew or harsh shadows |

---

## 11. Limitations and Responsible Use

### Dataset and Operational Limitations
- **Dataset Size:** 518 images is effective for a college demonstration, but larger datasets across varied paper colors and lighting conditions would improve generalization.
- **Pixel-Space Only:** Without a physical reference scale (e.g., known target ring diameter), outputs cannot be converted to millimeters or MOA (Minutes of Angle).
- **Non-Official Scoring:** Illustrative ring scores are strictly educational and must not be used for official ISSF competition scoring.

### Uses to Avoid

| Prohibited / Unsuitable Use | Reason |
| :--- | :--- |
| Official competitive ISSF scoring | Illustrative ring radii do not match official ISSF gauge rules |
| Forensic / legal ballistics | System is designed for 4.5 mm airgun paper targets, not forensic evidence |
| Autonomous firearm control | Software is strictly a passive post-shot analysis tool |

### Risk Summary and Improvements Before Real-World Use

| Risk | Severity | Mitigation / Future Improvement |
| :--- | :--- | :--- |
| Perspective distortion | Medium | Add homography / 4-corner perspective correction |
| Pixel-to-mm ambiguity | Medium | Calibrate using known target ring diameter (e.g., 17 cm airgun target) |
| Overlapping hole misses | Medium | Train on higher-resolution (`1024px`) or synthetic multi-shot clusters |

---

## 12. Conclusion and Future Scope

### Conclusion
The **Marksman** project successfully delivers an integrated AI-powered airgun target analysis platform. By combining **YOLOv8s** (`mAP@50 = 0.71971` at epoch 87) with a verified mathematical ballistics engine (`backend/analysis/target_engine.py`), an interactive **Streamlit** dashboard (`frontend/app.py`), and automated **CSV/PDF** reporting (`backend/analysis/report_generator.py`), the system eliminates manual caliper measurement errors and provides clear, reproducible shot-grouping diagnostics.

### Future Scope
1. **Physical Unit Calibration:** Convert pixel metrics ($\text{px}$) to millimeters ($\text{mm}$) and MOA using reference target dimensions.
2. **Perspective Correction:** Implement automatic homography warping using target border detection.
3. **Session History Database:** Store longitudinal shooter statistics to track grouping improvement over time.

### Learning Outcomes
- End-to-end curation, validation, and augmentation of a custom YOLO object detection dataset.
- GPU-accelerated deep learning training with Mixed Precision (`amp=True`) and early stopping.
- Designing decoupled, testable Python analytics modules alongside interactive Streamlit dashboards.

### Project Summary Table

| Attribute | Details |
| :--- | :--- |
| Project Title | Bullet Hole Detection and Ballistics Analysis System (Marksman) |
| Model Architecture | YOLOv8s (`640 × 640`, single class `bullet_hole`) |
| Dataset | 518 images (414 train / 104 val), 0 structural errors |
| Peak Validation Metric | `mAP@50 = 0.71971`, `mAP@50-95 = 0.49671` (Epoch 87) |
| Frontend & Reporting | Streamlit (`frontend/app.py`), Matplotlib 2-page PDF & CSV exports |

---

## 13. References and Glossary

### References
1. Jocher, G., Chaurasia, A., & Qiu, J. (2023). *Ultralytics YOLOv8*. GitHub Repository: https://github.com/ultralytics/ultralytics
2. Streamlit Inc. *Streamlit Documentation (v1.63.0)*. https://docs.streamlit.io/
3. Hunter, J. D. (2007). *Matplotlib: A 2D Graphics Environment*. Computing in Science & Engineering, 9(3), 90–95.
4. Marksman Project Repository Documentation: `README.md`, `backend/training/train.py`, `backend/analysis/target_engine.py`.

### Glossary of Key Terms

| Term | Definition |
| :--- | :--- |
| **YOLOv8s** | You Only Look Once version 8 (Small), a single-stage anchor-free object detector. |
| **IoU** | Intersection over Union; ratio of overlap to union between predicted and ground-truth boxes. |
| **mAP@50** | Mean Average Precision calculated at an IoU threshold of `0.50`. |
| **MIP** | Mean Impact Point; the arithmetic center of mass $(\bar{X}, \bar{Y})$ of all detected shots. |
| **$D_{\text{RMS}}$** | Radial Root-Mean-Square distance from the calibrated target center (measures zeroing). |
| **$S_{\text{RMS}}$** | Group Root-Mean-Square spread around the MIP (measures grouping tightness). |
| **$E_{\text{spread}}$** | Extreme Spread; maximum pairwise Euclidean distance between any two impacts. |
| **AMP** | Automatic Mixed Precision; uses FP16/FP32 to reduce GPU VRAM usage and speed up training. |
