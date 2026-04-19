# 🐮 LeatherScan AI — Defect Recognition & Quality Grading

> Deep Learning-based automated leather defect recognition & quality grading system.  
> Based on research: *"Deep Learning-Based Automated Defect Recognition and Quality Grading in Leather for Zero-Error Inspection"* — Anurag Tripathi, HBTU Kanpur.

---

## 🏗️ Project Structure

```
leather-defect-detection/
├── train_model.py          ← Step 1: Train the ML model
├── app.py                  ← Step 2: FastAPI backend server
├── requirements.txt        ← Python dependencies
├── static/
│   └── index.html          ← Frontend (auto-served by API)
├── model/                  ← Auto-created after training
│   ├── leather_defect_model.h5
│   └── class_names.json
└── dataset/                ← Auto-created during training
    ├── train/
    └── val/
```

---

## ⚙️ Setup (VS Code)

### 1. Create & Activate Virtual Environment

```bash
# Windows PowerShell
python -m venv venv
.\venv\Scripts\activate

# macOS / Linux
python3 -m venv venv
source venv/bin/activate
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

> **Note on TensorFlow**: If you have a GPU, replace `tensorflow` with `tensorflow-gpu` in requirements.txt for faster training.

---

## 🚀 Running the Project

### Step 1 — Train the Model

```bash
python train_model.py
```

This will:
- Generate a synthetic leather defect dataset (300 images × 6 classes)
- Train MobileNetV2 with transfer learning (~2–5 mins on CPU)
- Save model to `model/leather_defect_model.h5`

**Defect Classes:**
| Class | Description | Grade |
|-------|-------------|-------|
| Healthy | No defect — premium quality | A |
| Scar | Animal-origin scar tissue | B |
| Wrinkle | Processing-stage surface wrinkles | B |
| Cut | Sharp incision / structural damage | C |
| Grain Damage | Grain layer disruption | C |
| Discoloration | Abnormal colour variation | B- |

### Step 2 — Start the API Server

```bash
uvicorn app:app --reload --port 8000
```

### Step 3 — Open Frontend

Open your browser at: **http://localhost:8000**

---

## 🖥️ Features

### Upload Mode
- Drag & drop or browse to upload any leather image (JPEG/PNG/WEBP)
- Instant defect classification with confidence scores
- Quality grade (A / B / C) with industrial recommendation

### Live Camera Mode
- Click **Start Camera** to activate webcam/phone camera
- Point at a leather surface and click **Capture**
- Analyze the captured frame for defects

---

## 📡 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/` | Serve frontend |
| GET | `/health` | API health check |
| GET | `/classes` | List all defect classes |
| POST | `/predict` | Predict defect from image upload |

### Example API Call

```bash
curl -X POST http://localhost:8000/predict \
  -F "file=@your_leather_image.jpg"
```

---

## 🧠 Model Architecture

```
Input (224×224 RGB)
       ↓
MobileNetV2 Backbone (ImageNet pretrained)
       ↓
GlobalAveragePooling2D
       ↓
BatchNorm → Dense(512, ReLU) → Dropout(0.4)
       ↓
Dense(256, ReLU) → Dropout(0.3)
       ↓
Dense(6, Softmax)  ← 6 defect classes
```

- **Phase 1**: Train classification head (backbone frozen)
- **Phase 2**: Fine-tune top 50 backbone layers
- **Augmentation**: Rotation, flip, brightness, zoom, shear
- **Loss**: Categorical Cross-Entropy + Adam optimizer

---

## 🔧 Using Real Dataset (Recommended for Production)

Replace the synthetic dataset with a real one. Recommended sources:
- [Kaggle Leather Defect Dataset](https://www.kaggle.com/search?q=leather+defect)
- [CVAT-annotated Industrial Datasets](https://github.com/openvinotoolkit/cvat)

Place images in:
```
dataset/
  train/
    Healthy/
    Scar/
    Wrinkle/
    Cut/
    Grain_Damage/
    Discoloration/
  val/
    (same structure)
```

Then re-run `python train_model.py`.

---

## 📦 Tech Stack

| Component | Technology |
|-----------|-----------|
| ML Model | TensorFlow / Keras · MobileNetV2 |
| Backend | FastAPI · Uvicorn |
| Frontend | HTML5 · CSS3 · Vanilla JS |
| Camera | WebRTC getUserMedia API |
| Image Processing | OpenCV · Pillow |

---

*HBTU Kanpur · Chemical Technology · B.Tech 2027*
