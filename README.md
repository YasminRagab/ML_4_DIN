# 🏗 ML-Based DIN 276 Classification System

A machine learning–driven system for automatically classifying BIM elements into German DIN 276 cost groups.

This project combines classical machine learning techniques with BIM data extraction to support structured cost estimation workflows in early planning phases.

---

## 📌 Overview

Manual cost group assignment according to DIN 276 is time-consuming, inconsistent, and dependent on expert knowledge.

This system:

- Extracts structured features from BIM/IFC data
- Learns from historical company projects
- Predicts DIN 276 cost groups automatically
- Supports hierarchical classification (Level 1 → Level 3)
- Enables future integration with LLM-assisted workflows

---

## 🧠 Architecture

```
BIM / IFC Model
       ↓
Feature Extraction
       ↓
ML Model (LightGBM / CatBoost)
       ↓
Hierarchical Prediction
       ↓
DIN 276 Cost Group
```

---

## 🚀 Features

- ✔ Hierarchical DIN 276 classification
- ✔ LightGBM & CatBoost support
- ✔ IFC-ready data pipeline
- ✔ Structured feature engineering
- ✔ Extendable to LLM-enhanced classification
- ✔ Flask-based API (if enabled)

---

## 📂 Project Structure

```
ML_4_DIN/
│
├── app/                 # Flask API (if used)
├── models/              # Trained ML models
├── scripts/             # Training & processing scripts
├── data/                # Sample test data
├── requirements.txt
├── README.md
└── .gitignore
```

---

## ⚙ Installation

### 1️⃣ Clone the repository

```bash
git clone https://github.com/YasminRagab/ML_4_DIN.git
cd ML_4_DIN
```

### 2️⃣ Create virtual environment

```bash
python -m venv venv
venv\Scripts\activate   # Windows
```

### 3️⃣ Install dependencies

```bash
pip install -r requirements.txt
```

---

## ▶ Running the Project

Example (training model):

```bash
python scripts/01_train_model.py
```

Example (classification):

```bash
python scripts/02_ifc_classifier.py
```

If Flask API is enabled:

```bash
flask --app app run
```

---

## 🏗 DIN 276 Hierarchical Prediction Logic

Instead of predicting from 100+ flat classes, the system predicts stepwise:

1. **Level 1** (100–700)
2. **Level 2** (e.g., 330, 340)
3. **Level 3** (e.g., 331, 342)

This improves:
- Model stability
- Interpretability
- Scalability
- Confidence scoring

---

## 🔮 Future Improvements

- LLM-assisted semantic validation
- Rule-engine hybrid logic
- Layer-based classification
- Confidence scoring dashboard
- Revit Plugin integration
- AssignmentMode workflow:
  - ML_Automatic
  - LLM
  - Manual
  - Ignore

---

## 📊 Research Context

This project originated from a Master's thesis focused on:

> Developing a robust ML-based framework to classify BIM model elements into DIN 276 cost groups using company historical data.

The goal is to improve efficiency, consistency, and scalability in cost planning workflows.

---

## 🛡 Disclaimer

This project is a research and prototype implementation.
It is not an official DIN-certified software product.

---

## 👩‍💻 Author

**Yasmin Ragab**  
M.Sc. Construction & Robotics  
Specialization: BIM Automation, Machine Learning in AEC