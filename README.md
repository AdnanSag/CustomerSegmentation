<div align="center">
  <h1>🎯 Customer Segmentation Classification 🚀</h1>
  <p><i>A Deep Learning powered FastAPI Web Application for classifying customers into optimal marketing segments.</i></p>

  <p>
    <img src="https://img.shields.io/badge/Python-3.8+-blue.svg?style=flat-square&logo=python&logoColor=white" alt="Python" />
    <img src="https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch" />
    <img src="https://img.shields.io/badge/FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white" alt="FastAPI" />
    <img src="https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square&logo=scikit-learn&logoColor=white" alt="scikit-learn" />
  </p>
</div>

---

## 🌟 Overview

This project is an end-to-end Machine Learning pipeline that predicts the optimal customer segment (**A, B, C, or D**) based on their demographic and behavioral data. Understanding customer segments allows businesses to tailor their marketing strategies, optimize spending, and increase overall user engagement.

The core consists of a **Deep Neural Network** trained using **PyTorch**, exposed via a high-performance REST API built with **FastAPI**, and a beautiful front-end form for easy user interaction.

## ✨ Features

- **🧠 Deep Learning Engine:** Custom Multi-layer Perceptron (MLP) architecture built with PyTorch.
- **⚡ Fast Inference:** Real-time predictions via FastAPI, capable of handling rapid inference requests.
- **📊 Robust Data Pipeline:** Automatic preprocessing of categorical and numerical data using Scikit-Learn (One-Hot Encoding, Standard Scaling).
- **🎨 Interactive UI:** A clean, modern web interface for inputting customer data and viewing predictions instantly.
- **⚖️ Class Imbalance Handling:** Uses weighted CrossEntropyLoss to ensure fair learning across all customer segments.

## 🛠️ Tech Stack

| Category | Technology |
| :--- | :--- |
| **Deep Learning** | PyTorch, NumPy |
| **Data Processing** | Pandas, Scikit-Learn |
| **Backend API** | FastAPI, Uvicorn, Python-Multipart |
| **Frontend UI** | HTML5, CSS3, Jinja2 Templates |

---

## 🚀 Getting Started

Follow these instructions to run the Customer Segmentation application locally on your machine.

### 1️⃣ Prerequisites

Ensure you have Python installed. It is recommended to use a virtual environment.

```bash
# Create a virtual environment
python -m venv venv

# Activate the virtual environment
# Windows:
venv\Scripts\activate
# Linux/Mac:
source venv/bin/activate
```

### 2️⃣ Installation

Clone the repository and install the required dependencies:

```bash
git clone https://github.com/AdnanSag/CustomerSegmentation.git
cd CustomerSegmentation

pip install -r requirements.txt
```

### 3️⃣ Running the Web App

Once the dependencies are installed, you can start the FastAPI development server:

```bash
uvicorn app:app --reload
```

The application will be available at:
👉 **[http://localhost:8000](http://localhost:8000)**

---

## 🏗️ Project Structure

```text
📁 CustomerSegmentation
│
├── 📄 app.py                  # FastAPI application and inference logic
├── 📄 webassignment.py        # Data preprocessing, PyTorch model training & evaluation script
├── 📄 webdataassignment.csv   # The raw dataset used for training
├── 📄 requirements.txt        # Project dependencies
│
├── 📁 saved_models/           # Pre-trained models and preprocessing artifacts
│   ├── customer_model.pt      # Trained PyTorch Neural Network weights
│   ├── label_encoder.pkl      # Target variable encoder
│   ├── onehot_encoder.pkl     # Categorical features encoder
│   └── scaler.pkl             # Numerical features standard scaler
│
└── 📁 templates/              # HTML Templates for the frontend
    └── index.html             # The main UI form for predictions
```

## 📈 Model Architecture

The PyTorch model is a fully connected Deep Neural Network designed for tabular data:

1. **Input Layer**: Automatically scaled to match the dynamic feature space post-encoding.
2. **Hidden Layer 1**: 128 Neurons + ReLU Activation + Dropout (30%)
3. **Hidden Layer 2**: 64 Neurons + ReLU Activation + Dropout (20%)
4. **Hidden Layer 3**: 32 Neurons + ReLU Activation
5. **Output Layer**: 4 Neurons (corresponding to Segments A, B, C, D)

*Model optimization was achieved using the Adam Optimizer and an adaptive Learning Rate Scheduler (`ReduceLROnPlateau`).*

---
<div align="center">
  <i>If you find this project interesting, please consider giving it a ⭐!</i>
</div>
