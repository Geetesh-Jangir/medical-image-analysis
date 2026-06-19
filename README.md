# 🩺 Medical Image Analysis for Pneumonia Detection

## 📌 Problem Statement

Pneumonia is one of the leading causes of death from infectious diseases worldwide, especially among children and older adults. Early detection through chest X-ray analysis can significantly improve treatment outcomes and reduce mortality rates.

This project uses Deep Learning and Transfer Learning techniques to automatically classify chest X-ray images as **Pneumonia** or **Normal**, assisting healthcare professionals in faster diagnosis.

---

## 📊 Dataset

This project uses the **Chest X-Ray Images (Pneumonia)** dataset from Kaggle.

Dataset contains chest radiography images belonging to two classes:

* Normal
* Pneumonia

### Dataset Statistics

| Split      | Images |
| ---------- | ------ |
| Training   | 5,232  |
| Validation | 16     |
| Test       | 624    |
| Total      | 5,872  |

The dataset consists of pediatric chest X-ray images collected for pneumonia screening.

Dataset Source:
https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia

---

## 🧠 Models Used

### 1. Custom CNN (Baseline Model)

A Convolutional Neural Network was built from scratch using:

* Conv2D Layers
* Batch Normalization
* ReLU Activation
* Max Pooling
* Dropout
* Dense Layers

This model serves as the baseline for comparison.

### 2. Transfer Learning Model

The final model uses:

**ResNet152V2**

Pretrained on:

**ImageNet**

Architecture:

* ResNet152V2 (Feature Extractor)
* Global Average Pooling Layer
* Dense(128, ReLU)
* Dropout(0.1)
* Dense(1, Sigmoid)

The pretrained convolutional layers were initially frozen and later fine-tuned to improve performance.

---

## 📈 Results

### Baseline CNN

| Model      | Test Accuracy |
| ---------- | ------------- |
| Custom CNN | 79.6%         |

### Transfer Learning

| Model                           | Test Accuracy |
| ------------------------------- | ------------- |
| ResNet152V2 (Transfer Learning) | 93.2%         |

### Comparison

| Method                        | Accuracy |
| ----------------------------- | -------- |
| Random Guess                  | 50%      |
| Custom CNN Baseline           | 79.6%    |
| ResNet152V2 Transfer Learning | 93.2%    |

### Improvement

The transfer learning approach improved performance by approximately **13.6 percentage points** over the custom CNN baseline.

---

## ⚙️ Technologies Used

* Python
* TensorFlow
* Keras
* NumPy
* Pandas
* Matplotlib
* Scikit-learn

---

## 🚀 How to Run

### 1. Clone Repository

```bash
git clone https://github.com/Geetesh-Jangir/medical-image-analysis.git
cd medical-image-analysis
```

### 2. Install Dependencies

```bash
pip install tensorflow pandas numpy matplotlib scikit-learn
```

### 3. Download Dataset

Download the Chest X-Ray Pneumonia dataset from Kaggle and place it inside the project directory.

### 4. Run Notebook

```bash
jupyter notebook medical_analysis.ipynb
```

or open directly in Google Colab.

### 5. Train Model

Run all notebook cells sequentially to:

* Load dataset
* Preprocess images
* Train baseline CNN
* Train ResNet152V2 transfer learning model
* Evaluate performance

---

## 📌 Future Improvements

* Multi-class disease classification
* Explainable AI using Grad-CAM
* Web deployment using Streamlit
* Model quantization for edge devices
* Ensemble learning with multiple architectures

---

## 👨‍💻 Author

Geetesh Jangir

Bachelor of Computer Applications (BCA)

Machine Learning & Deep Learning Enthusiast
