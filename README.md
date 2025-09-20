# 🩺 Pneumonia Detection using Chest X-ray Images  

## 📌 Project Overview
This project implements a **Deep Learning pipeline** to detect **Pneumonia** from **Chest X-ray images**.  

The workflow includes:  
- Exploratory Data Analysis (EDA) and visualization  
- Baseline CNN Model  
- **Transfer Learning with ResNet152V2**  
- **Fine-tuning for improved accuracy**  
- Model evaluation with confusion matrix, classification report, and ROC-AUC  

---

## 🎯 Objectives
- Load and preprocess Kaggle Chest X-ray dataset  
- Build a **baseline CNN** for binary classification  
- Apply **transfer learning with ResNet152V2**  
- Fine-tune last layers of the pre-trained network  
- Compare performance of baseline and transfer learning models  

---

## 📂 Dataset
- **Source:** [Kaggle – Chest X-ray Pneumonia](https://www.kaggle.com/paultimothymooney/chest-xray-pneumonia)  
- **Structure:**
```
chest_xray/
├── train/
│   ├── NORMAL/
│   ├── PNEUMONIA/
├── val/
│   ├── NORMAL/
│   ├── PNEUMONIA/
├── test/
│   ├── NORMAL/
│   ├── PNEUMONIA/
```

---

## 🛠️ Technologies Used
- **Python 3.x**  
- **TensorFlow / Keras**  
- **ResNet152V2 (Transfer Learning + Fine-Tuning)**  
- **NumPy, Pandas, Matplotlib, Seaborn**  
- **scikit-learn (metrics & model evaluation)**  

---

## 📊 Exploratory Data Analysis (EDA)
- Random visualization of **Normal** and **Pneumonia** images  
- Class distribution visualization with **pie chart**  
- Data augmentation applied using `ImageDataGenerator`:
- Rotation  
- Width/Height shift  
- Zoom  
- Horizontal flip  

---

## 🤖 Model Architectures

### 🔹 Baseline CNN
- Several convolutional and max-pooling layers  
- Dropout layers to prevent overfitting  
- Dense layer with sigmoid activation  
- Achieved **reasonable accuracy** on validation and test sets  

### 🔹 Transfer Learning with ResNet152V2
- Pre-trained **ResNet152V2** on ImageNet  
- Added custom top layers:
- Global Average Pooling  
- Dense (128 units, ReLU)  
- Dropout (0.1)  
- Output layer (sigmoid)  

### 🔹 Fine-Tuning
- Unfroze the **last 15 layers** of ResNet152V2  
- Re-trained with a **lower learning rate**  
- Improved test accuracy and generalization  

---

## 📈 Results & Evaluation
- Accuracy, AUC, Precision, Recall, and F1-score were computed  
- **Confusion Matrix** and **Classification Report** used for evaluation  
- **ROC-AUC Score** computed for model performance  

