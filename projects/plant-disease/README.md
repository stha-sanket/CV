# 🌿 Plant Disease Detection

This project develops a deep learning-based system to detect and classify diseases in plant leaves. By identifying infections early, farmers can take timely action to protect their crops and ensure food security.

---

## 📂 Project Structure
- **`train.py`**: A script to train a custom Convolutional Neural Network (CNN) on a leaf disease dataset.
- **`app.py`**: A simple Flask or API-based application to serve the model for real-time predictions.
- **`plant_disease_model.h5`**: The pre-trained model file containing learned weights.
- **`training_history.png`** / **`confusion_matrix.png`**: Visual aids showing model performance, accuracy, and error distribution.

---

## 🛠️ Getting Started

### 📦 Prerequisites
Install the required Python packages:
```bash
pip install -r requirements.txt
```

### 🧠 Training the Model
To start a new training session:
```bash
python train.py
```

### 🚀 Running the Application
To launch the deployment script:
```bash
python app.py
```

---

## 💡 Notes
The model uses **TensorFlow** and **Keras** with image augmentation techniques to improve its robustness against varying lighting conditions and backgrounds.
