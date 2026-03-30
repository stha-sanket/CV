import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# ========================= CONFIG =========================
MODEL_PATH = 'plant_disease_model.h5'
IMG_SIZE = 128
CLASS_NAMES = ['fertilizer-insect', 'water-dry']  # fixed typo

# ====================== LOAD MODEL ======================
@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)

model = load_model()

# ====================== PREPROCESS ======================
def preprocess_image(image):
    img = image.convert("RGB")
    img = img.resize((IMG_SIZE, IMG_SIZE))
    img_array = tf.keras.utils.img_to_array(img)
    img_array = img_array / 255.0
    img_array = np.expand_dims(img_array, axis=0)  # add batch dimension
    return img_array

# ========================= UI =========================
st.title("Plant Disease Detection")
st.write("Take a photo of your plant to detect if it needs fertilizer/insect treatment or water/dry care.")

picture = st.camera_input("Take a photo")

if picture:
    st.image(picture, caption="Captured Image", width=500)

    img = Image.open(picture)
    processed = preprocess_image(img)
    
    prediction = model.predict(processed)[0]
    confidence = float(np.max(prediction))
    predicted_class = CLASS_NAMES[np.argmax(prediction)]

    st.subheader("Prediction")
    st.write(f"**Issue Detected:** {predicted_class.replace('-', '/').title()}")
    st.write(f"**Confidence:** {confidence:.1%}")