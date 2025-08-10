import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# -------------------------
# Load the trained model
# -------------------------
MODEL_PATH = "best_mobilenet_model.h5"  # change to whichever model you want
model = tf.keras.models.load_model(MODEL_PATH)

# Define your class names (same order used during training)
class_names = ["Fish1", "Fish2", "Fish3", "Fish4", "Fish5"]  # replace with your actual classes

# -------------------------
# Streamlit App
# -------------------------
st.title("🐟 Fish Image Classifier")
st.write("Upload an image of a fish and let the model predict its category.")

uploaded_file = st.file_uploader("Choose a fish image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Display the uploaded image
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_column_width=True)

    # Preprocess the image
    img = image.resize((224, 224))  # change size according to model input
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    # Make prediction
    predictions = model.predict(img_array)
    predicted_class = class_names[np.argmax(predictions)]
    confidence = np.max(predictions) * 100

    # Show result
    st.subheader(f"Predicted Class: {predicted_class}")
    st.write(f"Confidence: {confidence:.2f}%")

    # Show confidence for all classes
    st.write("### Confidence Scores:")
    scores = {class_names[i]: float(predictions[0][i]) for i in range(len(class_names))}
    st.json(scores)

st.write("---")
st.write("Built with TensorFlow & Streamlit")
