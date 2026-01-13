import streamlit as st
import cv2
import numpy as np
import joblib
from tensorflow.keras.models import load_model
from PIL import Image


FEATURE_MODEL_PATH = "mobilenet_feature_extractor.h5"
HEALTHY_SVM_PATH = "healthy_detector.pkl"     
DISEASE_SVM_PATH = "svm_classifier.pkl"       

CONFIDENCE_THRESHOLD = 45.0   

feature_extractor = load_model(FEATURE_MODEL_PATH)
healthy_detector = joblib.load(HEALTHY_SVM_PATH)
disease_classifier = joblib.load(DISEASE_SVM_PATH)


disease_names = [
    "Black spot",
    "Citrus leaf disease",
    "Leaf rust",
    "Powdery mildew",
    "Downy mildew",
    "Anthracnose",
    "Leaf gall",
    "Cassava mosaic"
]


disease_advice = {
    "Black spot": {
        "solution": "Apply copper-based fungicides and remove infected leaves.",
        "precaution": "Avoid overhead irrigation and maintain airflow."
    },
    "Citrus leaf disease": {
        "solution": "Use disease-free planting material and apply fungicides.",
        "precaution": "Ensure proper drainage and reduce moisture."
    },
    "Leaf rust": {
        "solution": "Spray sulfur or triazole fungicides.",
        "precaution": "Avoid wet foliage and overcrowding."
    },
    "Powdery mildew": {
        "solution": "Use sulfur or potassium bicarbonate sprays.",
        "precaution": "Reduce humidity and improve ventilation."
    },
    "Downy mildew": {
        "solution": "Apply systemic fungicides like metalaxyl.",
        "precaution": "Water plants at soil level only."
    },
    "Anthracnose": {
        "solution": "Apply copper fungicides and prune infected parts.",
        "precaution": "Disinfect tools and avoid wet conditions."
    },
    "Leaf gall": {
        "solution": "Remove and destroy infected leaves.",
        "precaution": "Avoid excess nitrogen fertilizer."
    },
    "Cassava mosaic": {
        "solution": "Use virus-free cuttings and control whiteflies.",
        "precaution": "Remove infected plants immediately."
    }
}


st.title("🌿 Leaf Disease Detection System")
st.write(
    "Pipeline: CNN Feature Extraction → Healthy/Diseased Detection → "
    "SVM Disease Classification → Solution & Precaution"
)

input_mode = st.radio(
    "Select Input Method:",
    ("Upload Image", "Use Camera")
)

image = None

if input_mode == "Upload Image":
    uploaded_file = st.file_uploader(
        "Upload a leaf image",
        type=["jpg", "jpeg", "png"]
    )
    if uploaded_file:
        image = Image.open(uploaded_file)

else:
    camera_image = st.camera_input("Capture leaf image using camera")
    if camera_image:
        image = Image.open(camera_image)


if image is not None:
    img_rgb = np.array(image)
    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)

    st.image(img_rgb, caption="Input Image", use_column_width=True)

    # Preprocess
    img_resized = cv2.resize(img_bgr, (224, 224))
    img_resized = img_resized.astype("float32") / 255.0
    img_resized = np.expand_dims(img_resized, axis=0)

 
    features = feature_extractor.predict(img_resized)

    
    health_score = healthy_detector.decision_function(features)[0]

    if health_score > 0.2:
        st.success("🟢 Leaf appears Healthy")
        st.write("No disease detected. Maintain proper care and monitoring.")
        st.stop()
    else:
        st.warning("🔴 Possible Disease Detected")


    probabilities = disease_classifier.predict_proba(features)[0]
    max_prob = np.max(probabilities) * 100
    pred_index = np.argmax(probabilities)

    if max_prob < CONFIDENCE_THRESHOLD:
        st.error("⚠ Disease unclear or not present in training dataset")
        st.write("This may be an early-stage or unseen disease.")
    else:
        disease_name = disease_names[pred_index]
        advice = disease_advice[disease_name]

        st.error(f"🦠 Detected Disease: {disease_name}")
        st.write(f"🎯 Confidence: {max_prob:.2f}%")

        st.subheader("🛠 Recommended Solution")
        st.write(advice["solution"])

        st.subheader("🛡 Precautions")
        st.write(advice["precaution"])

        st.subheader("📊 SVM Probability Distribution")
        prob_chart = {
            disease_names[i]: float(probabilities[i] * 100)
            for i in range(len(disease_names))
        }
        st.bar_chart(prob_chart)




