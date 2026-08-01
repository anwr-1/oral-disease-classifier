import os
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image
from tensorflow.keras.applications.efficientnet import preprocess_input as effnet_preprocess
from tensorflow.keras.applications.resnet50 import preprocess_input as resnet_preprocess

st.set_page_config(page_title="Oral Disease Classifier", layout="centered")

# Must exactly match the class order printed by the training notebook
# (image_dataset_from_directory sorts class folders alphabetically).
CLASS_NAMES = [
    "Calculus",
    "Caries",
    "Gingivitis",
    "Hypodontia",
    "Mouth_Ulcer",
    "Tooth_Discoloration",
]

# Each entry's .h5 file must sit next to this script (or update the path).
# Pick whichever model came out best in your comparative analysis as the default.
MODEL_OPTIONS = {
    "EfficientNetB0 (recommended)": {
        "path": "best_pretrained_EfficientNetB0_model.h5",
        "custom_objects": {"preprocess_input": effnet_preprocess},
    },
    "ResNet50": {
        "path": "best_pretrained_ResNet50_model.h5",
        "custom_objects": {"preprocess_input": resnet_preprocess},
    },
    "Custom CNN": {
        "path": "cnn_model.h5",
        "custom_objects": None,
    },
}


@st.cache_resource
def load_model(path, custom_objects):
    return tf.keras.models.load_model(path, custom_objects=custom_objects)


st.title("Oral Disease Classifier")
st.write(
    "Upload a dental/oral image and this app will classify it into one of six "
    "oral disease categories using a trained deep learning model."
)

model_choice = st.sidebar.selectbox("Model", list(MODEL_OPTIONS.keys()))
cfg = MODEL_OPTIONS[model_choice]

if not os.path.exists(cfg["path"]):
    st.error(
        f"Model file not found: `{cfg['path']}`.\n\n"
        "Copy the trained `.h5` file from your Kaggle notebook's output into this "
        "app's folder (same directory as `app.py`) before running."
    )
    st.stop()

model = load_model(cfg["path"], cfg["custom_objects"])

uploaded_file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded image", use_container_width=True)

    # Resize only — these models include their own preprocessing (rescaling /
    # EfficientNet or ResNet preprocess_input) as the first layer(s), so raw
    # 0-255 pixel values should be passed in directly.
    img_resized = image.resize((224, 224))
    img_array = np.array(img_resized, dtype=np.float32)
    img_batch = np.expand_dims(img_array, axis=0)

    with st.spinner("Classifying..."):
        preds = model.predict(img_batch, verbose=0)[0]

    pred_idx = int(np.argmax(preds))
    pred_class = CLASS_NAMES[pred_idx]
    confidence = float(preds[pred_idx])

    st.success(f"**Prediction: {pred_class}**  ({confidence:.1%} confidence)")

    st.subheader("Confidence per class")
    probs = {cls: float(p) for cls, p in zip(CLASS_NAMES, preds)}
    st.bar_chart(probs)
else:
    st.info("Upload an image to get a prediction.")
