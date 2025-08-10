
import gradio as gr
import numpy as np
import cv2
from tensorflow.keras.models import load_model
import pickle

tumor_model = load_model("Densenet_BT_model.h5")             
validity_model = load_model("best_mri_model.h5")              

with open("onehot_encoder.pkl", "rb") as f:
    onehot_encoder = pickle.load(f)

def preprocess_image(img):
    img = cv2.resize(img, (224, 224))
    img = img / 255.0
    return np.expand_dims(img, axis=0)


def predict(image):

    image_rgb = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    preprocessed = preprocess_image(image_rgb)

    # Stage 1: Validity checking
    stage1_output = validity_model.predict(preprocessed)[0]

    # Case 1: Sigmoid output (single value)
    if len(stage1_output) == 1:
        is_mri = stage1_output[0] >= 0.7

    # Case 2: Softmax output (2 classes: [non-MRI, MRI])
    else:
        is_mri = np.argmax(stage1_output) == 1  # assuming class 1 is "MRI"

    if not is_mri:
        return "Invalid input image... Please upload a valid brain MRI scan."
    
    print("Stage 1 output:", stage1_output)



    # Stage 2: Tumor prediction
    preds = tumor_model.predict(preprocessed)
    predicted_index = np.argmax(preds)

    one_hot_vector = np.zeros(preds.shape[1])
    one_hot_vector[predicted_index] = 1
    pred_class = onehot_encoder.inverse_transform([one_hot_vector])[0]

    return f"Tumor Detected: {pred_class}"

interface = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="numpy"),
    outputs="text",
    title="Brain Tumor Detector",
    description="Upload an MRI scan. The system will first validate the image, then predict the tumor type."
)

interface.launch()
