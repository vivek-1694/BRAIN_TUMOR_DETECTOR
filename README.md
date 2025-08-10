#  Brain Tumor Detector

This web app first verifies whether the uploaded image is a valid MRI scan. If it is, it uses a DenseNet-based deep learning model to detect the type of brain tumor.

The model is trained on a curated dataset of MRI scans representing different tumor types.

##  How to Use
1. Upload an MRI image.
2. The app verifies if the image is a valid MRI scan.
3. If it's not an MRI, you'll be prompted to upload a valid scan.
4. If it's valid, the model predicts the tumor class.
5. The result will be displayed below the image.

##  Built With
- TensorFlow & Keras
- Gradio (for the web UI)
- Scikit-learn OneHotEncoder for label decoding



> 👨‍💻 Built by **Viveka Vardhan Akula**
