from flask import Flask, render_template, request, jsonify
import os
import numpy as np
import tensorflow as tf
from PIL import Image
import io

app = Flask(__name__)

# Model Loading Logic [cite: 38]
MODEL_PATH = 'plant_model.h5'
model = None
if os.path.exists(MODEL_PATH):
    model = tf.keras.models.load_model(MODEL_PATH)

# Classes as per PlantVillage Dataset [cite: 36]
CLASSES = ['Tomato Early Blight', 'Potato Late Blight', 'Potato Early Blight', 'Healthy']

def get_treatment(disease):
    remedies = {
        'Tomato Early Blight': [
            "Use organic fungicides (e.g., copper sprays) [cite: 40]",
            "Remove infected leaves from plant base [cite: 40]",
            "Improve air circulation and plant spacing [cite: 40]",
            "Ensure drip irrigation to keep foliage dry [cite: 40]"
        ],
        'Healthy': ["No treatment needed. Keep maintaining soil health [cite: 40]"]
    }
    return remedies.get(disease, ["Consult local experts for chemical dosage [cite: 40]"])

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'})
    
    file = request.files['file']
    
    # AI Processing [cite: 37]
    if model:
        img = Image.open(io.BytesIO(file.read())).convert('RGB').resize((224, 224))
        img_array = np.array(img) / 255.0
        img_array = np.expand_dims(img_array, axis=0)
        prediction = model.predict(img_array)
        disease = CLASSES[np.argmax(prediction)]
        confidence = f"{np.max(prediction)*100:.1f}%"
    else:
        # Mock Data if model file is missing for demo [cite: 39]
        disease = "Tomato Early Blight"
        confidence = "96.4%"

    return jsonify({
        'disease': disease,
        'confidence': confidence,
        'remedies': get_treatment(disease)
    })

if __name__ == '__main__':
    app.run(debug=True, port=5000)