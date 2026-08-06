from flask import Flask, render_template, request, send_from_directory
import tensorflow as tf
from keras.preprocessing.image import load_img, img_to_array
import numpy as np
import os

# Create app
app = Flask(__name__)

# Load TensorFlow Lite model
interpreter = tf.lite.Interpreter(model_path="models/brain_tumor_model.tflite")
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

class_labels = [
    'Glioma Tumor',
    'Meningioma Tumor',
    'No Tumor',
    'Pituitary Tumor'
]

# Upload folder
UPLOAD_FOLDER = "./uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER


def predict_tumor(image_path):
    IMAGE_SIZE = (128, 128)

    img = load_img(image_path, target_size=IMAGE_SIZE)
    img_array = img_to_array(img).astype(np.float32)
    img_array = img_array / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    interpreter.set_tensor(input_details[0]["index"], img_array)
    interpreter.invoke()

    predictions = interpreter.get_tensor(output_details[0]["index"])

    predicted_class_index = np.argmax(predictions[0])
    confidence_score = float(np.max(predictions[0]))

    if class_labels[predicted_class_index] == "No Tumor":
        return "No Tumor Detected", confidence_score
    else:
        return f"Tumor: {class_labels[predicted_class_index]} Detected", confidence_score


@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        file = request.files["file"]

        if file:
            file_location = os.path.join(
                app.config["UPLOAD_FOLDER"],
                file.filename
            )

            file.save(file_location)

            result, confidence = predict_tumor(file_location)

            return render_template(
                "index.html",
                result=result,
                confidence=f"{confidence*100:.2f}%",
                file_path=f"/uploads/{file.filename}"
            )

    return render_template("index.html", result=None)


@app.route("/uploads/<filename>")
def get_uploaded_file(filename):
    return send_from_directory(app.config["UPLOAD_FOLDER"], filename)


if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 5000))
    )