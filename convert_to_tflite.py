import tensorflow as tf

# Load the trained Keras model
model = tf.keras.models.load_model("models/brain_tumor_model.keras")

# Create the converter
converter = tf.lite.TFLiteConverter.from_keras_model(model)

# optimize for size
converter.optimizations = [tf.lite.Optimize.DEFAULT]

# Convert the model
tflite_model = converter.convert()

# Save it
with open("models/brain_tumor_model.tflite", "wb") as f:
    f.write(tflite_model)

print("TensorFlow Lite model saved successfully!")