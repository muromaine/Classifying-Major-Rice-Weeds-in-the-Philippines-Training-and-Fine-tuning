import cv2
import numpy as np
import tensorflow as tf
import json

# Load TFLite model
MODEL_PATH = "C:/RESEARCH PROJECT/MODEL/10weedwithpipelinetrial4.tflite"
LABEL_MAP_PATH = "C:/RESEARCH PROJECT/MODEL/label_maptry4.json"

# Load label map
with open(LABEL_MAP_PATH, 'r') as f:
    label_map = json.load(f)
# Reverse map: index -> label
index_to_label = {v: k for k, v in label_map.items()}

# Load TFLite model
interpreter = tf.lite.Interpreter(model_path=MODEL_PATH)
interpreter.allocate_tensors()

# Get input and output tensors
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

# Input image size
input_shape = input_details[0]['shape'][1:3]  # (224, 224)

def preprocess(image):
    image = cv2.resize(image, (input_shape[1], input_shape[0]))
    image = image.astype(np.float32) / 255.0  # Normalize
    return np.expand_dims(image, axis=0)  # Add batch dimension

def predict(image):
    input_data = preprocess(image)
    interpreter.set_tensor(input_details[0]['index'], input_data)
    interpreter.invoke()
    output_data = interpreter.get_tensor(output_details[0]['index'])[0]

    pred_idx = np.argmax(output_data)
    confidence = output_data[pred_idx] * 100
    predicted_label = index_to_label[pred_idx]
    return predicted_label, confidence

# Start webcam
cap = cv2.VideoCapture(0)
print("Press 'q' to capture image and predict.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    cv2.imshow("Live Camera - Press 'q' to Predict", frame)

    key = cv2.waitKey(1)
    if key & 0xFF == ord('q'):
        # Take snapshot and predict
        predicted_label, confidence = predict(frame)

        # Show prediction
        text = f"{predicted_label} ({confidence:.2f}%)"
        result_img = frame.copy()
        cv2.putText(result_img, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 
            1, (139, 0, 0), 2, cv2.LINE_AA)
        cv2.imshow("Prediction", result_img)

        # Save snapshot (optional)
        # cv2.imwrite("snapshot.jpg", frame)

        # Wait for a key press to close prediction window
        print("Prediction:", text)
        cv2.waitKey(0)
        break

cap.release()
cv2.destroyAllWindows()
