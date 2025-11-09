import os
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
import matplotlib.pyplot as plt

# Step 1: Data Preprocessing
# Function to load and preprocess images
def load_and_preprocess_images(data_dirs, img_size=(224, 224)):
    images = []
    labels = []
    for data_dir in data_dirs:
        for label in os.listdir(data_dir):
            label_path = os.path.join(data_dir, label)
            if os.path.isdir(label_path):
                for image_file in os.listdir(label_path):
                    img_path = os.path.join(label_path, image_file)
                    img = cv2.imread(img_path)
                    if img is not None:
                        img = cv2.resize(img, img_size)
                        images.append(img)
                        labels.append(label)
    images = np.array(images) / 255.0  
    labels = np.array(labels)
    return images, labels

# Step 2: Prepare dataset folder structure and load data
data_dirs = [
    r"C:\RESEARCH PROJECT\DATASETS\first batch\Pistia stratiotes",
    r"C:\RESEARCH PROJECT\DATASETS\first batch\Fimbristylis littoralis",
    r"C:\RESEARCH PROJECT\DATASETS\first batch\Sphenoclea zeylanica",
    r"C:\RESEARCH PROJECT\DATASETS\first batch\Echinochloa crus-galli",
    r"C:\RESEARCH PROJECT\DATASETS\first batch\Cypherus Difformis"
]

actual_images, actual_labels = load_and_preprocess_images(data_dirs)

# Encode labels to integers
label_map = {label: idx for idx, label in enumerate(np.unique(actual_labels))}
encoded_labels = np.array([label_map[label] for label in actual_labels])

# Split the data
X_train, X_test, y_train, y_test = train_test_split(actual_images, encoded_labels, test_size=0.2, random_state=42)

# Step 3: Data augmentation for training data
data_gen = ImageDataGenerator(
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True
)
train_data_gen = data_gen.flow(X_train, y_train, batch_size=32)

# Step 4: Model - MobileNetV2
base_model = MobileNetV2(weights='imagenet', include_top=False, input_shape=(224, 224, 3))

# Freeze base model layers
for layer in base_model.layers:
    layer.trainable = False

# Add custom layers
x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(128, activation='relu')(x)
x = Dropout(0.5)(x)
predictions = Dense(len(label_map), activation='softmax')(x)

model = Model(inputs=base_model.input, outputs=predictions)
model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

# Step 5: Train the model
history = model.fit(train_data_gen, epochs=10, validation_data=(X_test, y_test))

# Step 6: Evaluate and Test
loss, accuracy = model.evaluate(X_test, y_test)
print("Test Accuracy:", accuracy)

y_pred = np.argmax(model.predict(X_test), axis=-1)
print(classification_report(y_test, y_pred, target_names=label_map.keys()))

# Live Camera Feed from Phone and Display Accuracy
stream_url = "http://192.168.5.45:4747/video"  

cap = cv2.VideoCapture(stream_url)

if not cap.isOpened():
    print("Error: Could not open video stream")
    exit()

print("Press 'q' to exit camera feed.")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Error: Failed to capture frame")
        break

    img_resized = cv2.resize(frame, (224, 224)) / 255.0
    img_resized = np.expand_dims(img_resized, axis=0)
    prediction = model.predict(img_resized)
    predicted_label_index = np.argmax(prediction)
    predicted_label = list(label_map.keys())[predicted_label_index]

    # Display prediction
    cv2.putText(frame, f"Prediction: {predicted_label}", (10, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
    cv2.imshow("Phone Camera Stream", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release the video capture and close all OpenCV windows
cap.release()
cv2.destroyAllWindows()

# Plot training history
plt.figure(figsize=(12, 6))
plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.legend()
plt.title('Training vs Validation Accuracy')

plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.legend()
plt.title('Training vs Validation Loss')

plt.show()
