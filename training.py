import os
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.optimizers import Adam
from keras.callbacks import ReduceLROnPlateau, EarlyStopping, ModelCheckpoint
from sklearn.model_selection import KFold
from sklearn.metrics import classification_report
import json
import matplotlib.pyplot as plt

# File paths
MODEL_PATH = "C:/RESEARCH PROJECT/MODEL/10weedwithpipelineequal"
LABEL_MAP_PATH = "C:/RESEARCH PROJECT/MODEL/label_map_equal.json"

# Step 1: Data Preprocessing
def load_and_preprocess_images(data_dirs, img_size=(224, 224)):
    images, labels = [], []
    for data_dir in data_dirs:
        for label in os.listdir(data_dir):
            label_path = os.path.join(data_dir, label)
            if os.path.isdir(label_path):
                for image_file in os.listdir(label_path):
                    img_path = os.path.join(label_path, image_file)
                    img = cv2.imread(img_path)
                    if img is None:
                        print(f"Warning: Failed to load image {img_path}. Skipping...")
                        continue
                    img = cv2.resize(img, img_size)
                    images.append(img)
                    labels.append(label)

    images = np.array(images) / 255.0
    labels = np.array(labels)
    return images, labels

# Load dataset
data_dirs = [
    r"C:/RESEARCH PROJECT/DATASETS/first batch/Cyperus Rotundus",
    r"C:/RESEARCH PROJECT/DATASETS/first batch/Cypherus Difformis",
    r"C:/RESEARCH PROJECT/DATASETS/first batch/Cypherus Iria",
    r"C:/RESEARCH PROJECT/DATASETS/first batch/Echinochloa crus-galli",
    r"C:/RESEARCH PROJECT/DATASETS/first batch/Leptochloa Chinensis",
    r"C:/RESEARCH PROJECT/DATASETS/first batch/Ludwigia Octalvis",
    r"C:/RESEARCH PROJECT/DATASETS/first batch/Pistia stratiotes",
    r"C:/RESEARCH PROJECT/DATASETS/first batch/Sphenoclea zeylanica",
    r"C:/RESEARCH PROJECT/DATASETS/first batch/Fimbristylis littoralis"
]


actual_images, actual_labels = load_and_preprocess_images(data_dirs)

# Encode labels
label_map = {label: idx for idx, label in enumerate(np.unique(actual_labels))}
encoded_labels = np.array([label_map[label] for label in actual_labels])


# Step 1: Data Generator with Sample Weights
def data_generator(X, y, class_weights):
    for image, label in zip(X, y):
        sample_weight = class_weights[label]
        yield image, label, sample_weight

# Step 3: Class Weights Calculation
def calculate_class_weights(y_train):
    class_counts = np.bincount(y_train)
    total_samples = len(y_train)
    num_classes = len(np.unique(y_train))
    class_weights = {i: total_samples / (num_classes * count) for i, count in enumerate(class_counts)}
    return class_weights

# K-Fold Cross-Validation
kf = KFold(n_splits=5, shuffle=True, random_state=42)

fold = 1
for train_idx, val_idx in kf.split(actual_images):
    print(f"\nTraining on fold {fold}...")
    X_train, X_val = actual_images[train_idx], actual_images[val_idx]
    y_train, y_val = encoded_labels[train_idx], encoded_labels[val_idx]

    # Calculate class weights
    class_weights = calculate_class_weights(y_train)

    # Custom dataset with sample weights
    train_data_gen = tf.data.Dataset.from_generator(
        lambda: data_generator(X_train, y_train, class_weights),
        output_signature=(
            tf.TensorSpec(shape=(224, 224, 3), dtype=tf.float32),  # Image
            tf.TensorSpec(shape=(), dtype=tf.int64),               # Label
            tf.TensorSpec(shape=(), dtype=tf.float32)              # Sample Weight
        )
    ).batch(32).prefetch(tf.data.AUTOTUNE)

    # Model - MobileNetV2
    base_model = MobileNetV2(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
    for layer in base_model.layers[:-20]:
        layer.trainable = False

    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dense(256, activation='relu')(x)
    x = Dropout(0.5)(x)
    predictions = Dense(len(label_map), activation='softmax')(x)

    model = Model(inputs=base_model.input, outputs=predictions)

    # Callbacks
    lr_scheduler = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, verbose=1)
    early_stopping = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
    checkpoint = ModelCheckpoint(f"{MODEL_PATH}_fold{fold}.weights.h5", save_best_only=True, save_weights_only=True)

    model.compile(optimizer=Adam(learning_rate=0.001), loss='sparse_categorical_crossentropy', metrics=['accuracy'])

    # Step 4: Train the Model (with sample weights)
    history = model.fit(
        train_data_gen,
        epochs=20,
        validation_data=(X_val, y_val),
        callbacks=[lr_scheduler, early_stopping, checkpoint]
    )

    # Save final model in .h5 format after all folds
    if fold == 5:
        model.save(f"{MODEL_PATH}.h5")
        print(f"Final model saved to {MODEL_PATH}.h5")

    fold += 1

# Step 5: Evaluate Model
loss, accuracy = model.evaluate(X_val, y_val)
print("Final Test Accuracy:", accuracy)

# Step 6: Predictions
y_pred = np.argmax(model.predict(X_val), axis=-1)
print(classification_report(y_val, y_pred, target_names=list(label_map.keys())))
