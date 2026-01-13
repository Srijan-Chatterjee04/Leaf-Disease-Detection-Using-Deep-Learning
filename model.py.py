import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D
from tensorflow.keras.models import Model
from tensorflow.keras.preprocessing import image_dataset_from_directory
import numpy as np
import joblib
from sklearn.svm import SVC, OneClassSVM
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

DATASET_PATH = r"D:\A study on leaf disease detection using cnn\Dataset"
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 20

train_ds = image_dataset_from_directory(
    DATASET_PATH,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=True
)

class_names = train_ds.class_names
np.save("class_names.npy", class_names)



train_ds = train_ds.map(lambda x, y: (x / 255.0, y))


base_model = MobileNetV2(
    weights="imagenet",
    include_top=False,
    input_shape=(224, 224, 3)
)
base_model.trainable = False

x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(256, activation="relu")(x)
softmax_output = Dense(len(class_names), activation="softmax")(x)

cnn_model = Model(inputs=base_model.input, outputs=softmax_output)

cnn_model.compile(
    optimizer=tf.keras.optimizers.Adam(0.001),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

print("🔹 Training CNN for 20 epochs...")
cnn_model.fit(train_ds, epochs=EPOCHS)


feature_extractor = Model(
    inputs=cnn_model.input,
    outputs=cnn_model.layers[-2].output
)
feature_extractor.save("mobilenet_feature_extractor.h5")


X, y = [], []

for images, labels in train_ds:
    feats = feature_extractor.predict(images, verbose=0)
    X.append(feats)
    y.append(labels.numpy())

X = np.vstack(X)
y = np.concatenate(y)

healthy_features = X[y == 0]

healthy_detector = Pipeline([
    ("scaler", StandardScaler()),
    ("svm", OneClassSVM(kernel="rbf", nu=0.05))
])
healthy_detector.fit(healthy_features)
joblib.dump(healthy_detector, "healthy_detector.pkl")

svm_classifier = Pipeline([
    ("scaler", StandardScaler()),
    ("svm", SVC(kernel="rbf", probability=True))
])
svm_classifier.fit(X, y)
joblib.dump(svm_classifier, "svm_classifier.pkl")

print("✅ Training completed successfully")
print("Saved:")
print("- mobilenet_feature_extractor.h5")
print("- healthy_detector.pkl")
print("- svm_classifier.pkl")
print("- class_names.npy")


