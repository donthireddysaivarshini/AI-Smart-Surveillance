import cv2
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array

# Load trained model
model = load_model("activity_classifier.h5")
IMG_SIZE = (64, 64)

# Open camera
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("❌ Error: Could not open camera.")
    exit()

print("✅ Camera started. Press 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        print("❌ Failed to capture frame.")
        break

    # Preprocess the frame
    resized = cv2.resize(frame, IMG_SIZE)
    normalized = resized.astype("float32") / 255.0
    input_image = np.expand_dims(img_to_array(normalized), axis=0)

    # Predict
    prediction = model.predict(input_image)[0][0]
    print(f"Prediction Score: {prediction:.4f}")

    if prediction <0.2:
        label = "Normal"
        color = (0, 255, 255)
    else:
        label = "Anamoly"
        color = (0, 0, 255)

    # Display label
    cv2.putText(frame, f"Status: {label}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
    cv2.imshow("Activity Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Cleanup
cap.release()
cv2.destroyAllWindows()
print("🛑 Camera stopped.")
