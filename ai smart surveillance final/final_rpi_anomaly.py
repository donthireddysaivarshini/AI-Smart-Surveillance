# final_rpi_anomaly.py
import cv2
import numpy as np
import time
import RPi.GPIO as GPIO
from PIL import Image
import tflite_runtime.interpreter as tflite

# --- Buzzer Setup ---
BUZZER_PIN = 17
GPIO.setmode(GPIO.BCM)
GPIO.setup(BUZZER_PIN, GPIO.OUT)

# --- Load TFLite Model ---
interpreter = tflite.Interpreter(model_path="activity_classifier.tflite")
interpreter.allocate_tensors()
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()
IMG_SIZE = (64, 64)

# --- Open Pi Camera ---
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("❌ Cannot open Pi camera")
    exit()

print("✅ Camera started. Press 'q' to quit.")

try:
    while True:
        ret, frame = cap.read()
        if not ret:
            print("❌ Failed to read frame.")
            break

        # Preprocess image
        image = cv2.resize(frame, IMG_SIZE)
        image = image.astype("float32") / 255.0
        image = np.expand_dims(image, axis=0)

        # Set input and run inference
        interpreter.set_tensor(input_details[0]['index'], image)
        interpreter.invoke()
        prediction = interpreter.get_tensor(output_details[0]['index'])[0][0]

        # Decide label and buzzer
        if prediction < 0.2:
            label = "Normal"
            color = (0, 255, 0)
            GPIO.output(BUZZER_PIN, GPIO.LOW)  # Buzzer OFF
        else:
            label = "Anomaly"
            color = (0, 0, 255)
            GPIO.output(BUZZER_PIN, GPIO.HIGH)  # Buzzer ON
            time.sleep(0.2)
            GPIO.output(BUZZER_PIN, GPIO.LOW)

        # Display result
        cv2.putText(frame, f"Status: {label}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
        cv2.imshow("Anomaly Detection", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

except KeyboardInterrupt:
    print("🛑 Interrupted by user")

finally:
    cap.release()
    cv2.destroyAllWindows()
    GPIO.cleanup()
    print("✅ Camera closed, GPIO cleaned up")
