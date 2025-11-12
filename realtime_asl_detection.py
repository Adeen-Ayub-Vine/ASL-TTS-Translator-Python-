import cv2
import numpy as np
import time
import threading
import pyttsx3
import mediapipe as mp
from collections import Counter
import queue

# -------------------
# TTS
# -------------------
engine = pyttsx3.init()
speech_queue = queue.Queue()

def tts_worker():
    while True:
        text = speech_queue.get()
        if text is None:
            break  # Stop signal
        engine.say(text)
        engine.runAndWait()
        speech_queue.task_done()

# Start TTS thread
threading.Thread(target=tts_worker, daemon=True).start()

def speak(text):
    speech_queue.put(text)

# -------------------
# Real-time ASL detection with smoothing
# -------------------
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

def start_realtime_detection(model, classes, img_size, confidence_threshold=0.7, buffer_size=5):
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌ Cannot access webcam!")
        return

    predicted_text = ""
    last_prediction_time = time.time()
    last_label = ""
    pause_time = 1.0  # seconds to consider word boundary

    prediction_buffer = []

    with mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=0.6,
        min_tracking_confidence=0.6
    ) as hands:

        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame = cv2.flip(frame, 1)
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(rgb_frame)
            h, w, _ = frame.shape
            roi = None

            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    x_min = int(min([lm.x for lm in hand_landmarks.landmark]) * w) - 20
                    y_min = int(min([lm.y for lm in hand_landmarks.landmark]) * h) - 20
                    x_max = int(max([lm.x for lm in hand_landmarks.landmark]) * w) + 20
                    y_max = int(max([lm.y for lm in hand_landmarks.landmark]) * h) + 20
                    x_min, y_min = max(x_min, 0), max(y_min, 0)
                    x_max, y_max = min(x_max, w), min(y_max, h)
                    roi = frame[y_min:y_max, x_min:x_max]
                    mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            current_time = time.time()

            if roi is not None and roi.size > 0:
                img = cv2.resize(roi, (img_size, img_size))
                img = np.expand_dims(img, axis=0) / 255.0
                pred = model.predict(img, verbose=0)[0]
                class_index = np.argmax(pred)
                class_name = classes[class_index]
                confidence = pred[class_index]

                if confidence > confidence_threshold:
                    # Add prediction to buffer
                    prediction_buffer.append(class_name)
                    if len(prediction_buffer) > buffer_size:
                        prediction_buffer.pop(0)

                    # Get the most frequent prediction in buffer
                    stable_label = Counter(prediction_buffer).most_common(1)[0][0]

                    # Only append and speak if label is stable and changed
                    if stable_label != last_label or (current_time - last_prediction_time) > 1.0:
                        predicted_text += stable_label
                        last_label = stable_label
                        last_prediction_time = current_time
                        print(f"🖐️ Detected: {stable_label} ({confidence:.2f})")
                        speak(stable_label)

                    cv2.putText(frame, f"Prediction: {stable_label} ({confidence:.2f})", (10,50),
                                cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,255), 2)

            else:
                cv2.putText(frame, "Show hand to camera", (10,50),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
                # Speak the word if hand not visible for pause_time
                if predicted_text and (current_time - last_prediction_time) > pause_time:
                    print(f"📝 Word: {predicted_text}")
                    speak(predicted_text)
                    predicted_text = ""
                    last_label = ""
                    prediction_buffer.clear()  # clear buffer when hand disappears

            cv2.putText(frame, f"Text: {predicted_text}", (10,450),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,255), 2)

            cv2.imshow("ASL Translator", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                speech_queue.put(None)  # Stop signal
                break

    cap.release()
    cv2.destroyAllWindows()
    print("✅ Detection stopped.")
