import streamlit as st
import cv2
import numpy as np
import tensorflow as tf
from ultralytics import YOLO
import tempfile
import os


@st.cache_resource
def load_models():
    cnn_model = tf.keras.models.load_model(r"D:\\project\\drone\\notebooks\\cnn_efficientnetb0.keras")
    with open(r"D:\\project\\drone\\notebooks\\class_names.txt", "r") as f:
        class_names = f.read().splitlines()
    yolo_model = YOLO(r"notebooks/runs/detect/train20/weights/best.pt")
    return cnn_model, class_names, yolo_model

cnn_model, class_names, yolo_model = load_models()



def classify_patch(img_patch):
    img_patch = cv2.cvtColor(img_patch, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img_patch, (224, 224))
    img_resized = tf.keras.applications.resnet.preprocess_input(img_resized)
    img_resized = np.expand_dims(img_resized, axis=0)

    preds = cnn_model.predict(img_resized, verbose=0)
    class_id = np.argmax(preds)
    confidence = preds[0][class_id]
    return class_names[class_id], confidence



def process_image(image):
    results = yolo_model.predict(image, verbose=False)
    found = False
    for r in results:
        for box in r.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            roi = image[y1:y2, x1:x2]
            if roi.size > 0:
                found = True
                label, conf = classify_patch(roi)
                cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(image, f"{label} ({conf:.2f})",
                            (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX,
                            0.7, (0, 255, 0), 2)
    return image, found



def process_video(input_path, output_path):
    cap = cv2.VideoCapture(input_path)

    fourcc = cv2.VideoWriter_fourcc(*"XVID")
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width, height = int(cap.get(3)), int(cap.get(4))
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    locked_label = None
    locked_conf = 0.0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        results = yolo_model.predict(frame, verbose=False)
        for r in results:
            for box in r.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                roi = frame[y1:y2, x1:x2]

                if roi.size > 0:
                    label, conf = classify_patch(roi)

                    
                    if locked_label is None:
                        locked_label, locked_conf = label, conf

                    final_label, final_conf = locked_label, locked_conf

                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(frame, f"{final_label} ({final_conf:.2f})",
                                (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX,
                                0.7, (0, 255, 0), 2)

        out.write(frame)

    cap.release()
    out.release()
    return output_path



st.title("🚀 Drone vs Bird Detection")

option = st.radio("  :", ["📷 image", "🎥 video"])

if option == "📷 image":
    uploaded_img = st.file_uploader(" image (jpg, jpeg, png)", type=["jpg", "jpeg", "png"])
    if uploaded_img is not None:
        file_bytes = np.asarray(bytearray(uploaded_img.read()), dtype=np.uint8)
        img = cv2.imdecode(file_bytes, 1)

        processed_img, found = process_image(img)

        if found:
            st.image(cv2.cvtColor(processed_img, cv2.COLOR_BGR2RGB), caption="✅ ", use_column_width=True)
        else:
            st.error("❌")



elif option == "🎥 video":
    uploaded_file = st.file_uploader("📂 add video (mp4, avi, mov)", type=["mp4", "avi", "mov"])
    if uploaded_file is not None:
        tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
        tfile.write(uploaded_file.read())

        output_path = os.path.join(tempfile.gettempdir(), "output_locked.avi")
        with st.spinner("⏳ wait ..."):
            result_path = process_video(tfile.name, output_path)

        st.success("")
        st.video(result_path)

        with open(result_path, "rb") as f:
            st.download_button("⬇️ download ", f, file_name="output_locked.avi")
