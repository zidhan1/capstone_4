import streamlit as st
from ultralytics import YOLO
import supervision as sv
import numpy as np
from PIL import Image
from collections import Counter


st.header("Construction Object Detection", divider="gray")

selectPage = st.sidebar.selectbox(
    "Select Page",
    ("Object Detection")
)

# Using "with" notation
with st.sidebar:
    choosenModel = st.radio(
        "Choose Model",
        ("YOLO")
    )

selectVersion = st.sidebar.selectbox(
    "Select Version",
    ("yolov8n", "yolo26n")
)

uploaded_file = st.file_uploader(
    "Upload image", accept_multiple_files=False, type=["jpg", "jpeg", "webp", "png"], max_upload_size=10
)

# Model Version
model = YOLO('./yolo_v8n_trained.pt')
if selectVersion == "yolov8n":
    model = model
else:
    model = YOLO('./yolo26n_trained.pt')

# Nama-nama objek
class_name = model.names

with st.spinner("Wait for it...", show_time=True):
    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        image_array = np.array(image)

        # Jalankan Prediction
        results = model(image_array)
        result = results[0]

        # Ekstrak detections dari YOLO
        detections = sv.Detections.from_ultralytics(results[0])

        # Annotator bounding box
        annotator = sv.BoxAnnotator()
        annotated_image = annotator.annotate(scene=image_array.copy(), detections=detections)
        label_annotator = sv.LabelAnnotator()
        annotated_image = label_annotator.annotate(scene=Image.fromarray(annotated_image), detections=detections)
        annotated_image = np.array(annotated_image)

        # Tampilkan Hasil
        st.image(annotated_image)

        # Get class IDs dari objek terdeteksi
        class_ids = result.boxes.cls.cpu().numpy()
        confidences = result.boxes.conf.cpu().numpy()

        detected_objects = [class_name[int(cls_id)] for cls_id in class_ids]

        object_counts = Counter(detected_objects)
        st.title("Object detected:")
        for obj_name, count in object_counts.items():
            st.write(f"{obj_name}: {count}")