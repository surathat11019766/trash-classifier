import streamlit as st
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
from PIL import Image

# --- โหลดโมเดล ---
model = load_model("trash_classifier_3class.h5")
classes = ['Organic', 'General', 'Recycle']

st.title("เว็บแอปแยกประเภทขยะ 🗑️")
st.write("ถ่ายรูปขยะจากกล้องหรืออัปโหลดรูป แล้วระบบจะบอกประเภทให้ทันที")

# --- กล้องมือถือ / webcam ---
img_file_buffer = st.camera_input("ถ่ายรูปขยะ")

# --- อัปโหลดรูปเป็นทางเลือก ---
uploaded_file = st.file_uploader("หรือเลือกไฟล์รูปภาพ", type=["jpg", "png", "jpeg"])

# ใช้รูปจากกล้องถ่ายก่อน ถ้าไม่มีค่อยใช้ไฟล์อัปโหลด
img = None
if img_file_buffer is not None:
    img = Image.open(img_file_buffer)
elif uploaded_file is not None:
    img = Image.open(uploaded_file)

if img is not None:
    st.image(img, caption="รูปขยะ", use_column_width=True)

    # --- เตรียมรูปสำหรับโมเดล ---
    img = img.resize((224, 224))
    x = image.img_to_array(img)
    x = np.expand_dims(x, axis=0) / 255.0

    # --- ทำนาย ---
    pred = model.predict(x)
    class_idx = np.argmax(pred)
    st.success(f"ประเภทขยะ: {classes[class_idx]}")
