import os
import streamlit as st
import cv2
import numpy as np
import pandas as pd
import glob
from ultralytics import YOLO

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
EXPERIMENT_PARENT_DIR = os.path.join(BASE_DIR, "Automated Visual Inspection")

def get_latest_model_path(parent_dir):
    """
    Fungsi untuk mencari folder training terakhir secara otomatis berdasarkan waktu modifikasi folder (latest modified)
    """
    if not os.path.exists(parent_dir):
        return None
        
    # Cari semua subfolder yang polanya mirip 'yolo11_visual_inspect_v*'
    search_pattern = os.path.join(parent_dir, "yolo11_visual_inspect_v*")
    folders = glob.glob(search_pattern)
    
    if not folders:
        return None
        
    # Urutkan folder berdasarkan waktu modifikasi terakhir (paling baru di akhir)
    folders.sort(key=os.path.getmtime)
    latest_folder = folders[-1] # Mengambil folder terakhir dari list
    
    # Susun path lengkap menuju file best.pt di dalam folder terakhir tersebut
    best_pt_path = os.path.join(latest_folder, "weights", "best.pt")
    return best_pt_path

# Ambil path model terbaik secara otomatis
DEFAULT_MODEL_PATH = get_latest_model_path(EXPERIMENT_PARENT_DIR)

# Jika folder induk atau folder versi tidak ketemu, buat fallback ke path statis aman
if DEFAULT_MODEL_PATH is None:
    DEFAULT_MODEL_PATH = os.path.join(EXPERIMENT_PARENT_DIR, "yolo11_visual_inspect_v15", "weights", "best.pt")

# konfigurasi halaman web
st.set_page_config(
  page_title="Industrial Defect Detection",
  page_icon="🏭",
  layout="centered"
)

# cache model agar tidak diload berulang kali 
@st.cache_resource
def load_model(path):
  if path and os.path.exists(path):
    return YOLO(path)
  
  return None

model = load_model(DEFAULT_MODEL_PATH)

# tampilan halaman web
st.title("Automated Visual Inspection System")
st.write("Aplikasi Web berbasis Computer Vision (YOLO11) untuk mendeteksi cacat pada permukaan baja secara otomatis.")
st.markdown("---")

# cek file model
if model is None:
  st.warning("Model gagal dimuat. Pastikan file best.pt ada di folder yang benar.")
  custom_path = st.text_input("Masukkan Path file 'best.pt' kamu secara manual di sini:")
  if custom_path:
    model = load_model(custom_path)
  
else:
  active_folder = os.path.basename(os.path.dirname(os.path.dirname(DEFAULT_MODEL_PATH)))
  st.info(f"Menggunakan Model Terbaik dari Percobaan Terakhir: `{active_folder}`")
  
  # upload gambar uji
  uploaded_file = st.file_uploader(
    "Unggah gambar permukaan baja (format: .jpg, .jpeg, .png)",
    type=["jpg", "jpeg", "png"]
  )
  
  if uploaded_file:
    # konversi file dari RGB menjadi channel default opencv = BGR
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    img = cv2.imdecode(file_bytes, 1)
    
    # simpan backup gambar asli untuk ditampilkan nanti
    img_original = img.copy()
    
    # buat slider untuk mengatur nilai confidence secara real-time
    conf_slider = st.slider(
      "Atur tingkat confidence model",
      min_value=0.01,
      max_value=1.0,
      value=0.15,
      step=0.01
    )
    
    # lakukan prediksi
    results = model(img, conf=conf_slider)
    
    # list kelas
    classes = ["crazing", "inclusion", "patches", "pitted_surface", "rolled-in_scale", "scratches"]
    
    defected_counts = {cls: 0 for cls in classes}
    
    
    # list warna kotak tiap kelas
    class_colors = {
      'crazing': (0, 0, 255), # merah
      'inclusion': (255, 0, 0), # biru
      'patches': (0, 255, 0), # hijau
      'pitted_surface': (0, 255, 255), # kuning
      'rolled-in_scale': (255, 0, 255), # magenta
      'scratches': (255, 255, 0) # cyan
    }
    
    # buat iterasi hasil deteksi dan gambar box 
    detected_instances = 0
    
    for result in results:
      boxes = result.boxes
      
      for box in boxes:
        # ambil koordinat pixel (x1, y1 = kiri atas) (x2, y2 = kanan bawah)
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        
        # ambil nilai confidence dan class id
        conf = float(box.conf[0])
        cls_id = int(box.cls[0])
        class_names = model.names[cls_id]
        
        if class_names in defected_counts:
          defected_counts[class_names] += 1
        
        # cari kelas yang cocok dari dict class_color
        color = class_colors.get(class_names, (127, 127, 127))
        
        # gambar bounding box dari hasil prediksi
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        
        # buat teks label
        label = f"{class_names} {conf*100:.1f}"
        
        # tulis teks label di atas kotak bounding box
        cv2.putText(img, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        
        detected_instances += 1
        
    # tampilkan hasil deteksi di halaman web
    st.success(f"Selesai! Menemukan {detected_instances} objek cacat pada gambar.")
    
    # tampilkan perbandingan 2 gambar
    col1, col2 = st.columns(2)
    
    with col1:
      st.subheader("Gambar Asli")
      
      # konversi dari BGR ke RGB agar bisa ditampilkan di streamlit
      st.image(cv2.cvtColor(img_original, cv2.COLOR_BGR2RGB), use_container_width=True)
      
    with col2:
      st.subheader("Hasil Prediksi")
      st.image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), use_container_width=True)
      
    st.markdown("---")
    
    # konversi dict defected counts menjadi dataframe 
    df_summary = pd.DataFrame(list(defected_counts.items()), columns=['Jenis Cacat (Defect Type)', 'Total Terdeteksi (Quantity)'])
    
    # urutkan berdasarkan jumlah terbanyak
    df_summary = df_summary.sort_values(by='Total Terdeteksi (Quantity)', ascending=False).reset_index(drop=True)
    
    # tampilkan hasil dataframe dalam bentuk tabel
    st.table(df_summary)