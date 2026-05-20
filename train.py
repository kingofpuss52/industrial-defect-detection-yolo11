from ultralytics import YOLO
import os

# konfigurasi path folder project
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# konfigurasi path file yaml, sesuaikan dengan direktori masing-masing
yaml_path = os.path.join(BASE_DIR, "dataset", "data.yaml")

def main():
  if not os.path.exists(yaml_path):
    print(f"Error: File konfigurasi tidak ditemukan di {os.path.abspath(yaml_path)}")
    print("Pastikan kamu sudah menjalankan 'prepare_dataset.py' terlebih dahulu!")
    return
  
  # load YOLO
  model = YOLO("yolo11n.pt")
  
  print("Memulai proses training...")
  
  # jalankan training
  model.train(
    data=os.path.abspath(yaml_path),
    epochs=50,
    imgsz=640,
    batch=8, # sesuaikan dengan kapasitasi VRAM
    workers=2,
    project="Automated Visual Inspection",
    name="yolo11_visual_inspect_v",
    plots=True
  )
  
  print("Training Selesai. Hasil disimpan pada folder Automated Visual Inspection/")
  
if __name__ == "__main__":
  main()