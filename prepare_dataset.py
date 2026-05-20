import os
import xml.etree.ElementTree as ET
import argparse

# list kelas dari dataset
classes = ["crazing", "inclusion", "patches", "pitted_surface", "rolled-in_scale", "scratches"]

# ubah ukuran koordinat dari xml ke format YOLO
def convert_coordinates(size, box):
  """
  Mengubah koordinat Pascal VOC atau .xml (xmin, ymin, xmax, ymax) menjadi format YOLO atau .txt (x, y, w, h)
  """
  
  dw = 1.0 / size[0]
  dh = 1.0 / size[1]
  x = (box[0] + box[1]) / 2.0
  y = (box[2] + box[3]) / 2.0
  w = box[1] - box[0]
  h = box[3] - box[2]
  
  return (x * dw, y * dh, w * dw, h * dh)

# convert dari xml ke txt
def xml_to_txt(base_dir, split_names):
  """
  Fungsi utama untuk memproses konversi dari XML ke TXT
  """
  
  annot_dir = os.path.join(base_dir, split_names, "annotations")
  images_dir = os.path.join(base_dir, split_names, "images")
  label_dir = os.path.join(base_dir, split_names, "labels")
  
  if not os.path.exists(images_dir):
    print(f"Peringatan: Folder images '{split_names}' tidak ditemukan di {images_dir}. Melewati proses.")
    return
      
  print(f"Melakukan konversi dari file .xml ke .txt untuk folder {split_names}...")
  
  counter = 0
  repaired_boxes = 0
  dropped_boxes = 0
  
  for root_dir, dirs, files in os.walk(images_dir):
    for file in files:
      # jika terdapat file yang tidak dalam format gambar, abaikan
      if not file.endswith(('.jpg', '.jpeg', '.png', '.bmp')):
        continue
      
      # ambil nama dasar file (seperti 'crazing_1')
      base_name = os.path.splitext(file)[0]
      
      # cari file .xml di folder annotations
      xml_file = base_name + ".xml"
      xml_path = os.path.join(annot_dir, xml_file)
      
      # jika filenya ada yang tidak punya pasangan dari gambarnya, lewati
      if not os.path.exists(xml_path):
        continue
      
      # ambil nama subfolder dari folder images
      rel_path = os.path.relpath(root_dir, images_dir)
      
      # tentukan folder tujuan label: samakan dengan struktur folder images
      target_label_dir = label_dir if rel_path == "." else os.path.join(label_dir, rel_path)
      
      os.makedirs(target_label_dir, exist_ok=True)
      
      # setup path file .txt hasil konversi
      txt_path = os.path.join(target_label_dir, base_name + ".txt")
      
      # mulai parsing xml
      tree = ET.parse(xml_path)
      root = tree.getroot()
      
      # ambil ukuran asli dari file xml
      size = root.find('size')
      w_img = int(size.find('width').text)
      h_img = int(size.find('height').text)
      
      valid_lines = []
      
      for obj in root.iter('object'):
        cls_names = obj.find('name').text.strip()
          
        if cls_names not in classes:
          continue
          
        cls_id = classes.index(cls_names)
          
        xml_box = obj.find('bndbox')
        
        xmin = float(xml_box.find('xmin').text)
        ymin = float(xml_box.find('ymin').text)
        xmax = float(xml_box.find('xmax').text)
        ymax = float(xml_box.find('ymax').text)
          
        # antisipasi jika koordinat terbalik
        if xmin > xmax:
          xmin, xmax = xmax, xmin
          repaired_boxes += 1
          
        if ymin > ymax:
          ymin, ymax = ymax, ymin
          repaired_boxes += 1
          
        # perbaiki agar kotak tidak melebihi ukuran gambar asli
        xmin = max(0.0, min(xmin, float(w_img)))
        xmax = max(0.0, min(xmax, float(w_img)))
        ymin = max(0.0, min(ymin, float(h_img)))
        ymax = max(0.0, min(ymax, float(h_img)))
        
        # buang box jika lebar atau tinggi nya 0
        if (xmax - xmin) <= 1e-4 or (ymax - ymin) <= 1e-4:
          dropped_boxes += 1
          continue
        
          
        # konversi box
        yolo_box = convert_coordinates((w_img, h_img), (xmin, xmax, ymin, ymax))
        valid_lines.append(f"{cls_id} " + " ".join([f"{val:.6f}" for val in yolo_box]) + "\n")
          
      # tulis hasil konversi ke dalam file .txt hanya jika box nya ada
      with open(txt_path, 'w') as f_out:
        f_out.writelines(valid_lines)
        
      counter += 1
      
  print(f"Berhasil mengubah {counter} file .xml ke .txt di folder {split_names}/labels. \n")
  print(f"Berhasil memperbaiki {repaired_boxes} koordinat box yang terbalik. \n")
  print(f"Berhasil membuang {dropped_boxes} box karena berukuran 0. \n")
  print("=" * 50)
  
# jalankan fungsi untuk folder train dan validation
if __name__ == "__main__":
  # buat argumen untuk menghindari hardcode
  parser = argparse.ArgumentParser(description="Pipeline Persiapan Dataset NEU-DET (Konversi XML ke TXT)")
  
  # path default diset ke folder relatif dari posisi script
  default_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "datasets", "NEU-DET")
  
  # tambah argumen
  parser.add_argument("--data-dir", type=str, default=default_path, help=f"Path ke folder utama dataset NEU-DET (Default: {default_path})")
  
  args = parser.parse_args()
  base_dir = args.data_dir
  
  print(f"Mulai memproses dataset dari direktori: {os.path.abspath(base_dir)}\n" + "="*50)

  # jalankan fungsi untuk folder train dan validation
  xml_to_txt(base_dir, "train")
  xml_to_txt(base_dir, "validation")

# isi file .yaml
yaml_content = f"""

train: {os.path.abspath(os.path.join(base_dir, 'train', 'images'))}
val: {os.path.abspath(os.path.join(base_dir, 'validation', 'images'))}

nc: {len(classes)}
names: {classes}

"""

# tentukan path untuk file yaml
yaml_file_path = os.path.join(base_dir, "data.yaml")

# jadikan file .yaml secara otomatis
with open(yaml_file_path, 'w') as f:
  f.write(yaml_content.strip())
  
print(f"File konfigurasi berhasil dibuat di {os.path.abspath(yaml_file_path)}")
print("Persiapan data telah selesai. Siap untuk ditraining.")