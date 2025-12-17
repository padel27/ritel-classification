import cv2
from ultralytics import YOLO
from collections import Counter
import winsound
import threading

# Variabel untuk tracking perubahan deteksi
previous_total_count = 0
sound_cooldown = False

def play_beep():
    """
    Memainkan suara 'ding' seperti mesin kasir
    Menggunakan thread agar tidak blocking
    """
    global sound_cooldown
    if not sound_cooldown:
        sound_cooldown = True
        # Frekuensi 1000 Hz, durasi 150ms (suara ding pendek)
        winsound.Beep(1000, 150)
        sound_cooldown = False

def play_beep_async():
    """Memainkan beep di thread terpisah agar tidak menghambat video"""
    thread = threading.Thread(target=play_beep)
    thread.daemon = True
    thread.start()

# 1. Load Model (Otak AI)
# Pastikan file model_ritel_final.pt ada di folder yang SAMA dengan file ini
print("Sedang memuat model... Mohon tunggu.")
model = YOLO("model_ritel_final.pt")

# 2. Buka Kamera Laptop
# Angka 0 = Kamera Default Laptop. Kalau pakai kamera USB eksternal, ganti jadi 1.
cap = cv2.VideoCapture(0)

# Setting resolusi kamera
cap.set(3, 1280)  # Lebar
cap.set(4, 720)   # Tinggi

if not cap.isOpened():
    print("Error: Kamera tidak terdeteksi!")
    exit()

print("="*50)
print("SISTEM PENGHITUNG PRODUK RITEL - YOLOv8")
print("="*50)
print("Tekan 'Q' untuk keluar")
print("Tekan 'R' untuk reset hitungan")
print("="*50)

# Warna untuk panel statistik (BGR format)
PANEL_BG_COLOR = (40, 40, 40)      # Abu-abu gelap
HEADER_COLOR = (255, 165, 0)       # Orange
TEXT_COLOR = (255, 255, 255)       # Putih
TOTAL_COLOR = (0, 255, 0)          # Hijau

def draw_stats_panel(frame, product_counts, total_count):
    """
    Menggambar panel statistik di sisi kanan layar
    """
    h, w = frame.shape[:2]
    
    # Ukuran panel
    panel_width = 280
    panel_x = w - panel_width - 10
    panel_y = 10
    
    # Hitung tinggi panel berdasarkan jumlah produk
    num_items = len(product_counts)
    panel_height = 80 + (num_items * 35) + 50  # Header + items + total
    
    # Background panel dengan transparansi
    overlay = frame.copy()
    cv2.rectangle(overlay, (panel_x, panel_y), 
                  (panel_x + panel_width, panel_y + panel_height), 
                  PANEL_BG_COLOR, -1)
    cv2.addWeighted(overlay, 0.8, frame, 0.2, 0, frame)
    
    # Border panel
    cv2.rectangle(frame, (panel_x, panel_y), 
                  (panel_x + panel_width, panel_y + panel_height), 
                  HEADER_COLOR, 2)
    
    # Header
    cv2.putText(frame, "STATISTIK PRODUK", 
                (panel_x + 30, panel_y + 30), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, HEADER_COLOR, 2)
    
    # Garis pemisah header
    cv2.line(frame, (panel_x + 10, panel_y + 45), 
             (panel_x + panel_width - 10, panel_y + 45), HEADER_COLOR, 1)
    
    # Tampilkan hitungan per produk
    y_offset = panel_y + 75
    for product_name, count in sorted(product_counts.items()):
        # Nama produk
        display_name = product_name[:20] + "..." if len(product_name) > 20 else product_name
        cv2.putText(frame, f"{display_name}:", 
                    (panel_x + 15, y_offset), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, TEXT_COLOR, 1)
        # Jumlah
        cv2.putText(frame, f"{count}", 
                    (panel_x + panel_width - 40, y_offset), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, TOTAL_COLOR, 2)
        y_offset += 35
    
    # Garis pemisah total
    cv2.line(frame, (panel_x + 10, y_offset - 10), 
             (panel_x + panel_width - 10, y_offset - 10), HEADER_COLOR, 1)
    
    # Total keseluruhan
    cv2.putText(frame, "TOTAL PRODUK:", 
                (panel_x + 15, y_offset + 20), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, TEXT_COLOR, 2)
    cv2.putText(frame, f"{total_count}", 
                (panel_x + panel_width - 50, y_offset + 20), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, TOTAL_COLOR, 2)
    
    return frame


def draw_info_bar(frame):
    """
    Menggambar bar informasi di bagian bawah layar
    """
    h, w = frame.shape[:2]
    
    # Background bar
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, h - 40), (w, h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
    
    # Teks instruksi
    cv2.putText(frame, "Tekan 'Q' untuk Keluar | 'R' untuk Reset Hitungan", 
                (10, h - 15), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
    
    return frame


while True:
    # Baca gambar dari kamera
    success, frame = cap.read()
    
    if success:
        # Lakukan Deteksi (Inference)
        # conf=0.5 artinya AI harus yakin minimal 50% baru kotak muncul
        results = model.predict(frame, conf=0.5, verbose=False)
        
        # Hitung jumlah produk per kategori
        product_counts = Counter()
        
        for result in results:
            boxes = result.boxes
            for box in boxes:
                # Dapatkan nama kelas/produk
                class_id = int(box.cls[0])
                class_name = model.names[class_id]
                product_counts[class_name] += 1
        
        # Hitung total keseluruhan
        total_count = sum(product_counts.values())
        
        # Mainkan suara jika ada produk BARU terdeteksi
        if total_count > previous_total_count and total_count > 0:
            play_beep_async()
        previous_total_count = total_count
        
        # Gambar kotak hasil deteksi
        annotated_frame = results[0].plot()
        
        # Gambar panel statistik
        annotated_frame = draw_stats_panel(annotated_frame, product_counts, total_count)
        
        # Gambar bar informasi
        annotated_frame = draw_info_bar(annotated_frame)
        
        # Tampilkan jendela preview
        cv2.imshow("Sistem Klasifikasi Produk Ritel - YOLOv8", annotated_frame)
        
        # Print ke console untuk monitoring (opsional)
        if total_count > 0:
            print(f"\rTerdeteksi: {dict(product_counts)} | Total: {total_count}", end="")
        
        # Logika tombol
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            # Keluar
            break
        elif key == ord("r"):
            # Reset (clear console)
            print("\n[INFO] Hitungan direset!")
            
    else:
        print("Error: Gagal membaca frame dari kamera!")
        break

# Bersih-bersih memori setelah selesai
print("\n")
print("="*50)
print("Program selesai. Terima kasih!")
print("="*50)
cap.release()
cv2.destroyAllWindows()