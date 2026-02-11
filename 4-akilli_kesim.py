import cv2
import numpy as np
import os
import shutil

# --- AYARLAR ---
input_image = 'sablon2.jpg'       # İmzaların atıldığı dolu kağıt
output_folder = 'hucreler_temiz'  # Temiz çıktı klasörü

# 1. Klasör Temizliği
if os.path.exists(output_folder):
    shutil.rmtree(output_folder)
os.makedirs(output_folder)

# 2. Resimleri Yükle
# DİKKAT: Maskeyi (izgara_tespiti) kullanarak yerleri bulacağız,
# ama kesim işlemini DOLU OLAN (sablon2.jpg) üzerinden yapacağız.
izgara = cv2.imread('izgara_tespiti.jpg', 0)
orijinal = cv2.imread(input_image)

if orijinal is None:
    print(f"HATA: '{input_image}' dosyası bulunamadı! İsmine dikkat et.")
    exit()

# 3. Konturları Bul
thresh, img_bin = cv2.threshold(izgara, 128, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
img_bin = 255 - img_bin
contours, hierarchy = cv2.findContours(img_bin, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

# 4. KUTULARI GRUPLAMA
kutular = []
for c in contours:
    x, y, w, h = cv2.boundingRect(c)
    # Gürültüleri temizle
    if w < 10 or h < 10 or w > 1000:
        continue
    kutular.append((x, y, w, h))

# Y koordinatına göre sırala (Yukarıdan Aşağıya)
kutular.sort(key=lambda k: k[1])

# Satır Satır Gruplama
satirlar = []
yeni_satir = [kutular[0]]
tolerans = 15 

for i in range(1, len(kutular)):
    x, y, w, h = kutular[i]
    prev_x, prev_y, prev_w, prev_h = yeni_satir[-1]

    if abs(y - prev_y) < tolerans:
        yeni_satir.append(kutular[i])
    else:
        satirlar.append(yeni_satir)
        yeni_satir = [kutular[i]]
satirlar.append(yeni_satir) 

# 5. FİLTRELEME VE KAYDETME
toplam_imza = 0
print("İmzalar kesiliyor...")

for satir_idx, satir in enumerate(satirlar):
    # Satırı Soldan Sağa sırala
    satir.sort(key=lambda k: k[0])
    
    # Başlık satırlarını atla (İlk 3 satır)
    if satir_idx < 3:
        continue

    hafta_sayaci = 1 
    
    for kutu in satir:
        x, y, w, h = kutu
        
        # --- KRİTİK NOKTA: PİKSEL FİLTRESİ ---
        # Senin kutuların 50px civarı. 
        # 40'tan küçükse (Sıra No) -> ALMA
        # 90'dan büyükse (İsim, Okul No) -> ALMA
        if w < 40 or w > 90:
            continue 
            
        # Resmi Kes (Çizgiler gelmesin diye 2 piksel içeriden)
        hucre = orijinal[y+2 : y+h-2, x+2 : x+w-2]
        
        # Dosya isimlendirme (Eğitim için çok önemli!)
        # satir_idx-2 diyerek öğrenci numarasını 1'den başlatıyoruz
        dosya_adi = f"{output_folder}/ogrenci_{satir_idx-2}_hafta_{hafta_sayaci}.jpg"
        
        cv2.imwrite(dosya_adi, hucre)
        hafta_sayaci += 1
        toplam_imza += 1

print(f"Bitti knk! 'hucreler_temiz' klasörüne bak. Toplam {toplam_imza} imza olmalı.")