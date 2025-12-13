# SABLONDAKI TUM KUTUCUKLARI KESEN KOD PARCASI
# Bu kod, bir ızgara resmi kullanarak içindeki kutucukları tespit eder ve
# orijinal resimden bu kutucukları kesip ayrı dosyalar olarak kaydeder.

import cv2
import numpy as np
import os

# 1. Klasör Hazırlığı (Kesilen resimleri koyacağımız yer)
if not os.path.exists('hucreler'):
    os.makedirs('hucreler')

# 2. Resimleri Yükle
# Harita olarak kullanacağımız ızgara resmi
izgara = cv2.imread('izgara_tespiti.jpg', 0) 
# Kesim yapacağımız asıl resim (Renkli olsun ki imzalar net görülsün)
orijinal = cv2.imread('sablon.jpg')

# 3. Konturları (Kutucukları) Bul
# OpenCV beyaz şekilleri sever, resmimiz beyaz zemin üzerine siyah çizgilerse ters çevirelim
thresh, img_bin = cv2.threshold(izgara, 128, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
img_bin = 255 - img_bin  # Siyah-Beyazı ters çevir (Çizgiler Beyaz, Arka plan Siyah olsun)

# contours: Bulunan şekillerin listesi
contours, hierarchy = cv2.findContours(img_bin, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

# 4. Kutucukları Sıralama Fonksiyonu (Soldan sağa, yukarıdan aşağıya)
def sort_contours(cnts, method="left-to-right"):
    reverse = False
    i = 0
    if method == "right-to-left" or method == "bottom-to-top":
        reverse = True
    if method == "top-to-bottom" or method == "bottom-to-top":
        i = 1 # Y koordinatına göre sırala
    
    boundingBoxes = [cv2.boundingRect(c) for c in cnts]
    (cnts, boundingBoxes) = zip(*sorted(zip(cnts, boundingBoxes),
                                        key=lambda b: b[1][i], reverse=reverse))
    return (cnts, boundingBoxes)

# Tüm konturları önce YUKARIDAN AŞAĞIYA sıralayalım
(contours, boundingBoxes) = sort_contours(contours, method="top-to-bottom")

# 5. Kutuları Kes ve Kaydet
kutu_sayisi = 0
yukseklik, genislik = izgara.shape

for c in contours:
    # Kutunun koordinatlarını al (x, y, genişlik, yükseklik)
    x, y, w, h = cv2.boundingRect(c)
    
    # ÇOK KÜÇÜK veya ÇOK BÜYÜK kutuları ele (Gürültüleri ve ana çerçeveyi atlayalım)
    if (w < 20 or h < 20) or (w > genislik - 50): 
        continue

    # Koordinatları kullanarak orijinal resimden parçayı kes (ROI - Region of Interest)
    # y:y+h (yukarıdan aşağı), x:x+w (soldan sağa)
    hucre = orijinal[y:y+h, x:x+w]
    
    # Dosyayı kaydet
    cv2.imwrite(f"hucreler/hucre_{kutu_sayisi}.jpg", hucre)
    kutu_sayisi += 1

print(f"İşlem Tamam! Toplam {kutu_sayisi} adet kutucuk kesildi.")
print("'hucreler' klasörüne gidip kontrol et knk.")