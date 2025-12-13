# SABLON TABLOYU OKUYOR VE KUTUCULARI AYIRIYOR
# Bu kod, bir resim dosyasındaki fotografi okur, gri tona çevirir, binary threshold uygular,
# ardından dikey ve yatay çizgileri tespit eder ve izgara_tespiti.jpg dosyasına kaydeder.

import cv2                                                                        # goruntu isleme kutuphanesi                                                                           
import numpy as np                                                                # sayisal isleme kutuphanesi                  

# 1. Resmi Oku
image = cv2.imread('sablon.jpg')
if image is None:
    print("Hata: Resim bulunamadı! Dosya adının 'sablon.jpg' olduğundan emin ol.")
    exit()

# 2. Gri Tona Çevir
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)                                    # renkli goruntuyu gri yapmak cizgi tespiti icin kolay ve hizlidir

# 3. Binary Threshold Uygula (Resmi siyah beyaza cevir)
thresh, img_bin = cv2.threshold(gray, 128, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU) # 128den kucukleri 0, buyukleri 255 yap
img_bin = 255 - img_bin                                                           # cizgileri siyah, arka plani beyaz yap

# 4. Kernel Boyutunu Belirle (Kernel goruntu isleme dersinde ogrendigimiz maskedir)
kernel_len = np.array(image).shape[1] // 100                                      # Resim genişliğine göre akilli bir kernel boyutu belirle

# Dikey Çizgileri Bulmak İçin Maske
ver_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, kernel_len))
# Yatay Çizgileri Bulmak İçin Maske
hor_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_len, 1))

# 5. Morfolojik İşlemler (Erozyon ve Genişletme)
# Bu işlem dikey olmayan her şeyi siler, dikey olanları belirginleştirir.
image_1 = cv2.erode(img_bin, ver_kernel, iterations=3)
vertical_lines = cv2.dilate(image_1, ver_kernel, iterations=3)

# Bu işlem yatay olmayan her şeyi siler.
image_2 = cv2.erode(img_bin, hor_kernel, iterations=3)
horizontal_lines = cv2.dilate(image_2, hor_kernel, iterations=3)

# 6. Dikey ve Yatay Çizgileri Birleştir => Izgarayı (Grid) Ortaya Çıkar
img_vh = cv2.addWeighted(vertical_lines, 0.5, horizontal_lines, 0.5, 0.0)
img_vh = cv2.erode(~img_vh, cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2)), iterations=2)
thresh, img_vh = cv2.threshold(img_vh, 128, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)

# 7. Sonucu Görelim ve Kaydedelim
cv2.imwrite("izgara_tespiti.jpg", img_vh)
print("İşlem tamam! 'izgara_tespiti.jpg' dosyasına bak knk, sadece kutucuklar kalmış mı?")

# Ekranda göstermek için (İstersen kapatabilirsin)
# cv2.imshow("Tespit Edilen Tablo", img_vh)
# cv2.waitKey(0)
# cv2.destroyAllWindows()