import torch                                                                         # yapay zeka ve derin ogrenme kütüphanesi
import cv2                                                                           # goruntu isleme kütüphanesi                         
import numpy as np                                                                   # sayısal işlemler için kütüphane              

print(f"PyTorch Versiyonu: {torch.__version__}")
print(f"OpenCV Versiyonu: {cv2.__version__}")

# GPU var mı kontrol edelim
if torch.cuda.is_available():
    print("Süper! NVIDIA Ekran kartın (GPU) aktif.")
else:
    print("GPU bulunamadı, CPU üzerinden çalışacağız.")