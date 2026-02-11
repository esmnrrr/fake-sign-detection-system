import torch
import cv2
import numpy as np
from PIL import Image
import torchvision.transforms as transforms
import torch.nn.functional as F
from model import SiameseNetwork # Senin yazdığın model dosyasını çağırıyoruz

# --- AYARLAR ---
MODEL_YOLU = "imza_modeli.pth"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 1. Modeli Yükle (Beyni Geri Çağır)
print("Model yükleniyor...")
model = SiameseNetwork().to(DEVICE)
model.load_state_dict(torch.load(MODEL_YOLU))
model.eval() # Test moduna al (Öğrenmeyi kapat)
print("Model hazır! Göreve bekliyor...")

# 2. Resim Hazırlayıcı (Preprocessing)
transform = transforms.Compose([
    transforms.Resize((105, 105)),
    transforms.ToTensor()
])

def imzalar_ayni_mi(resim1_yolu, resim2_yolu):
    # Resimleri Yükle
    img1 = Image.open(resim1_yolu).convert("L") # Siyah beyaz yap
    img2 = Image.open(resim2_yolu).convert("L")
    
    # Modele Uygun Hale Getir
    img1 = transform(img1).unsqueeze(0).to(DEVICE)
    img2 = transform(img2).unsqueeze(0).to(DEVICE)
    
    # 3. Modelden Geçir (Kıyasla)
    cikti1, cikti2 = model(img1, img2)
    
    # 4. Mesafeyi Ölç (Öklid Mesafesi)
    # Mesafe ne kadar KÜÇÜKSE, imzalar o kadar BENZERDİR.
    mesafe = F.pairwise_distance(cikti1, cikti2).item()
    
    print(f"\n--- SONUÇLAR ---")
    print(f"Benzerlik Farkı (Score): {mesafe:.4f}")
    
    # EŞİK DEĞERİ (Threshold)
    # Bu değeri deneme yanılma ile bulacağız. Şimdilik 1.0 diyelim.
    # Eğer fark 1.0'dan küçükse -> AYNI KİŞİ
    # Eğer fark 1.0'dan büyükse -> FARKLI KİŞİ
    threshold = 0.8
    
    if mesafe < threshold:
        print("✅ KARAR: İmzalar AYNI KİŞİYE ait. (Onaylandı)")
        guven = (1 - (mesafe / threshold)) * 100
        print(f"Güven Oranı: %{max(0, guven):.2f}")
    else:
        print("❌ KARAR: İmzalar FARKLI! (Sahte İmza Olabilir)")
        print("Uyarı: İki imza arasında büyük fark var.")

# --- KULLANIM ---
# Buraya test etmek istediğin iki resmin yolunu yazacaksın.
# Klasöründeki 'hucreler_temiz' içinden rastgele iki resim seçelim.

# ÖRNEK SENARYO:
# Diyelim ki 'ogrenci_0' (Ali) olsun.
# Referans İmza: Ali'nin gerçek imzası (Hafta 1)
referans_resim = "hucreler_temiz/ogrenci_0_hafta_1.jpg"

# Şüpheli İmza 1: Yine Ali'nin başka bir imzası (Hafta 2) -> AYNI ÇIKMALI
supheli_resim_1 = "hucreler_temiz/ogrenci_0_hafta_2.jpg"

# Şüpheli İmza 2: Başka bir öğrencinin imzası (Öğrenci 1 - Veli) -> FARKLI ÇIKMALI
supheli_resim_2 = "hucreler_temiz/ogrenci_1_hafta_1.jpg"

print(f"\nTEST 1: Ali'nin imzası vs Ali'nin diğer imzası")
try:
    imzalar_ayni_mi(referans_resim, supheli_resim_1)
except Exception as e:
    print(f"Hata: Dosya bulunamadı olabilir -> {e}")

print(f"\nTEST 2: Ali'nin imzası vs Veli'nin imzası")
try:
    imzalar_ayni_mi(referans_resim, supheli_resim_2)
except Exception as e:
    print(f"Hata: Dosya bulunamadı olabilir -> {e}")