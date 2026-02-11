import torch
from torch.utils.data import DataLoader
import torchvision.transforms as transforms
from model import SiameseNetwork
from dataset import ImzaDataset
from utils import ContrastiveLoss
import os

# --- AYARLAR ---
KLASOR_YOLU = 'hucreler_temiz' # İmzaların olduğu yer
EPOCH_SAYISI = 20    # Veri setini kaç tur döneceği
BATCH_SIZE = 32      # Her seferde kaç ikiliye bakacağı
MODEL_KAYIT_ADI = "imza_modeli.pth"

# 1. Cihazı Seç (GPU varsa kullan)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Eğitim başlıyor... Cihaz: {device}")

# 2. Veri Setini Hazırla
# Resimleri modele sokmadan önce hazırlık (Resize ve Tensor'a çevirme)
transform = transforms.Compose([
    transforms.Resize((105, 105)), # Model 105x105 bekliyor
    transforms.ToTensor()
])

dataset = ImzaDataset(KLASOR_YOLU, transform=transform)
train_loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

# 3. Modeli ve Kayıp Fonksiyonunu Hazırla
model = SiameseNetwork().to(device)
criterion = ContrastiveLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.0005) # Adam optimizasyonu standarttır

# --- EĞİTİM DÖNGÜSÜ (TRAINING LOOP) ---
model.train() # Modeli eğitim moduna al

for epoch in range(EPOCH_SAYISI):
    toplam_loss = 0
    
    for i, (img1, img2, label) in enumerate(train_loader):
        # Verileri GPU'ya at
        img1, img2, label = img1.to(device), img2.to(device), label.to(device)
        
        # 1. Sıfırla (Önceki turun kalıntılarını temizle)
        optimizer.zero_grad()
        
        # 2. İleri Git (Forward Pass)
        output1, output2 = model(img1, img2)
        
        # 3. Hatayı Hesapla
        loss = criterion(output1, output2, label)
        
        # 4. Geri Git (Backward Pass - Öğrenme Kısmı)
        loss.backward()
        
        # 5. Ağırlıkları Güncelle
        optimizer.step()
        
        toplam_loss += loss.item()

    print(f"Epoch {epoch+1}/{EPOCH_SAYISI} - Hata (Loss): {toplam_loss / len(train_loader):.4f}")

# 4. Modeli Kaydet
torch.save(model.state_dict(), MODEL_KAYIT_ADI)
print(f"Tebrikler knk! Model eğitildi ve '{MODEL_KAYIT_ADI}' olarak kaydedildi.")