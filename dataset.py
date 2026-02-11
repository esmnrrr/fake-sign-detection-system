import torch
from torch.utils.data import Dataset
import os
import random
from PIL import Image
import torchvision.transforms as transforms

class ImzaDataset(Dataset):
    def __init__(self, klasor_yolu, transform=None):
        self.klasor_yolu = klasor_yolu
        self.transform = transform
        
        # 1. Dosyaları Listele ve Grupla
        # { '0': ['ogrenci_0_hafta_1.jpg', 'ogrenci_0_hafta_2.jpg'], '1': [...] }
        self.ogrenci_imzalari = {}
        
        dosyalar = os.listdir(klasor_yolu)
        for dosya in dosyalar:
            if not dosya.endswith(".jpg"):
                continue
            
            # Dosya adından öğrenci ID'sini bul (ogrenci_3_hafta_1.jpg -> 3)
            try:
                parcalar = dosya.split("_") # ['ogrenci', '3', 'hafta', '1.jpg']
                ogrenci_id = parcalar[1]
                
                if ogrenci_id not in self.ogrenci_imzalari:
                    self.ogrenci_imzalari[ogrenci_id] = []
                
                self.ogrenci_imzalari[ogrenci_id].append(dosya)
            except:
                continue
                
        self.ogrenci_listesi = list(self.ogrenci_imzalari.keys())
        print(f"Dataset Yüklendi: Toplam {len(self.ogrenci_listesi)} farklı öğrenci bulundu.")

    def __getitem__(self, index):
        # 1. Rastgele bir öğrenci seç (Anchor)
        ogrenci1_id = random.choice(self.ogrenci_listesi)
        # O öğrencinin imzalarından rastgele birini seç
        imza1_dosya = random.choice(self.ogrenci_imzalari[ogrenci1_id])
        
        # %50 İhtimalle AYNI kişi, %50 İhtimalle FARKLI kişi seç
        hedef_ayni = random.randint(0, 1) # 0 veya 1
        
        if hedef_ayni == 1: # AYNI KİŞİ (Positive Pair)
            ogrenci2_id = ogrenci1_id
            label = torch.tensor([0.0], dtype=torch.float32) # Mesafe 0 olmalı
        else: # FARKLI KİŞİ (Negative Pair)
            ogrenci2_id = random.choice(self.ogrenci_listesi)
            # Eğer şans eseri aynı kişi geldiyse, farklı gelene kadar döngüye sok
            while ogrenci1_id == ogrenci2_id:
                ogrenci2_id = random.choice(self.ogrenci_listesi)
            label = torch.tensor([1.0], dtype=torch.float32) # Mesafe 1 (uzak) olmalı
            
        imza2_dosya = random.choice(self.ogrenci_imzalari[ogrenci2_id])
        
        # Resimleri Yükle ve Gri Yap (L)
        img1 = Image.open(os.path.join(self.klasor_yolu, imza1_dosya)).convert("L")
        img2 = Image.open(os.path.join(self.klasor_yolu, imza2_dosya)).convert("L")
        
        if self.transform:
            img1 = self.transform(img1)
            img2 = self.transform(img2)
            
        return img1, img2, label

    def __len__(self):
        # Her "epoch"ta kaç tane ikili göstereceğimiz (Sanal bir uzunluk)
        return 1000