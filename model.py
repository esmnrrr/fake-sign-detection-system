import torch
import torch.nn as nn

# Siyam Ağı aslında tek bir sinir ağıdır.
# İki resim için de AYNI ağı kullanırız, sonra çıkan sonuçları karşılaştırırız.
class SiameseNetwork(nn.Module):
    def __init__(self):
        super(SiameseNetwork, self).__init__()
        
        # CNN Katmanları (Görüntüden özellik çıkarma kısmı)
        # Resim boyutu: 1 kanal (Siyah-Beyaz), 105x105 piksel (Standart boyut)
        self.cnn1 = nn.Sequential(
            # 1. Katman
            nn.Conv2d(1, 64, kernel_size=10), # Özellik haritası çıkar
            nn.ReLU(inplace=True),            # Negatif değerleri sıfırla
            nn.MaxPool2d(2, 2),               # Resmi küçült (Önemli yerleri tut)
            
            # 2. Katman
            nn.Conv2d(64, 128, kernel_size=7),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            
            # 3. Katman
            nn.Conv2d(128, 128, kernel_size=4),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            
            # 4. Katman
            nn.Conv2d(128, 256, kernel_size=4),
            nn.ReLU(inplace=True),
        )

        # Tam Bağlantılı Katmanlar (Fully Connected)
        # Çıkan özellikleri matematiksel bir vektöre dönüştürür
        self.fc1 = nn.Sequential(
            nn.Linear(256 * 6 * 6, 4096), # Düzleştirilmiş veriyi al
            nn.Sigmoid()                  # 0 ile 1 arasına sıkıştır
        )
        # Sonuçta her imza için bize 4096 uzunluğunda bir sayı dizisi verecek.

    def forward_one(self, x):
        # Bir resmi ağdan geçirme fonksiyonu
        x = self.cnn1(x)
        x = x.view(x.size()[0], -1) # Flatten (Düzleştirme)
        x = self.fc1(x)
        return x

    def forward(self, input1, input2):
        # İki resmi ayrı ayrı ağdan geçir
        output1 = self.forward_one(input1)
        output2 = self.forward_one(input2)
        return output1, output2

# --- TEST KISMI ---
# Bu dosya tek başına çalıştırılırsa modeli test eder
if __name__ == "__main__":
    # GPU var mı kontrol et
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Modeli oluştur ve GPU'ya at
    model = SiameseNetwork().to(device)
    
    # Rastgele iki tane sahte resim oluştur (Batch Size: 1, Kanal: 1, Boyut: 105x105)
    # Sadece modelin şekilleri doğru çalışıyor mu diye bakıyoruz
    dummy_input1 = torch.randn(1, 1, 105, 105).to(device)
    dummy_input2 = torch.randn(1, 1, 105, 105).to(device)
    
    # Modeli çalıştır
    output1, output2 = model(dummy_input1, dummy_input2)
    
    print("Model başarıyla oluşturuldu knk!")
    print(f"Kullanılan Cihaz: {device}")
    print(f"Çıktı Boyutu: {output1.shape}") 
    # Beklenen çıktı: torch.Size([1, 4096]) -> Yani imza artık 4096 tane sayıya dönüştü.