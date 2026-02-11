import streamlit as st
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
import os
import pandas as pd
import torchvision.transforms as transforms
from model import SiameseNetwork

# --- AYARLAR ---
MODEL_YOLU = "imza_modeli.pth"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --- MODELİ YÜKLE ---
@st.cache_resource
def load_model():
    model = SiameseNetwork().to(DEVICE)
    if os.path.exists(MODEL_YOLU):
        try:
            model.load_state_dict(torch.load(MODEL_YOLU, map_location=DEVICE))
            model.eval()
            return model
        except:
            return None
    return None

model = load_model()

# --- YARDIMCI FONKSİYONLAR ---
def preprocess_image(image_cv2):
    """
    Gelişmiş Ön İşleme:
    1. Resmi Siyah-Beyaz ve Ters yap (Mürekkep Beyaz, Fon Siyah).
    2. Mürekkebin olduğu en küçük kareyi bul (Bounding Box).
    3. O kareyi kes ve 105x105'lik alanın tam ortasına yerleştir (Centering).
    """
    # 1. Gri ve Threshold (Binary Inverted)
    if len(image_cv2.shape) == 3:
        gray = cv2.cvtColor(image_cv2, cv2.COLOR_BGR2GRAY)
    else:
        gray = image_cv2
        
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    
    # 2. Mürekkep olan alanın koordinatlarını bul (Bounding Box)
    coords = cv2.findNonZero(binary)
    
    if coords is not None:
        x, y, w, h = cv2.boundingRect(coords)
        # Sadece mürekkebin olduğu yeri kes (Crop)
        crop = binary[y:y+h, x:x+w]
    else:
        # Eğer hiç mürekkep yoksa (bembeyazsa) olduğu gibi bırak
        crop = binary

    # 3. Merkeze Yerleştirme (Padding)
    # 105x105'lik siyah bir tuval oluştur
    tuval = np.zeros((105, 105), dtype=np.uint8)
    
    # Kesilen parçayı orantılı küçült (Aspect Ratio bozulmasın)
    h_c, w_c = crop.shape
    scale = min(90 / h_c, 90 / w_c) # Kenarlardan biraz boşluk kalsın (90px)
    new_h, new_w = int(h_c * scale), int(w_c * scale)
    
    if new_h > 0 and new_w > 0:
        resized_crop = cv2.resize(crop, (new_w, new_h))
        
        # Tam ortaya yerleştir
        y_offset = (105 - new_h) // 2
        x_offset = (105 - new_w) // 2
        tuval[y_offset:y_offset+new_h, x_offset:x_offset+new_w] = resized_crop
    
    # 4. Modele Ver
    img = Image.fromarray(tuval)
    transform = transforms.Compose([
        transforms.ToTensor() # Zaten 105x105 yaptık, resize'a gerek yok
    ])
    return transform(img).unsqueeze(0).to(DEVICE)

def imza_bos_mu(image_cv2):
    """Kutucuk boş mu dolu mu?"""
    # Kenar tespiti hassasiyeti (Threshold)
    edges = cv2.Canny(image_cv2, 50, 150)
    white_pixels = np.sum(edges > 0)
    return white_pixels < 50

def kagit_parcala(image_file):
    """Kağıdı yükle ve satırlara/hücrelere böl"""
    file_bytes = np.asarray(bytearray(image_file.read()), dtype=np.uint8)
    orijinal = cv2.imdecode(file_bytes, 1)
    
    gray = cv2.cvtColor(orijinal, cv2.COLOR_BGR2GRAY)
    thresh = cv2.threshold(gray, 128, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1]
    contours, _ = cv2.findContours(thresh, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    
    kutular = []
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        # --- FİLTRE GÜNCELLEMESİ ---
        # 3. kişiyi kaçırmamak için aralığı genişlettim (30px - 130px arası)
        if w < 30 or w > 130 or h < 15: continue
        kutular.append((x, y, w, h))
        
    kutular.sort(key=lambda k: k[1]) # Y'ye göre sırala
    
    satirlar = []
    yeni_satir = [kutular[0]]
    tolerans = 15
    
    for i in range(1, len(kutular)):
        if abs(kutular[i][1] - yeni_satir[-1][1]) < tolerans:
            yeni_satir.append(kutular[i])
        else:
            satirlar.append(yeni_satir)
            yeni_satir = [kutular[i]]
    satirlar.append(yeni_satir)
    
    final_hucreler = []
    for idx, satir in enumerate(satirlar):
        if idx < 3: continue # Başlık satırlarını atla
        satir.sort(key=lambda k: k[0]) # X'e göre sırala
        
        satir_resimleri = []
        for (x,y,w,h) in satir:
            crop = orijinal[y+2:y+h-2, x+2:x+w-2]
            satir_resimleri.append(crop)
        final_hucreler.append(satir_resimleri)
        
    return final_hucreler

def tutarlilik_analizi(imza_listesi, threshold):
    """
    MERKEZ (CENTROID) tabanlı tutarlılık analizi.
    Grubun "En Lider" imzasını bulur, diğerlerini ona göre yargılar.
    """
    n = len(imza_listesi)
    if n < 2: return [True] * n
    
    # Vektörleri Çıkar
    vektorler = []
    for img in imza_listesi:
        tensor = preprocess_image(img)
        with torch.no_grad():
            vektor = model.forward_one(tensor)
        vektorler.append(vektor)
        
    # Mesafe Matrisi (Herkesin herkese uzaklığı)
    mesafe_matrisi = np.zeros((n, n))
    toplam_uzakliklar = np.zeros(n) # Her imzanın "toplam uyumsuzluk puanı"
    
    for i in range(n):
        for j in range(n):
            if i != j:
                dist = F.pairwise_distance(vektorler[i], vektorler[j]).item()
                mesafe_matrisi[i][j] = dist
                toplam_uzakliklar[i] += dist
                
    # 1. ADIM: LİDERİ BUL (Centroid)
    # Diğer herkese toplam uzaklığı EN AZ olan imza, en "Ortalama/Gerçek" imzadır.
    lider_index = np.argmin(toplam_uzakliklar)
    
    # 2. ADIM: HERKESİ LİDERLE KIYASLA
    sonuclar = []
    
    # Debug için konsola yazdıralım (Hangi imza lider seçildi?)
    # st.write(f"Analiz: Lider İmza {lider_index + 1}. kutu seçildi.") 
    
    for i in range(n):
        if i == lider_index:
            sonuclar.append(True) # Lider kendisiyle uyumludur
            continue
            
        # Lidere olan uzaklık
        liderden_uzaklik = mesafe_matrisi[i][lider_index]
        
        # Eğer lidere olan uzaklık eşikten büyükse SAHTE
        if liderden_uzaklik > threshold:
            sonuclar.append(False)
        else:
            sonuclar.append(True)
            
    return sonuclar

# --- WEB ARAYÜZÜ ---
st.set_page_config(page_title="İmza Yoklama Sistemi", layout="wide")

# --- YAN MENÜ (SIDEBAR) ---
st.sidebar.title("⚙️ Ayarlar")

# 1. HASSASİYET AYARI (SLIDER)
# Kullanıcı "Çok fazla yanlış var" derse bu değeri ARTTIRACAK.
st.sidebar.subheader("1. Benzerlik Hassasiyeti")
hassasiyet = st.sidebar.slider(
    "Eşik Değeri (Threshold)", 
    min_value=0.1, 
    max_value=5.0, 
    value=1.5, # Varsayılan değeri biraz yükselttim
    step=0.1,
    help="Değer düşükse sistem çok katı olur (her şeye sahte der). Değer yüksekse daha esnek olur."
)

# 2. İSİM LİSTESİ YÜKLEME
st.sidebar.subheader("2. Sınıf Listesi")
isim_dosyasi = st.sidebar.file_uploader("Sınıf Listesi (Excel/CSV)", type=['xlsx', 'csv'])
isim_listesi = []

if isim_dosyasi:
    try:
        if isim_dosyasi.name.endswith('.csv'):
            df_isim = pd.read_csv(isim_dosyasi)
        else:
            df_isim = pd.read_excel(isim_dosyasi)
        # İlk sütunu isimler olarak al
        isim_listesi = df_isim.iloc[:, 0].astype(str).tolist()
        st.sidebar.success(f"{len(isim_listesi)} öğrenci yüklendi.")
    except Exception as e:
        st.sidebar.error(f"Liste okunamadı: {e}")

# --- ANA EKRAN ---
st.title("🎓 Akıllı İmza Yoklama Paneli")
st.write("Lütfen yoklama kağıdının fotoğrafını yükleyin.")

uploaded_file = st.file_uploader(
    "Yoklama Kağıdı", 
    type=['jpg', 'png', 'jpeg'], 
    label_visibility="collapsed"
)

if uploaded_file and model:
    with st.spinner('Analiz yapılıyor...'):
        try:
            # Kağıdı Parçala
            tum_satirlar = kagit_parcala(uploaded_file)
            st.info(f"Kağıt üzerinde {len(tum_satirlar)} satır tespit edildi.")
            
            rapor = []
            
            for i, satir in enumerate(tum_satirlar):
                # İsim belirle (Listeden veya Otomatik)
                if i < len(isim_listesi):
                    ogrenci_adi = isim_listesi[i]
                else:
                    ogrenci_adi = f"Öğrenci {i + 1}"

                # İmza Analizi
                dolu_imzalar = []
                dolu_indexler = []
                gelmedi_sayisi = 0
                
                for h, hucre in enumerate(satir):
                    if imza_bos_mu(hucre):
                        gelmedi_sayisi += 1
                    else:
                        dolu_imzalar.append(hucre)
                        dolu_indexler.append(h + 1)
                
                # Tutarlılık Kontrolü
                if len(dolu_imzalar) > 0:
                    analiz_sonuclari = tutarlilik_analizi(dolu_imzalar, hassasiyet)
                else:
                    analiz_sonuclari = []
                
                # İstatistikler
                gercek_sayisi = sum(analiz_sonuclari)
                sahte_sayisi = len(analiz_sonuclari) - gercek_sayisi
                
                sahte_haftalar = [str(dolu_indexler[k]) for k, val in enumerate(analiz_sonuclari) if not val]
                sahte_str = ", ".join(sahte_haftalar) if sahte_haftalar else "-"
                
                durum_ikonu = "✅" if sahte_sayisi == 0 else "⚠️"
                
                rapor.append({
                    "Durum": durum_ikonu,
                    "Adı Soyadı": ogrenci_adi,
                    "Toplam İmza": len(dolu_imzalar),
                    "Kabul (Gerçek)": gercek_sayisi,
                    "Red (Sahte)": sahte_sayisi,
                    "Şüpheli Haftalar": sahte_str,
                    "Boş (Gelmedi)": gelmedi_sayisi
                })
            
            # --- SONUÇ TABLOSU ---
            if rapor:
                df_rapor = pd.DataFrame(rapor)
                
                # Stil verme (Sahteleri Kırmızı Yap)
                def color_negative_red(val):
                    color = 'red' if isinstance(val, int) and val > 0 else 'black'
                    return f'color: {color}'

                st.subheader("📋 Yoklama Sonuç Listesi")
                st.dataframe(df_rapor.style.applymap(color_negative_red, subset=['Red (Sahte)']))
                
                # CSV İndir
                csv = df_rapor.to_csv(index=False).encode('utf-8')
                st.download_button("Excel Olarak İndir", csv, "yoklama_sonuc.csv", "text/csv")
            else:
                st.warning("Hiçbir satır bulunamadı. Lütfen fotoğrafın net olduğundan emin olun.")

        except Exception as e:
            st.error(f"Hata oluştu: {e}")

elif not model:
    st.error("Model dosyası (imza_modeli.pth) bulunamadı! Eğitimi yaptığından emin ol.")