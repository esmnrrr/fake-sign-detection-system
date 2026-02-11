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
    Siyah-Beyaz yap, Ters Çevir, Mürekkebi Bul ve ORTALA.
    """
    if len(image_cv2.shape) == 3:
        gray = cv2.cvtColor(image_cv2, cv2.COLOR_BGR2GRAY)
    else:
        gray = image_cv2
        
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    
    # Bounding Box ile mürekkebi bul
    coords = cv2.findNonZero(binary)
    if coords is not None:
        x, y, w, h = cv2.boundingRect(coords)
        crop = binary[y:y+h, x:x+w]
    else:
        crop = binary

    # Merkeze Yerleştir (Centering)
    tuval = np.zeros((105, 105), dtype=np.uint8)
    h_c, w_c = crop.shape
    scale = min(90 / h_c, 90 / w_c) 
    new_h, new_w = int(h_c * scale), int(w_c * scale)
    
    if new_h > 0 and new_w > 0:
        resized_crop = cv2.resize(crop, (new_w, new_h))
        y_offset = (105 - new_h) // 2
        x_offset = (105 - new_w) // 2
        tuval[y_offset:y_offset+new_h, x_offset:x_offset+new_w] = resized_crop
    
    img = Image.fromarray(tuval)
    transform = transforms.Compose([transforms.ToTensor()])
    return transform(img).unsqueeze(0).to(DEVICE)

def imza_bos_mu(image_cv2):
    edges = cv2.Canny(image_cv2, 50, 150)
    return np.sum(edges > 0) < 30

def kagit_parcala(image_file):
    """Tabloyu parçala"""
    file_bytes = np.asarray(bytearray(image_file.read()), dtype=np.uint8)
    orijinal = cv2.imdecode(file_bytes, 1)
    gray = cv2.cvtColor(orijinal, cv2.COLOR_BGR2GRAY)
    
    thresh = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY_INV)[1]
    # Yatay ve Dikey çizgileri onar
    horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (40, 1))
    vertical_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 20))
    horizontal_lines = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, horizontal_kernel, iterations=2)
    vertical_lines = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, vertical_kernel, iterations=2)
    table_mask = cv2.add(horizontal_lines, vertical_lines)
    
    contours, _ = cv2.findContours(table_mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    
    kutular = []
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        if w < 25 or w > 150 or h < 15: continue
        kutular.append((x, y, w, h))
        
    kutular.sort(key=lambda k: k[1])
    
    satirlar = []
    yeni_satir = [kutular[0]]
    tolerans = 20
    for i in range(1, len(kutular)):
        if abs(kutular[i][1] - yeni_satir[-1][1]) < tolerans:
            yeni_satir.append(kutular[i])
        else:
            satirlar.append(yeni_satir)
            yeni_satir = [kutular[i]]
    satirlar.append(yeni_satir)
    
    final_hucreler = []
    for idx, satir in enumerate(satirlar):
        if len(satir) < 5 or idx < 3: continue 
        satir.sort(key=lambda k: k[0])
        satir_resimleri = []
        for (x,y,w,h) in satir:
            crop = orijinal[y+4:y+h-4, x+4:x+w-4]
            satir_resimleri.append(crop)
        final_hucreler.append(satir_resimleri)
    return final_hucreler

def tutarlilik_analizi(imza_listesi, threshold, manual_leader_idx=None):
    """
    MANUEL LİDER SEÇİMLİ ANALİZ
    """
    n = len(imza_listesi)
    if n < 2: return [True] * n, None, 0
    
    # 1. Vektörleri Çıkar
    vektorler = []
    for img in imza_listesi:
        tensor = preprocess_image(img)
        with torch.no_grad():
            vektor = model.forward_one(tensor)
        vektorler.append(vektor)
        
    # 2. Mesafe Matrisi Hesapla
    mesafe_matrisi = np.zeros((n, n))
    toplam_uzakliklar = np.zeros(n)
    
    for i in range(n):
        for j in range(n):
            if i != j:
                dist = F.pairwise_distance(vektorler[i], vektorler[j]).item()
                mesafe_matrisi[i][j] = dist
                toplam_uzakliklar[i] += dist
    
    # 3. Lideri Seç (Manuel veya Otomatik)
    lider_index = 0 # Varsayılan
    
    if manual_leader_idx is not None:
        # Eğer kullanıcı "1. Hafta" dediyse ama öğrenci 1. hafta gelmemişse?
        # O zaman listedeki "dolu" olan ilk imzayı baz alacağız mecburen.
        if manual_leader_idx < n:
            lider_index = manual_leader_idx
    else:
        # Otomatik (En merkezi olan)
        lider_index = np.argmin(toplam_uzakliklar)
        
    # 4. Karar Ver
    sonuclar = []
    for i in range(n):
        if i == lider_index:
            sonuclar.append(True)
            continue
        
        # Seçilen lidere olan uzaklığa bak
        dist = mesafe_matrisi[i][lider_index]
        
        if dist > threshold:
            sonuclar.append(False) # SAHTE
        else:
            sonuclar.append(True) # GERÇEK
            
    return sonuclar, mesafe_matrisi, lider_index

# --- WEB ARAYÜZÜ ---
st.set_page_config(page_title="İmza Yoklama Sistemi", layout="wide")

st.sidebar.title("⚙️ Ayarlar")

# 1. Hassasiyet
hassasiyet = st.sidebar.slider(
    "Hassasiyet (Eşik Değeri)", 
    0.1, 5.0, 1.5, 0.1
)

# 2. Lider Seçimi (YENİ!)
referans_modu = st.sidebar.radio(
    "Referans İmza Seçimi",
    ["Otomatik (Ortalama)", "İlk İmzayı Baz Al (1. Hafta)"]
)

manual_idx = None
if referans_modu == "İlk İmzayı Baz Al (1. Hafta)":
    manual_idx = 0

st.sidebar.divider()
detaylari_goster = st.sidebar.checkbox("📊 Sayısal Verileri Göster (Matrix)", value=True)

st.title("🎓 Akıllı İmza Yoklama Paneli")
uploaded_file = st.file_uploader("Yoklama Kağıdı", type=['jpg', 'png', 'jpeg'], label_visibility="collapsed")

if uploaded_file and model:
    with st.spinner('Analiz yapılıyor...'):
        try:
            tum_satirlar = kagit_parcala(uploaded_file)
            st.write(f"🔍 {len(tum_satirlar)} öğrenci satırı bulundu.")
            
            rapor = []
            
            for i, satir in enumerate(tum_satirlar):
                ogrenci_adi = f"Öğrenci {i + 1}"
                
                dolu_imzalar = []
                dolu_indexler = []
                gelmedi_sayisi = 0
                
                for h, hucre in enumerate(satir):
                    if h >= 14: break
                    if imza_bos_mu(hucre):
                        gelmedi_sayisi += 1
                    else:
                        dolu_imzalar.append(hucre)
                        dolu_indexler.append(h + 1)
                
                if len(dolu_imzalar) > 0:
                    sonuclar, matrix, lider = tutarlilik_analizi(dolu_imzalar, hassasiyet, manual_idx)
                else:
                    sonuclar, matrix, lider = [], None, 0
                
                gercek_sayisi = sum(sonuclar)
                sahte_sayisi = len(sonuclar) - gercek_sayisi
                sahte_haftalar = [str(dolu_indexler[k]) for k, val in enumerate(sonuclar) if not val]
                sahte_str = ", ".join(sahte_haftalar) if sahte_haftalar else "-"
                
                durum_ikonu = "✅" if sahte_sayisi == 0 else "⚠️"
                
                rapor.append({
                    "Durum": durum_ikonu,
                    "Öğrenci": ogrenci_adi,
                    "İmza Sayısı": len(dolu_imzalar),
                    "Kabul": gercek_sayisi,
                    "Red (Sahte)": sahte_sayisi,
                    "Şüpheli Haftalar": sahte_str
                })
                
                # --- MATRİS GÖSTERİMİ (HATA AYIKLAMA İÇİN KRİTİK) ---
                if detaylari_goster and matrix is not None:
                    with st.expander(f"📏 {ogrenci_adi} Analizi (Referans: {dolu_indexler[lider]}. Hafta)"):
                        st.write("Aşağıdaki tablo, imzalar arasındaki benzerlik farkını gösterir. Sayı ne kadar küçükse o kadar benzerdir.")
                        
                        cols = [f"Hafta {d}" for d in dolu_indexler]
                        df_matrix = pd.DataFrame(matrix, columns=cols, index=cols)
                        
                        # Lider sütununu işaretle
                        def highlight_col(x):
                            # Lider sütununu yeşil yap
                            c = 'background-color: #90EE90' if x.name == cols[lider] else ''
                            return [c] * len(x)
                        
                        # Değer hassasiyetten büyükse kırmızı yazı yap
                        def highlight_vals(val):
                            color = 'red' if val > hassasiyet else 'black'
                            weight = 'bold' if val > hassasiyet else 'normal'
                            return f'color: {color}; font-weight: {weight}'

                        st.dataframe(df_matrix.style.apply(highlight_col, axis=0).applymap(highlight_vals))
                        st.caption(f"Şu anki Hassasiyet Ayarı: {hassasiyet}. (Kırmızılar SAHTE kabul edilir)")

            if rapor:
                df_rapor = pd.DataFrame(rapor)
                def color_red(val):
                    return 'color: red; font-weight: bold' if val > 0 else ''
                st.dataframe(df_rapor.style.applymap(color_red, subset=['Red (Sahte)']))
            else:
                st.warning("İmza bulunamadı.")
                
        except Exception as e:
            st.error(f"Hata: {e}")

elif not model:
    st.error("Model dosyası bulunamadı!")