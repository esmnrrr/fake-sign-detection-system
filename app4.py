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

# --- GÖRÜNTÜ İŞLEME ---
def preprocess_with_visual(image_cv2):
    if len(image_cv2.shape) == 3:
        gray = cv2.cvtColor(image_cv2, cv2.COLOR_BGR2GRAY)
    else:
        gray = image_cv2
        
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    
    # Çizgi temizliği
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        if (w > 30 and h < 5) or (h > 30 and w < 5): 
            cv2.drawContours(binary, [c], -1, 0, -1)

    coords = cv2.findNonZero(binary)
    if coords is not None:
        x, y, w, h = cv2.boundingRect(coords)
        if w < 5 or h < 5: 
            crop = binary
        else:
            crop = binary[y:y+h, x:x+w]
    else:
        crop = binary

    tuval = np.zeros((105, 105), dtype=np.uint8)
    h_c, w_c = crop.shape
    scale = min(90 / h_c, 90 / w_c) 
    new_h, new_w = int(h_c * scale), int(w_c * scale)
    
    if new_h > 0 and new_w > 0:
        resized_crop = cv2.resize(crop, (new_w, new_h))
        y_offset = (105 - new_h) // 2
        x_offset = (105 - new_w) // 2
        tuval[y_offset:y_offset+new_h, x_offset:x_offset+new_w] = resized_crop
    
    img_pil = Image.fromarray(tuval)
    transform = transforms.Compose([transforms.ToTensor()])
    tensor = transform(img_pil).unsqueeze(0).to(DEVICE)
    return tensor, tuval

def imza_bos_mu(image_cv2):
    edges = cv2.Canny(image_cv2, 50, 150)
    return np.sum(edges > 0) < 30

def kagit_parcala(image_file, skip_rows):
    """
    skip_rows: Kullanıcının seçtiği atlanacak başlık sayısı
    """
    file_bytes = np.asarray(bytearray(image_file.read()), dtype=np.uint8)
    orijinal = cv2.imdecode(file_bytes, 1)
    gray = cv2.cvtColor(orijinal, cv2.COLOR_BGR2GRAY)
    
    thresh = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY_INV)[1]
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
    
    # --- BURASI DEĞİŞTİ ---
    # Kullanıcının girdiği sayı kadar satırı baştan atlıyoruz
    for idx, satir in enumerate(satirlar):
        if idx < skip_rows: continue # <-- Dinamik atlama
        
        if len(satir) < 5: continue 
        
        satir.sort(key=lambda k: k[0])
        satir_resimleri = []
        if len(satir) > 14: satir = satir[-14:] 
            
        for (x,y,w,h) in satir:
            pad_x = 10 if w > 30 else 2
            pad_y = 10 if h > 30 else 2
            crop = orijinal[y+pad_y : y+h-pad_y, x+pad_x : x+w-pad_x]
            satir_resimleri.append(crop)
        final_hucreler.append(satir_resimleri)
    return final_hucreler

def tutarlilik_analizi(imza_listesi, threshold, manual_leader_idx=None):
    n = len(imza_listesi)
    if n < 2: return [True] * n, None, 0, []
    
    vektorler = []
    gorseller = []
    
    for img in imza_listesi:
        tensor, tuval = preprocess_with_visual(img)
        with torch.no_grad():
            vektor = model.forward_one(tensor)
        vektorler.append(vektor)
        gorseller.append(tuval)
        
    mesafe_matrisi = np.zeros((n, n))
    toplam_uzakliklar = np.zeros(n)
    
    for i in range(n):
        for j in range(n):
            if i != j:
                dist = F.pairwise_distance(vektorler[i], vektorler[j]).item()
                mesafe_matrisi[i][j] = dist
                toplam_uzakliklar[i] += dist
    
    lider_index = 0
    if manual_leader_idx is not None and manual_leader_idx < n:
        lider_index = manual_leader_idx
    else:
        lider_index = np.argmin(toplam_uzakliklar)
        
    sonuclar = []
    for i in range(n):
        if i == lider_index:
            sonuclar.append(True)
            continue
        dist = mesafe_matrisi[i][lider_index]
        if dist > threshold:
            sonuclar.append(False)
        else:
            sonuclar.append(True)
            
    return sonuclar, mesafe_matrisi, lider_index, gorseller

# --- WEB ARAYÜZÜ ---
st.set_page_config(page_title="İmza Yoklama Sistemi", layout="wide")
st.sidebar.title("⚙️ Ayarlar")

# 1. BAŞLIK AYARI (YENİ!)
# Varsayılanı 3, ama sen bunu azaltarak kaymayı düzeltebilirsin
skip_rows = st.sidebar.number_input("Baştan Kaç Satır Atlanacak? (Başlık)", min_value=0, max_value=10, value=3)

hassasiyet = st.sidebar.slider("Hassasiyet (Eşik Değeri)", 0.1, 5.0, 1.5, 0.1)

referans_modu = st.sidebar.radio("Referans İmza Seçimi", ["Otomatik", "1. Hafta (Manuel)"])
manual_idx = 0 if referans_modu == "1. Hafta (Manuel)" else None

detaylari_goster = st.sidebar.checkbox("📊 Detaylı Analiz (Röntgen)", value=True)

st.title("🎓 Akıllı İmza Yoklama Paneli")
uploaded_file = st.file_uploader("Yoklama Kağıdı", type=['jpg', 'png', 'jpeg'], label_visibility="collapsed")

if uploaded_file and model:
    with st.spinner('Analiz yapılıyor...'):
        try:
            # Fonksiyona kullanıcı ayarını gönderiyoruz
            tum_satirlar = kagit_parcala(uploaded_file, skip_rows)
            st.write(f"🔍 {len(tum_satirlar)} öğrenci satırı tespit edildi. (Atlanan Başlık: {skip_rows})")
            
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
                    sonuclar, matrix, lider, gorseller = tutarlilik_analizi(dolu_imzalar, hassasiyet, manual_idx)
                else:
                    sonuclar, matrix, lider, gorseller = [], None, 0, []
                
                gercek_sayisi = sum(sonuclar)
                sahte_sayisi = len(sonuclar) - gercek_sayisi
                sahte_haftalar = [str(dolu_indexler[k]) for k, val in enumerate(sonuclar) if not val]
                sahte_str = ", ".join(sahte_haftalar) if sahte_haftalar else "-"
                
                rapor.append({
                    "Durum": "✅" if sahte_sayisi == 0 else "⚠️",
                    "Öğrenci": ogrenci_adi,
                    "Red (Sahte)": sahte_sayisi,
                    "Şüpheli Haftalar": sahte_str
                })
                
                if detaylari_goster and matrix is not None:
                    with st.expander(f"🩻 {ogrenci_adi} - Görsel Röntgen"):
                        cols = st.columns(4)
                        for idx, (img, res) in enumerate(zip(gorseller, sonuclar)):
                            if idx == lider: continue
                            with cols[idx % 4]:
                                combined = np.hstack((gorseller[lider], img))
                                st.image(combined, caption=f"Lider vs Hafta {dolu_indexler[idx]}", width=200)
                                dist = matrix[idx][lider]
                                renk = "red" if dist > hassasiyet else "green"
                                durum = "SAHTE" if dist > hassasiyet else "GERÇEK"
                                st.markdown(f"**Mesafe: {dist:.2f}** : {renk}[**{durum}**]")
                                st.divider()

            if rapor:
                df_rapor = pd.DataFrame(rapor)
                st.dataframe(df_rapor)
            else:
                st.warning("İmza bulunamadı.")
                
        except Exception as e:
            st.error(f"Hata: {e}")

elif not model:
    st.error("Model dosyası bulunamadı!")