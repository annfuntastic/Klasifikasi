import re
import html
import unicodedata
import pandas as pd
import emoji
from bs4 import BeautifulSoup
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory

# ==========================================
# 1. INISIALISASI KAMUS & TOOLS
# ==========================================
# Kamus normalisasi bahasa gaul/singkatan (bisa ditambah sesuai kebutuhan)
SLANG_DICT = {
    "yg": "yang", "dg": "dengan", "dgn": "dengan", "tdk": "tidak", "gak": "tidak",
    "ga": "tidak", "gk": "tidak", "nggak": "tidak", "g": "tidak", "bgt": "banget",
    "bngt": "banget", "tp": "tapi", "tpi": "tapi", "klo": "kalau", "kl": "kalau",
    "kalo": "kalau", "krn": "karena", "karna": "karena", "sdh": "sudah", "udh": "sudah",
    "udah": "sudah", "blm": "belum", "blom": "belum", "utk": "untuk", "u/": "untuk",
    "sy": "saya", "aku": "saya", "gw": "saya", "gue": "saya", "lu": "kamu",
    "lo": "kamu", "elu": "kamu", "sm": "sama", "ama": "sama", "dr": "dari",
    "dri": "dari", "jd": "jadi", "jdi": "jadi", "bs": "bisa", "bisa": "bisa",
    "lg": "lagi", "lgi": "lagi", "org": "orang", "orng": "orang", "aj": "saja",
    "aja": "saja", "ajah": "saja", "emg": "memang", "emang": "memang", "gmn": "gimana",
    "gimana": "bagaimana", "knp": "kenapa", "kenapa": "mengapa", "wkwk": "tertawa",
    "wkwkwk": "tertawa", "haha": "tertawa", "hehe": "tertawa", "mantap": "bagus",
    "mantul": "bagus", "gacor": "bagus", "jp": "jackpot", "wd": "withdraw",
    "depo": "deposit", "slot": "judi", "situs": "website", "link": "tautan"
}

# Inisialisasi Sastrawi (khusus untuk pipeline TextCNN)
stopword_factory = StopWordRemoverFactory()
stopword_remover = stopword_factory.create_stop_word_remover()
stemmer_factory = StemmerFactory()
stemmer = stemmer_factory.create_stemmer()


# ==========================================
# 2. FUNGSI PEMBERSIHAN DASAR (SHARED)
# ==========================================
def base_cleaning(text):
    if not isinstance(text, str):
        return ""
    
    # 1. Decode HTML entities (misal &amp; menjadi &, &quot; menjadi ")
    text = html.unescape(text)
    
    # 2. Hapus tag HTML (misal <a href="...">1:40</a> -> 1:40 atau hapus timestamp)
    soup = BeautifulSoup(text, "html.parser")
    text = soup.get_text(separator=" ")
    
    # 3. Normalisasi Unicode (mengubah font unik/fancy text seperti 𝔓𝔘𝔏𝔄𝔘 menjadi huruf normal)
    text = unicodedata.normalize('NFKC', text)
    
    # 4. Hapus URL / tautan mentah (http://, https://, www.)
    text = re.sub(r'http\S+|www\.\S+', ' ', text)
    
    # 5. Hapus mention (@username) dan hashtag (#tag)
    text = re.sub(r'@\w+|#\w+', ' ', text)
    
    # 6. Hapus timestamp video (misal 1:40, 12:05:10)
    text = re.sub(r'\b\d{1,2}:\d{2}(?::\d{2})?\b', ' ', text)
    
    # 7. Case folding (huruf kecil semua)
    text = text.lower()
    
    # 8. Reduksi karakter berulang (misal: "bujanggggg" -> "bujangg", "wkwkwkwk" -> "wkwk")
    text = re.sub(r'(.)\1{2,}', r'\1\1', text)
    
    # 9. Normalisasi kata slang/singkatan
    words = text.split()
    words = [SLANG_DICT.get(word, word) for word in words]
    text = " ".join(words)
    
    # 10. Hapus spasi berlebih
    text = re.sub(r'\s+', ' ', text).strip()
    return text


# ==========================================
# 3. PIPELINE KHUSUS INDOBERT
# ==========================================
def preprocess_for_indobert(text):
    text = base_cleaning(text)
    
    # Konversi emoji menjadi deskripsi teks agar konteks emosi tetap terbaca IndoBERT
    # Contoh: 😂 -> :face_with_tears_of_joy: -> face with tears of joy
    text = emoji.demojize(text, delimiters=(" ", " "))
    text = text.replace("_", " ")
    
    # Pertahankan tanda baca dasar (. , ! ? -) karena IndoBERT memahami struktur kalimat
    text = re.sub(r'[^a-z0-9\s.,!?-]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


# ==========================================
# 4. PIPELINE KHUSUS TEXTCNN
# ==========================================
def preprocess_for_textcnn(text, use_stemming=False):
    text = base_cleaning(text)
    
    # Hapus emoji sepenuhnya untuk mengurangi dimensi vocabulary CNN
    text = emoji.replace_emoji(text, replace=' ')
    
    # Hapus semua angka dan tanda baca (hanya sisakan huruf a-z)
    text = re.sub(r'[^a-z\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    
    # Hapus stopword (kata umum tidak bermakna seperti "yang", "di", "ke")
    text = stopword_remover.remove(text)
    
    # Opsional: Stemming (mengubah kata berimbuhan menjadi kata dasar)
    # Catatan: Proses stemming Sastrawi cukup lambat untuk 29.000+ baris
    if use_stemming:
        text = stemmer.stem(text)
        
    text = re.sub(r'\s+', ' ', text).strip()
    return text


# ==========================================
# 5. EKSEKUSI PIPELINE PADA DATASET
# ==========================================
import os
# ... (impor & fungsi-fungsi di atas tetap sama) ...

# ==========================================
# 5. EKSEKUSI PIPELINE PADA DATASET
# ==========================================
if __name__ == "__main__":
    # Mengarah ke folder 'data/' di dalam direktori Skripsi_2
    input_path = os.path.join("data", "dataset_testing.csv")
    output_path = os.path.join("data", "dataset_cleaned.csv")

    print(f"Memuat dataset dari: {input_path}...")
    df = pd.read_csv(input_path)
    print(f"Jumlah baris awal: {len(df)}")

    # A. Pembersihan Struktur & Label Dataset
    df = df[['id_Comment', 'id_label']].copy()
    df['id_label'] = df['id_label'].astype(str).str.strip()
    df = df[df['id_label'].isin(['0', '1'])].copy()
    df['id_label'] = df['id_label'].astype(int)
    df.dropna(subset=['id_Comment'], inplace=True)

    # B. Terapkan Preprocessing IndoBERT & TextCNN
    print("Memproses teks untuk IndoBERT...")
    df['text_indobert'] = df['id_Comment'].apply(preprocess_for_indobert)

    print("Memproses teks untuk TextCNN...")
    df['text_textcnn'] = df['id_Comment'].apply(lambda x: preprocess_for_textcnn(x, use_stemming=False))

    # C. Pembersihan Pasca-Preprocessing
    df = df[(df['text_indobert'].str.len() > 0) & (df['text_textcnn'].str.len() > 0)].copy()
    df.drop_duplicates(subset=['text_indobert'], keep='first', inplace=True)
    df.reset_index(drop=True, inplace=True)

    # D. Simpan Hasil ke dalam folder 'data/'
    df.to_csv(output_path, index=False)

    print("\n=== RINGKASAN HASIL PREPROCESSING ===")
    print(f"Jumlah baris bersih akhir : {len(df)}")
    print("Distribusi Label:")
    print(df['id_label'].value_counts())
    print(f"\nFile berhasil disimpan ke: {output_path}")
    print("\nContoh 5 data hasil preprocessing:")
    print(df[['id_Comment', 'text_indobert', 'text_textcnn', 'id_label']].head())