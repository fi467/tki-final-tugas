import streamlit as st
import pandas as pd, numpy as np, torch, re, os
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory

st.set_page_config(page_title="Semantic Search Kuliner", layout="wide")
st.title("🍜 Sistem Temu Kembali — Domain Kuliner (Ayam)")
st.caption("BM25 • Semantic Search (Sentence Transformers) • Hybrid RRF")

@st.cache_resource
def load_all():
    # Load dataset
    df = pd.read_csv("dataset_kuliner_ayam.csv")
    df = df.dropna(subset=["title", "content"]).reset_index(drop=True)
    df["doc_id"] = df["doc_id"].astype(str)
    df["title"] = df["title"].astype(str).str.strip()
    df["content"] = df["content"].astype(str).str.replace(r"\s+", " ", regex=True).str.strip()

    # Preprocessing klasik
    stemmer = StemmerFactory().create_stemmer()
    stop = set(StopWordRemoverFactory().get_stop_words())
    stop.update(["bahan", "langkah", "pembuatan", "resep", "cara", "buat", "masak", "masakan"])

    def prep(t):
        t = re.sub(r"[^a-z\s]", " ", t.lower())
        return [stemmer.stem(w) for w in t.split() if len(w) > 2 and w not in stop]

    df["tokens"] = df["content"].apply(prep)

    # BM25
    bm25 = BM25Okapi(df["tokens"].tolist())

    # Model Semantic
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SentenceTransformer(
        "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        device=device
    )

    # Chunking
    chunks, cidx = [], []
    for i, r in df.iterrows():
        w = r["content"].split()
        for j in range(0, len(w), 60):
            chunks.append(f"{r['title']}. {' '.join(w[j:j+80])}")
            cidx.append(i)

    # Cache embedding ke .npy
    cache_file = f"emb_{len(df)}docs_{len(chunks)}chunks.npy"
    if os.path.exists(cache_file):
        print(f"📦 Load embedding dari cache: {cache_file}")
        emb = np.load(cache_file)
    else:
        print(f"⏳ Menghitung embedding {len(chunks)} chunk (pertama kali, ~1 menit)...")
        emb = model.encode(chunks, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=True)
        np.save(cache_file, emb)
        print(f"💾 Embedding disimpan: {cache_file}")

    return df, bm25, model, emb, np.array(cidx), prep


with st.spinner("Memuat dataset & model... (pertama kali ~1 menit)"):
    df, bm25, model, emb, cidx, prep = load_all()

N = len(df)

def rank_bm25(q):
    s = bm25.get_scores(prep(q)) if prep(q) else np.zeros(N)
    return np.argsort(-s)

def rank_sem(q):
    qv = model.encode([q], normalize_embeddings=True, convert_to_numpy=True)[0]
    sims = emb @ qv
    ds = np.full(N, -1.0)
    np.maximum.at(ds, cidx, sims)
    return np.argsort(-ds)

def rank_hybrid(q):
    fused = {}
    for arr in [rank_bm25(q), rank_sem(q)]:
        for rank, idx in enumerate(arr, 1):
            fused[idx] = fused.get(idx, 0) + 1 / (60 + rank)
    return sorted(fused, key=lambda x: -fused[x])

with st.sidebar:
    metode = st.radio("Metode", ["Hybrid (RRF)", "Semantic", "BM25"])
    top_k = st.slider("Top-K", 3, 10, 5)
    st.caption(f"Total dokumen: {N}")

q = st.text_input("Masukkan query kuliner:", "resep ayam goreng pedas")

if q.strip():
    order = {"BM25": rank_bm25, "Semantic": rank_sem, "Hybrid (RRF)": rank_hybrid}[metode](q)[:top_k]
    for rank, idx in enumerate(order, 1):
        r = df.iloc[idx]
        st.markdown(f"### {rank}. {r['title']}")
        st.write(r["content"][:400] + "...")
        st.caption(f"`doc_id`: {r['doc_id']} | [Sumber]({r['url']})")
        st.divider()