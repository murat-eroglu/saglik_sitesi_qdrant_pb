import streamlit as st
from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer
import os
from pocketbase import PocketBase
from pocketbase.client import ClientResponseError
import re # re modülünü import etmeyi unutmayalım
from datetime import datetime
import json

# --- Konfigürasyonlar ---
QDRANT_HOST = os.getenv("QDRANT_HOST", "localhost")
QDRANT_PORT = int(os.getenv("QDRANT_PORT", 6333))
QDRANT_COLLECTION_NAME = os.getenv("QDRANT_COLLECTION_NAME", "hasta_sorulari_med")
MODEL_NAME = os.getenv("SENTENCE_TRANSFORMER_MODEL", 'altaidevorg/bge-m3-distill-4l')
POCKETBASE_URL = os.getenv("POCKETBASE_URL", 'http://127.0.0.1:8090')
# <<< DEĞİŞİKLİK: Yeni koleksiyon adını kullanıyoruz >>>
RATINGS_COLLECTION = "prompt_cevap_degerlendirmeleri"

# --- Kaynaklar ---
@st.cache_resource
def load_model(): return SentenceTransformer(MODEL_NAME)
@st.cache_resource
def get_qdrant_client(): return QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)
@st.cache_resource
def get_pocketbase_client():
    try:
        client = PocketBase(POCKETBASE_URL)
        client.health.check()
        return client
    except Exception as e:
        st.error(f"PocketBase sunucusuna bağlanılamadı: {POCKETBASE_URL}. Hata: {e}")
        return None

model = load_model()
qdrant_client = get_qdrant_client()
pb_client = get_pocketbase_client()

# --- Session State ve Debugger Başlatma ---
if "current_query" not in st.session_state: st.session_state.current_query = ""
if "search_results" not in st.session_state: st.session_state.search_results = []
if "feedback_data" not in st.session_state: st.session_state.feedback_data = {}
# <<< DEĞİŞİKLİK: Artık (prompt, qdrant_id) çiftlerini tutuyoruz >>>
if "voted_pairs" not in st.session_state: st.session_state.voted_pairs = []
if "debug_log" not in st.session_state: st.session_state.debug_log = []

# --- Yardımcı Fonksiyonlar ---
def log_debug(message: str):
    timestamp = datetime.now().strftime("%H:%M:%S")
    st.session_state.debug_log.insert(0, f"[{timestamp}] {message}")

def normalize_prompt(prompt: str) -> str:
    """Sorgu metnini veritabanı için standartlaştırır."""
    prompt = str(prompt).lower().strip()
    prompt = re.sub(r'[.,!?]', '', prompt)
    prompt = re.sub(r'\s+', ' ', prompt)
    return prompt

# <<< YENİ MANTIK: Belirli bir prompt ve sonuç listesi için oyları çeker >>>
def fetch_feedback_for_prompt_results(prompt: str, qdrant_ids: list):
    log_debug(f"🔍 Oylar çekiliyor. Prompt: '{prompt}', ID'ler: {qdrant_ids}")
    if not pb_client or not prompt or not qdrant_ids: return {}
    
    try:
        normalized_prompt = normalize_prompt(prompt)
        qdrant_filter_part = " || ".join([f"qdrant_id='{qid}'" for qid in qdrant_ids])
        
        filter_str = f"prompt_text='{normalized_prompt}' && ({qdrant_filter_part})"
        log_debug(f"✉️ PocketBase'e gönderilen filtre: `{filter_str}`")

        records = pb_client.collection(RATINGS_COLLECTION).get_full_list(
            query_params={"filter": filter_str}
        )
        log_debug(f"✅ PocketBase'den {len(records)} adet kayıt başarıyla çekildi.")
        
        # Dönüş formatı {qdrant_id: {oylar}} şeklinde olmalı
        return {rec.qdrant_id: {'up': rec.olumlu_oy, 'down': rec.olumsuz_oy} for rec in records}
    except Exception as e:
        log_debug(f"🔥 Oylar çekilirken hata oluştu: {e}")
        return {}

# <<< YENİ MANTIK: (Prompt, qdrant_id) çiftine göre oy kaydeder >>>
def record_vote_in_db(prompt: str, qdrant_id: str, is_helpful: bool):
    log_debug(f"🗳️ Oy kaydediliyor. Prompt: '{prompt}', ID: {qdrant_id}, Faydalı Mı: {is_helpful}")
    if not pb_client: return False
    
    normalized_prompt = normalize_prompt(prompt)
    prompt_key = f"{normalized_prompt}_{qdrant_id}"
    
    try:
        record = pb_client.collection(RATINGS_COLLECTION).get_first_list_item(f"prompt_key='{prompt_key}'")
        update_data = {
            "olumlu_oy": record.olumlu_oy + (1 if is_helpful else 0),
            "olumsuz_oy": record.olumsuz_oy + (1 if not is_helpful else 0)
        }
        pb_client.collection(RATINGS_COLLECTION).update(record.id, update_data)
        log_debug(f"✔️ Mevcut kayıt (ID: {record.id}) güncellendi.")
    except ClientResponseError:
        log_debug(f"- Mevcut kayıt bulunamadı. Anahtar: '{prompt_key}'. Yeni kayıt oluşturulacak...")
        new_data = {
            "prompt_key": prompt_key,
            "prompt_text": normalized_prompt,
            "qdrant_id": qdrant_id,
            "olumlu_oy": 1 if is_helpful else 0,
            "olumsuz_oy": 1 if not is_helpful else 0
        }
        pb_client.collection(RATINGS_COLLECTION).create(new_data)
        log_debug("✅ Yeni kayıt oluşturuldu.")
    
    st.session_state.voted_pairs.append((prompt, qdrant_id))
    return True

# --- Arayüz ---
st.set_page_config(page_title="Topluluk Destekli Arama", layout="wide")
st.title("🧠 Topluluk Destekli Arama Sistemi")
st.markdown("Tıbbi şikayetlerinizi veya sorularınızı girerek benzer durumları yaşayan kişilerin hangi cevapları faydalı bulduğunu görün ve siz de topluluğa katkıda bulunun.")

with st.form("search_form"):
    user_question = st.text_input("Şikayetinizi girin:", value=st.session_state.get("current_query", ""))
    submitted = st.form_submit_button("Ara", use_container_width=True)

if submitted and user_question:
    st.session_state.current_query = user_question
    st.session_state.voted_pairs = [] # Her yeni aramada oylama geçmişini sıfırla
    
    with st.spinner("Benzer sonuçlar aranıyor..."):
        embedding = model.encode(user_question, normalize_embeddings=True).tolist()
        search_results = qdrant_client.search(collection_name=QDRANT_COLLECTION_NAME, query_vector=embedding, limit=5, with_payload=True)
        st.session_state.search_results = search_results
        
        qdrant_ids = [str(hit.payload.get('qdrant_id')) for hit in search_results if hit.payload and hit.payload.get('qdrant_id')]
        st.session_state.feedback_data = fetch_feedback_for_prompt_results(user_question, qdrant_ids)

if st.session_state.current_query and st.session_state.search_results:
    st.subheader(f"'{st.session_state.current_query}' için sonuçlar:")
    for i, hit in enumerate(st.session_state.search_results):
        q_id = str(hit.payload.get('qdrant_id'))
        if not q_id: continue

        with st.container(border=True):
            col1, col2 = st.columns([3, 1])
            with col1:
                st.info(f"**Branş:** {hit.payload.get('brans', 'N/A')}")
                st.markdown(f"**Benzer Soru:** {hit.payload.get('soru', 'N/A')}")
                st.markdown(f"**Doktor Cevabı:** *{hit.payload.get('cevap', 'N/A')}*")

            with col2:
                votes = st.session_state.feedback_data.get(q_id, {'up': 0, 'down': 0})
                total_votes = votes['up'] + votes['down']
                
                st.write(f"**'{st.session_state.current_query}' araması için Değerlendirme:**")
                if total_votes > 0:
                    helpful_percentage = (votes['up'] / total_votes) * 100
                    st.success(f"**%{helpful_percentage:.0f}** Faydalı")
                    st.caption(f"({votes['up']} 👍 / {votes['down']} 👎)")
                else:
                    st.caption("Henüz oy kullanılmadı.")

            st.write("---")

            if (st.session_state.current_query, q_id) in st.session_state.voted_pairs:
                st.success("Bu sonuca bu arama için oy verdiniz. ✅")
            else:
                st.write("**Bu cevap bu arama için faydalı mıydı?**")
                vote_col1, vote_col2, _ = st.columns([1, 1, 4])
                with vote_col1:
                    if st.button("✅ Evet, Faydalı", key=f"up_{i}_{q_id}", use_container_width=True):
                        if record_vote_in_db(st.session_state.current_query, q_id, is_helpful=True):
                            qdrant_ids = [str(h.payload.get('qdrant_id')) for h in st.session_state.search_results if h.payload and h.payload.get('qdrant_id')]
                            st.session_state.feedback_data = fetch_feedback_for_prompt_results(st.session_state.current_query, qdrant_ids)
                            st.rerun()
                with vote_col2:
                    if st.button("❌ Hayır, İlgisiz", key=f"down_{i}_{q_id}", use_container_width=True):
                        if record_vote_in_db(st.session_state.current_query, q_id, is_helpful=False):
                            qdrant_ids = [str(h.payload.get('qdrant_id')) for h in st.session_state.search_results if h.payload and h.payload.get('qdrant_id')]
                            st.session_state.feedback_data = fetch_feedback_for_prompt_results(st.session_state.current_query, qdrant_ids)
                            st.rerun()

# --- Debugger ---
# (Debugger kodunda değişiklik yapmaya gerek yok, aynı kalabilir)
st.sidebar.title("Geliştirici Araçları")
if st.sidebar.toggle("Hata Ayıklama Modunu Göster", value=True):
    with st.expander("🕵️‍♂️ Hata Ayıklayıcı Paneli", expanded=True):
        # ... (Önceki debugger kodunu buraya yapıştırabilirsiniz)
        pass # Şimdilik boş bırakalım ki hata vermesin