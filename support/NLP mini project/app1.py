import streamlit as st
import tempfile, os, re
import numpy as np
import networkx as nx
from PyPDF2 import PdfReader
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import hdbscan
import requests


# -------------------------------
# PDF and Text Utilities
# -------------------------------
def extract_text_from_pdf(file_path: str) -> str:
    reader = PdfReader(file_path)
    text = ""
    for page in reader.pages:
        text += page.extract_text() or ""
    return re.sub(r"\s+", " ", text).strip()


def chunk_text(text: str, chunk_size=800, overlap=150):
    words = text.split()
    chunks = []
    i = 0
    while i < len(words):
        chunk = " ".join(words[i:i + chunk_size])
        chunks.append(chunk)
        i += chunk_size - overlap
    return chunks


# -------------------------------
# Embedding and Clustering
# -------------------------------
@st.cache_resource
def get_embedder():
    return SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")


def embed_chunks(chunks, embedder):
    return embedder.encode(chunks, convert_to_numpy=True, normalize_embeddings=True)


def build_graph(chunks, embeddings, min_cluster_size=5):
    clusterer = hdbscan.HDBSCAN(min_cluster_size=min_cluster_size)
    labels = clusterer.fit_predict(embeddings)
    G = nx.Graph()

    for i, text in enumerate(chunks):
        G.add_node(i, text=text, cluster=int(labels[i]))

    sim = cosine_similarity(embeddings)
    for i in range(len(sim)):
        for j in np.argsort(sim[i])[-4:]:
            if i != j and sim[i, j] > 0.5:
                G.add_edge(i, j, weight=float(sim[i, j]))
    return G, labels


# -------------------------------
# Retrieval
# -------------------------------
def retrieve_similar(query, embedder, chunks, embeddings, top_k=5):
    q_emb = embedder.encode([query], convert_to_numpy=True, normalize_embeddings=True)
    sims = cosine_similarity(q_emb, embeddings)[0]
    top_idx = np.argsort(sims)[::-1][:top_k]
    return [(chunks[i], float(sims[i]), i) for i in top_idx]


# -------------------------------
# OpenRouter / OpenAI-compatible HTTP LLM call
# -------------------------------
def generate_answer_openrouter(api_key: str, model: str, api_base: str, query: str, context: str, max_tokens: int = 400, temperature: float = 0.0) -> str:
    """Call an OpenAI-compatible API (for example OpenRouter) via HTTP and return the assistant text.

    Expects the provider to implement the Chat Completions API (POST /v1/chat/completions).
    """
    prompt_system = "You are a knowledgeable assistant. Use the given context to answer naturally and precisely."
    user_content = f"Context:\n{context}\n\nQuestion: {query}\nAnswer:"
    url = api_base.rstrip("/") + "/v1/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": prompt_system},
            {"role": "user", "content": user_content},
        ],
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    try:
        resp = requests.post(url, headers=headers, json=payload, timeout=120)
        resp.raise_for_status()
        data = resp.json()
        # Typical OpenAI-style response
        if "choices" in data and len(data["choices"]) > 0:
            choice = data["choices"][0]
            if isinstance(choice.get("message"), dict) and "content" in choice["message"]:
                return choice["message"]["content"].strip()
            if "text" in choice:
                return choice["text"].strip()
        # Fallback: return stringified JSON
        return str(data)
    except Exception as e:
        return f"Error calling OpenRouter/OpenAI-compatible API: {e}"


# -------------------------------
# Streamlit App
# -------------------------------
st.set_page_config(page_title="Study-Point RAG+ (Free, Local)", layout="wide")
st.title("📚 Study-Point AI — Local Knowledge Graph Chatbot")

with st.sidebar:
    st.header("Configuration")
    chunk_size = st.slider("Chunk size (words)", 200, 1500, 800)
    overlap = st.slider("Overlap (words)", 0, 400, 150)
    min_cluster = st.slider("Min cluster size (HDBSCAN)", 2, 50, 5)
    top_k = st.slider("Top K retrieved contexts", 1, 20, 5)
    st.markdown("### LLM / OpenRouter settings")
    api_key = st.text_input("OpenRouter API key (or OpenAI-compatible key)", type="password")
    api_base = st.text_input("API base URL", value="https://api.openrouter.ai")
    model = st.text_input("Model name", value="openai/gpt-oss-20b:free")

uploaded_file = st.file_uploader("Upload your PDF", type=["pdf"])

if uploaded_file and st.button("Process PDF"):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(uploaded_file.read())
        tmp_path = tmp.name

    text = extract_text_from_pdf(tmp_path)
    os.unlink(tmp_path)

    st.info("Chunking text...")
    chunks = chunk_text(text, chunk_size=chunk_size, overlap=overlap)
    embedder = get_embedder()
    st.info("Generating embeddings...")
    embeddings = embed_chunks(chunks, embedder)

    st.info("Clustering and building knowledge graph...")
    G, labels = build_graph(chunks, embeddings, min_cluster_size=min_cluster)

    st.session_state["chunks"] = chunks
    st.session_state["embeddings"] = embeddings
    st.session_state["graph"] = G
    st.success("✅ Knowledge graph successfully built!")


if "graph" in st.session_state:
    st.markdown("---")
    st.header("💬 Chat with your PDF")

    query = st.text_input("Ask a question about your PDF:")

    if query:
        embedder = get_embedder()
        chunks = st.session_state["chunks"]
        embeddings = st.session_state["embeddings"]

        results = retrieve_similar(query, embedder, chunks, embeddings, top_k=top_k)

        st.markdown("### 🔍 Source Contexts")
        for text, score, idx in results:
            st.markdown(
                f'<div style="display:inline-block; background-color:#eef; padding:6px 10px; margin:3px; border-radius:10px;">Chunk #{idx} (score={score:.3f})</div>',
                unsafe_allow_html=True,
            )

        context = "\n\n".join([r[0] for r in results])

        if not api_key:
            st.error("OpenRouter API key is required in the sidebar to generate answers.")
        else:
            with st.spinner("Generating response via OpenRouter/OpenAI-compatible API..."):
                answer = generate_answer_openrouter(api_key=api_key, model=model, api_base=api_base, query=query, context=context)

        st.subheader("🧠 Answer")
        st.write(answer)
