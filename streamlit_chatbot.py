import json
import re
import time
import urllib.error
import urllib.request

import streamlit as st
from langchain_community.llms import Ollama
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS


INDEX_PATH = "faiss_index"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
OLLAMA_TAGS_URL = "http://localhost:11434/api/tags"

RECOMMENDED_MODELS = [
    "llama3.1:8b",
    "llama3:8b",
    "llama3.2:3b",
    "qwen2.5:7b",
    "qwen2.5:3b",
    "mistral:7b",
    "phi3:mini",
    "llama3.2:1b",
    "tinyllama:latest",
]


st.set_page_config(page_title="BNA Agent Assistant", layout="wide")

st.markdown(
    """
    <style>
        html, body, [data-testid="stAppViewContainer"], .stApp {
            height: 100%;
            overflow: hidden;
        }

        [data-testid="stAppViewContainer"] > .main {
            overflow: hidden;
        }

        .main .block-container {
            max-width: 980px;
            height: 100vh;
            padding-top: 1.2rem;
            padding-bottom: 5.25rem;
            overflow: hidden;
        }

        [data-testid="stHeader"] {
            background: transparent;
        }

        [data-testid="stSidebarContent"] {
            overflow-y: auto;
        }

        [data-testid="stChatInput"] {
            max-width: 980px;
            margin: 0 auto;
        }

        div[data-testid="stVerticalBlockBorderWrapper"] {
            border-color: #d8dee8;
            border-radius: 8px;
        }

        div[data-testid="stVerticalBlockBorderWrapper"] > div {
            border-radius: 8px;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner=False)
def load_embeddings():
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
    )


@st.cache_resource(show_spinner=False)
def load_vectorstore(_embedding):
    return FAISS.load_local(
        INDEX_PATH,
        _embedding,
        allow_dangerous_deserialization=True,
    )


@st.cache_data(ttl=15, show_spinner=False)
def get_installed_ollama_models():
    try:
        with urllib.request.urlopen(OLLAMA_TAGS_URL, timeout=2) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError):
        return []

    models = []
    for item in payload.get("models", []):
        name = item.get("name")
        if name:
            models.append(name)
    return sorted(set(models))


def build_model_options(installed_models):
    options = []

    for model in RECOMMENDED_MODELS:
        if model in installed_models and model not in options:
            options.append(model)

    for model in installed_models:
        if model not in options:
            options.append(model)

    if not options:
        options = RECOMMENDED_MODELS.copy()

    return options


def default_model_index(model_options):
    for preferred in RECOMMENDED_MODELS:
        if preferred in model_options:
            return model_options.index(preferred)
    return 0


def normalize_text(text, limit=None):
    text = re.sub(r"\s+", " ", (text or "")).strip()
    if limit and len(text) > limit:
        return text[:limit].rsplit(" ", 1)[0] + "..."
    return text


def is_useful_chunk(text):
    clean = normalize_text(text)
    if len(clean) < 80:
        return False
    if len(clean) < 180 and clean.upper() == clean:
        return False
    return True


def enhanced_retrieval(db, query, k=4):
    fetch_k = max(k * 3, 8)

    try:
        docs = db.max_marginal_relevance_search(query, k=k, fetch_k=fetch_k)
    except Exception:
        docs = db.similarity_search(query, k=fetch_k)

    useful_docs = []
    seen = set()
    for doc in docs:
        content = normalize_text(doc.page_content)
        dedupe_key = (doc.metadata.get("source", ""), content[:180])
        if dedupe_key in seen or not is_useful_chunk(content):
            continue

        seen.add(dedupe_key)
        useful_docs.append(doc)
        if len(useful_docs) == k:
            break

    return useful_docs or docs[:k]


def format_source(doc):
    source = doc.metadata.get("source", "source inconnue")
    page = doc.metadata.get("page")
    if page is not None:
        return f"{source}, page {page}"
    return source


def build_context(docs, max_chars_per_doc=1600):
    context_parts = []
    for index, doc in enumerate(docs, start=1):
        source = format_source(doc)
        content = normalize_text(doc.page_content, limit=max_chars_per_doc)
        context_parts.append(f"[Document {index} | Source: {source}]\n{content}")
    return "\n\n".join(context_parts)


def build_prompt(question, docs):
    context = build_context(docs)
    return f"""Tu es l'assistant interne de la Banque Nationale Agricole (BNA).
Ta mission est de repondre en francais clair, uniquement avec les extraits fournis.

Contexte documentaire:
{context}

Question de l'utilisateur:
{question}

Regles de reponse:
1. Reponds seulement avec les informations presentes dans le contexte.
2. Si la reponse n'est pas dans les documents, dis clairement: "Je n'ai pas trouve cette information dans les documents fournis."
3. Donne une reponse directe au debut, puis les details utiles.
4. Cite les sources sous la forme "(Source: nom du document)" pour chaque information importante.
5. Si les documents se contredisent ou sont incomplets, signale-le.
6. Evite les generalites, les suppositions et les phrases vagues.
7. Structure la reponse avec des puces courtes quand cela aide la lecture.

Reponse:"""


def make_llm(model_name, temperature):
    return Ollama(
        model=model_name,
        temperature=temperature,
        num_ctx=4096,
        num_predict=700,
    )


if "messages" not in st.session_state:
    st.session_state.messages = []


installed_models = get_installed_ollama_models()
model_options = build_model_options(installed_models)

with st.sidebar:
    st.header("Parametres")
    retrieval_count = st.slider("Documents a consulter", 1, 6, 4)
    temperature = st.slider("Creativite des reponses", 0.0, 0.8, 0.2, 0.05)

    if installed_models:
        st.success(f"{len(installed_models)} modele(s) Ollama detecte(s).")
    else:
        st.warning("Ollama ne repond pas encore. Lancez Ollama puis installez un modele recommande.")

    model_choice = st.selectbox(
        "Modele Ollama",
        model_options,
        index=default_model_index(model_options),
        help="Les modeles installes localement sont proposes en premier. Llama 3.2 3B, Qwen 2.5 3B/7B ou Mistral 7B donnent de meilleurs resultats que TinyLlama.",
    )

    st.caption("Modeles recommandes: llama3.2:3b, qwen2.5:3b, qwen2.5:7b, mistral:7b.")

    if st.button("Effacer la conversation", use_container_width=True):
        st.session_state.messages = []
        st.rerun()


st.title("BNA Agent Assistant")
st.caption("Posez vos questions sur les documents indexes de la BNA.")

with st.spinner("Chargement de l'index documentaire..."):
    embedding = load_embeddings()
    db = load_vectorstore(embedding)

llm = make_llm(model_choice, temperature)

chat_area = st.container(height=560, border=True)

with chat_area:
    if not st.session_state.messages:
        st.info("Posez une question pour interroger les documents existants.")

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])


if prompt := st.chat_input("Posez votre question ici"):
    st.session_state.messages.append({"role": "user", "content": prompt})

    with chat_area:
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            message_placeholder = st.empty()
            full_response = ""

            retrieval_start = time.time()
            try:
                docs = enhanced_retrieval(db, prompt, k=retrieval_count)
            except Exception as exc:
                docs = []
                st.error(f"Erreur de recherche: {exc}")
            retrieval_time = time.time() - retrieval_start

            if not docs:
                full_response = (
                    "Je n'ai pas trouve de document pertinent pour repondre a cette question. "
                    "Essayez de reformuler avec des mots proches des documents indexes."
                )
                message_placeholder.markdown(full_response)
            else:
                generation_start = time.time()
                try:
                    for chunk in llm.stream(build_prompt(prompt, docs)):
                        full_response += chunk
                        message_placeholder.markdown(full_response + "...")

                    generation_time = time.time() - generation_start
                    message_placeholder.markdown(full_response)
                    st.caption(
                        f"Recherche: {retrieval_time:.2f}s | "
                        f"Generation: {generation_time:.2f}s | "
                        f"Documents: {len(docs)} | Modele: {model_choice}"
                    )

                    with st.expander("Voir les documents consultes"):
                        for index, doc in enumerate(docs, start=1):
                            st.write(f"**Document {index}:** {format_source(doc)}")
                            st.text_area(
                                f"Extrait {index}",
                                normalize_text(doc.page_content),
                                height=150,
                                key=f"doc_{len(st.session_state.messages)}_{index}",
                            )
                except Exception as exc:
                    full_response = (
                        f"Erreur avec le modele Ollama '{model_choice}': {exc}\n\n"
                        "Verifiez que Ollama est lance et que ce modele est installe. "
                        "Exemples utiles: `ollama pull llama3.2:3b` ou `ollama pull qwen2.5:3b`."
                    )
                    message_placeholder.markdown(full_response)

    st.session_state.messages.append({"role": "assistant", "content": full_response})
    st.rerun()
