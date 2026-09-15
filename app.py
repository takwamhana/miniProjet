import json
import logging
import os
import re
import time
import urllib.error
import urllib.request
from datetime import datetime

from flask import Flask, jsonify, render_template, request, session


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)
app.secret_key = "votre_cle_secrete_ici"


class Config:
    INDEX_PATH = "faiss_index"
    EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
    OLLAMA_TAGS_URL = "http://localhost:11434/api/tags"
    DEFAULT_MODEL = "tinyllama:latest"
    FALLBACK_MODELS = ["tinyllama:latest", "llama3.2:1b", "phi3:mini"]
    MAX_DOCUMENTS = 6
    RECOMMENDED_MODELS = {
        "gemma3:270m": "Gemma 3 270M - ultra leger",
        "tinyllama:latest": "TinyLlama - tres leger",
        "llama3.2:1b": "Llama 3.2 1B - leger",
        "phi3:mini": "Phi-3 Mini - bon compromis",
        "qwen2.5:3b": "Qwen 2.5 3B - meilleur si assez de RAM",
        "llama3.2:3b": "Llama 3.2 3B - peut demander plus de memoire",
        "mistral:7b": "Mistral 7B - qualite superieure, RAM elevee",
    }


app.config.from_object(Config)

embedding = None
db = None


def normalize_text(text, limit=None):
    text = re.sub(r"\s+", " ", (text or "")).strip()
    if limit and len(text) > limit:
        return text[:limit].rsplit(" ", 1)[0] + "..."
    return text


def get_installed_ollama_models():
    try:
        with urllib.request.urlopen(app.config["OLLAMA_TAGS_URL"], timeout=1) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError):
        return []

    return sorted(
        item["name"]
        for item in payload.get("models", [])
        if isinstance(item, dict) and item.get("name")
    )


def get_model_choices():
    return app.config["RECOMMENDED_MODELS"].copy()


def safe_selected_model():
    choices = get_model_choices()
    selected = session.get("selected_model", app.config["DEFAULT_MODEL"])
    if selected in choices:
        return selected
    if app.config["DEFAULT_MODEL"] in choices:
        return app.config["DEFAULT_MODEL"]
    return next(iter(choices))


def initialize_models():
    try:
        from langchain_community.embeddings import HuggingFaceEmbeddings
        from langchain_community.vectorstores import FAISS

        local_embedding = HuggingFaceEmbeddings(
            model_name=app.config["EMBEDDING_MODEL"],
            model_kwargs={"device": "cpu"},
        )
        local_db = FAISS.load_local(
            app.config["INDEX_PATH"],
            local_embedding,
            allow_dangerous_deserialization=True,
        )
        local_db.similarity_search("test", k=1)
        logger.info("FAISS index loaded")
        return local_embedding, local_db
    except Exception as exc:
        logger.exception("Failed to initialize document index: %s", exc)
        return None, None


def get_document_index():
    global embedding, db

    if db is not None:
        return db

    embedding, db = initialize_models()
    return db


def get_llm_model(model_name, temperature):
    from langchain_community.llms import Ollama

    return Ollama(
        model=model_name,
        temperature=temperature,
        num_gpu=0,
        num_ctx=2048,
        num_thread=2,
        num_predict=550,
        keep_alive=0,
        timeout=180,
    )


def is_memory_error(error_text):
    lowered = error_text.lower()
    return (
        "requires more system memory" in lowered
        or "unable to load full model on gpu" in lowered
        or "out of memory" in lowered
        or "not enough memory" in lowered
    )


def enhanced_retrieval(index, query, k=4):
    fetch_k = max(k * 3, 8)
    try:
        docs = index.max_marginal_relevance_search(query, k=k, fetch_k=fetch_k)
    except Exception:
        docs = index.similarity_search(query, k=fetch_k)

    filtered = []
    seen = set()
    for doc in docs:
        content = normalize_text(doc.page_content)
        key = (doc.metadata.get("source", ""), content[:180])
        if key in seen or len(content) < 80:
            continue
        if len(content) < 180 and content.upper() == content:
            continue
        seen.add(key)
        filtered.append(doc)
        if len(filtered) == k:
            break

    return filtered or docs[:k]


def format_source(doc):
    source = doc.metadata.get("source", "source inconnue")
    page = doc.metadata.get("page")
    return f"{source}, page {page}" if page is not None else source


def build_context(docs):
    parts = []
    for index, doc in enumerate(docs, start=1):
        source = format_source(doc)
        content = normalize_text(doc.page_content, limit=1400)
        parts.append(f"[Document {index} | Source: {source}]\n{content}")
    return "\n\n".join(parts)


def build_prompt(question, docs):
    return f"""Tu es l'assistant interne de la Banque Nationale Agricole (BNA).
Tu dois repondre en francais clair, uniquement avec les extraits fournis.

Contexte documentaire:
{build_context(docs)}

Question:
{question}

Regles:
1. Donne d'abord la reponse directe.
2. Utilise seulement le contexte documentaire.
3. Cite les sources importantes sous la forme "(Source: nom du document)".
4. Si l'information n'est pas presente, dis: "Je n'ai pas trouve cette information dans les documents fournis."
5. Evite les suppositions et les formulations vagues.
6. Structure la reponse avec des puces courtes si cela aide.

Reponse:"""


def format_documents(docs):
    formatted = []
    for index, doc in enumerate(docs, start=1):
        content = normalize_text(getattr(doc, "page_content", str(doc)))
        formatted.append(
            {
                "id": index,
                "title": format_source(doc),
                "type": doc.metadata.get("type", "PDF"),
                "content": content,
                "preview": normalize_text(content, limit=260),
            }
        )
    return formatted


@app.route("/", methods=["GET"])
def index():
    if "chat_history" not in session:
        session["chat_history"] = []
    if "temperature" not in session:
        session["temperature"] = 0.2
    if "document_count" not in session:
        session["document_count"] = 4

    models = get_model_choices()
    selected_model = safe_selected_model()
    session["selected_model"] = selected_model

    return render_template(
        "index.html",
        chat_history=session["chat_history"],
        models=models,
        selected_model=selected_model,
        temperature=session["temperature"],
        document_count=session["document_count"],
        max_documents=app.config["MAX_DOCUMENTS"],
        ollama_available=False,
    )


@app.route("/chat", methods=["POST"])
def chat():
    try:
        data = request.get_json() or {}
        question = data.get("question", "").strip()

        if not question:
            return jsonify({"error": "Veuillez poser une question valide."}), 400

        index_db = get_document_index()
        if index_db is None:
            return jsonify({"error": "Index documentaire non disponible."}), 503

        selected_model = safe_selected_model()
        temperature = float(session.get("temperature", 0.2))
        document_count = int(session.get("document_count", 4))

        start_time = time.time()
        docs = enhanced_retrieval(index_db, question, k=document_count)
        retrieval_time = time.time() - start_time
        formatted_docs = format_documents(docs)

        if not docs:
            response = "Je n'ai pas trouve de document pertinent pour repondre a cette question."
            generation_time = 0
        else:
            generation_start = time.time()
            try:
                llm = get_llm_model(selected_model, temperature)
                response = llm.invoke(build_prompt(question, docs))
            except Exception as exc:
                error_text = str(exc)
                logger.exception("Ollama error with model %s: %s", selected_model, error_text)
                if is_memory_error(error_text):
                    return jsonify(
                        {
                            "error": (
                                f"Le modele '{selected_model}' demande trop de memoire. "
                                "Choisissez TinyLlama ou Llama 3.2 1B, puis relancez la question. "
                                "J'ai aussi force les options CPU cote application, mais Ollama peut garder "
                                "un ancien chargement GPU en memoire jusqu'au redemarrage du service."
                            )
                        }
                    ), 500
                return jsonify({"error": f"Erreur Ollama avec le modele '{selected_model}': {error_text}"}), 500

            generation_time = time.time() - generation_start

        total_time = time.time() - start_time

        chat_entry = {
            "question": question,
            "response": response,
            "timestamp": datetime.now().strftime("%H:%M:%S"),
            "documents": formatted_docs,
            "metrics": {
                "retrieval_time": round(retrieval_time, 2),
                "generation_time": round(generation_time, 2),
                "total_time": round(total_time, 2),
                "model": selected_model,
                "documents_used": len(formatted_docs),
            },
        }

        session.setdefault("chat_history", [])
        session["chat_history"].append(chat_entry)
        session.modified = True

        return jsonify(
            {
                "response": response,
                "documents": formatted_docs,
                "metrics": chat_entry["metrics"],
            }
        )

    except Exception as exc:
        logger.exception("Unexpected /chat error: %s", exc)
        return jsonify({"error": f"Erreur interne: {exc}"}), 500


@app.route("/settings", methods=["POST"])
def update_settings():
    try:
        data = request.get_json() or {}
        models = get_model_choices()

        if "model" in data and data["model"] in models:
            session["selected_model"] = data["model"]

        if "temperature" in data:
            session["temperature"] = max(0.0, min(float(data["temperature"]), 0.8))

        if "document_count" in data:
            count = int(data["document_count"])
            session["document_count"] = max(1, min(count, app.config["MAX_DOCUMENTS"]))

        session.modified = True
        return jsonify({"success": True, "message": "Parametres mis a jour."})
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


@app.route("/clear", methods=["POST"])
def clear_history():
    session["chat_history"] = []
    session.modified = True
    return jsonify({"success": True, "message": "Historique efface."})


@app.route("/health")
def health_check():
    installed_models = get_installed_ollama_models()
    return jsonify(
        {
            "faiss_loaded": db is not None,
            "faiss_index_present": os.path.exists(app.config["INDEX_PATH"]),
            "ollama_available": bool(installed_models),
            "installed_models": installed_models,
            "models_available": list(get_model_choices().keys()),
            "current_model": session.get("selected_model", app.config["DEFAULT_MODEL"]),
            "chat_history_count": len(session.get("chat_history", [])),
        }
    )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False, use_reloader=False)
