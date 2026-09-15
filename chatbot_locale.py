from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.llms import Ollama

embedding = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
db = FAISS.load_local("faiss_index", embedding, allow_dangerous_deserialization=True)
llm = Ollama(model="tinyllama", temperature=0.7)  # ou "mistral" si vous résolvez le problème mémoire

while True:
    question = input("❓ Pose ta question (ou 'exit') : ")
    if question.lower() == "exit":
        break
    docs = db.similarity_search(question, k=1)  # Réduire le nombre de documents
    context = "\n\n".join([doc.page_content for doc in docs])
    
    prompt = f"""Réponds à la question en te basant uniquement sur ce contexte:
{context}

Question: {question}
Réponse concise (2-3 phrases maximum):"""
    
    # Nouvelle méthode recommandée au lieu de __call__
    response = llm.invoke(prompt)
    print("🤖", response)
