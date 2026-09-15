import os
from pathlib import Path
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import Document
from pypdf import PdfReader
import pytesseract
from PIL import Image
import io
from multiprocessing import Pool
import time
import re

# Configuration
try:
    pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'
except:
    print("⚠️ Tesseract not found, OCR will be disabled")

DOCUMENT_PATHS = ["documents", "docs", "data", "circulaires"]
CHUNK_SIZE = 1000  # Increased for better context
CHUNK_OVERLAP = 200  # Increased overlap for better context preservation

def clean_text(text):
    """Clean and normalize text"""
    if not text:
        return ""
    
    # Remove excessive whitespace
    text = re.sub(r'\s+', ' ', text)
    
    # Remove page numbers and headers/footers
    text = re.sub(r'\n\s*\d+\s*\n', '\n', text)
    
    return text.strip()

def is_substantial_content(text):
    """Check if text contains actual content vs section headers"""
    if not text or len(text.strip()) < 100:
        return False
    
    text_lower = text.lower()
    
    # Filter out pure section headers
    header_indicators = ['chapitre', 'section', 'titre', 'table des matières', 'sommaire', 'introduction', 'conclusion']
    if any(indicator in text_lower for indicator in header_indicators) and len(text) < 200:
        return False
    
    # Check if it's mostly uppercase (likely a header)
    if len(text) < 150 and text.isupper():
        return False
    
    return True

def extract_text_from_pdf_page(page):
    """Extract text from a PDF page with fallback to OCR"""
    # First try direct text extraction
    text = page.extract_text()
    if text and len(text) > 50:  # Minimum length threshold
        return clean_text(text)
    
    # Fallback to OCR
    try:
        images = []
        x_objects = page.get("/Resources", {}).get("/XObject", {})
        for obj in x_objects:
            x_object = x_objects[obj]
            if x_object.get("/Subtype") == "/Image":
                img_data = x_object.get_data()
                images.append(Image.open(io.BytesIO(img_data)))
        
        ocr_text = ""
        for img in images:
            ocr_text += pytesseract.image_to_string(img, lang='fra') + "\n"
        return clean_text(ocr_text)
    except:
        return ""

def process_pdf_file(file_path):
    """Process a single PDF file in parallel"""
    try:
        reader = PdfReader(file_path)
        full_text = ""
        for page in reader.pages:
            page_text = extract_text_from_pdf_page(page)
            if page_text:
                full_text += page_text + "\n"
        
        if full_text.strip() and is_substantial_content(full_text):
            return Document(
                page_content=full_text,
                metadata={"source": os.path.basename(file_path), "type": "PDF"}
            )
    except Exception as e:
        print(f"⚠️ Error processing {file_path}: {e}")
    return None

def load_pdfs_from_folder(folder_path):
    """Load PDFs from folder using parallel processing"""
    if not os.path.exists(folder_path):
        return []
    
    pdf_files = [
        os.path.join(folder_path, f) 
        for f in os.listdir(folder_path) 
        if f.lower().endswith(".pdf")
    ]
    
    print(f"   📄 Trouvé {len(pdf_files)} fichiers PDF")
    
    if not pdf_files:
        return []
    
    with Pool(processes=min(4, len(pdf_files))) as pool:
        results = pool.map(process_pdf_file, pdf_files)
    
    valid_docs = [doc for doc in results if doc]
    print(f"   ✅ {len(valid_docs)} documents PDF valides chargés")
    return valid_docs

def load_text_documents(folder_path):
    """Load text documents"""
    if not os.path.exists(folder_path):
        return []
    
    try:
        loader = DirectoryLoader(
            folder_path,
            glob="**/*.txt",
            loader_cls=TextLoader,
            loader_kwargs={"encoding": "utf-8"}
        )
        docs = loader.load()
        
        # Filter substantial content
        substantial_docs = []
        for doc in docs:
            if is_substantial_content(doc.page_content):
                doc.metadata["type"] = "TXT"
                substantial_docs.append(doc)
        
        print(f"   ✅ {len(substantial_docs)} documents texte valides chargés")
        return substantial_docs
    except Exception as e:
        print(f"⚠️ Error loading text documents from {folder_path}: {e}")
        return []

def create_faiss_index():
    """Create optimized FAISS index"""
    print("🚀 Création de l'index FAISS optimisé...")
    
    # 1. Initialize embedding
    print("📝 Initialisation de l'embedding...")
    embedding = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={'device': 'cpu'}  # Change to 'cuda' if GPU available
    )
    
    # 2. Load documents
    print("📚 Chargement des documents...")
    documents = []
    
    for doc_path in DOCUMENT_PATHS:
        if os.path.exists(doc_path):
            print(f"   📁 Traitement de {doc_path}...")
            # Load text documents
            text_docs = load_text_documents(doc_path)
            documents.extend(text_docs)
            
            # Load PDF documents
            pdf_docs = load_pdfs_from_folder(doc_path)
            documents.extend(pdf_docs)
    
    # Fallback to sample documents if none found
    if not documents:
        print("⚠️  Aucun document trouvé. Création d'exemples...")
        documents = [
            Document(
                page_content="La Banque Nationale Agricole (BNA) est une institution financière tunisienne majeure fondée en 1959. La BNA joue un rôle crucial dans le développement agricole et rural en Tunisie.",
                metadata={"source": "bna_intro.txt", "type": "exemple"}
            ),
            Document(
                page_content="Le siège social de la BNA est situé à Tunis. La banque dispose d'un réseau étendu de succursales à travers toute la Tunisie pour servir ses clients.",
                metadata={"source": "bna_siege.txt", "type": "exemple"}
            )
        ]
    
    print(f"📊 Total des documents chargés: {len(documents)}")
    
    # 3. Split documents
    print(f"✂️  Division en chunks de {CHUNK_SIZE} caractères...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=len,
        separators=["\n\n", "\n", ". ", "! ", "? ", " ", ""]
    )
    chunks = text_splitter.split_documents(documents)
    
    # Filter substantial chunks
    substantial_chunks = [chunk for chunk in chunks if is_substantial_content(chunk.page_content)]
    print(f"   ✅ {len(substantial_chunks)} chunks substantiels créés (sur {len(chunks)} total)")
    
    # 4. Create and save index
    print("🔍 Création de l'index...")
    try:
        db = FAISS.from_documents(substantial_chunks, embedding)
        db.save_local("faiss_index")
        print("🎉 Index créé avec succès!")
        print(f"📁 Fichiers d'index sauvegardés dans le dossier 'faiss_index'")
        return True
    except Exception as e:
        print(f"❌ Erreur: {e}")
        return False

if __name__ == "__main__":
    start_time = time.time()
    if create_faiss_index():
        print(f"⏱️  Temps total: {time.time() - start_time:.2f} secondes")
