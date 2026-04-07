from pathlib import Path
import logging
import re
import unicodedata
from typing import List, Dict
from sentence_transformers import SentenceTransformer
import torch
from numpy import dot
from numpy.linalg import norm
import chromadb
from chromadb.config import Settings
from typing import List, Dict
import uuid

def extract_text_from_pdf(
    pdf_path: str,
    use_ocr: bool = False,
    ocr_lang: str = "spa",
    min_text_threshold: int = 50
) -> str:
   
    pdf_path = Path(pdf_path)
    
    if not pdf_path.exists():
        raise FileNotFoundError(f"El archivo no existe: {pdf_path}")
    
    text_content = []
    
    try:
        import pdfplumber
        
        with pdfplumber.open(pdf_path) as pdf:
            for i, page in enumerate(pdf.pages):
                try:
                    page_text = page.extract_text() or ""
                    
                    # Si hay poco texto y OCR está activado
                    if use_ocr and len(page_text.strip()) < min_text_threshold:
                        page_text = _extract_text_with_ocr(page, ocr_lang)
                    
                    cleaned_text = _clean_text(page_text)
                    
                    if cleaned_text:
                        text_content.append(cleaned_text)
                
                except Exception as e:
                    logging.warning(f"Error en página {i}: {e}")
                    continue
    
    except Exception as e:
        raise RuntimeError(f"Error procesando PDF: {e}")
    
    return "\n".join(text_content)

def _extract_text_with_ocr(page, lang: str) -> str:
    """
    Aplica OCR a una página de pdfplumber
    """
    try:
        from PIL import Image
        import pytesseract
        
        image = page.to_image(resolution=300).original
        text = pytesseract.image_to_string(image, lang=lang)
        return text
    
    except Exception as e:
        logging.warning(f"OCR falló: {e}")
        return ""

def _clean_text(
    text: str,
    remove_headers: bool = True,
    normalize_unicode: bool = True,
    fix_ocr_errors: bool = True,
) -> str:
    """
    Limpieza avanzada para textos legales (Constitución, BOE, decretos, etc.)
    Preserva TODA la estructura legal relevante:
    - Artículos
    - Disposiciones (adicionales, transitorias, etc.)
    - Títulos, capítulos, secciones
    """

    if not text or not isinstance(text, str):
        return ""

    # -------------------------
    # 1. Normalización unicode
    # -------------------------
    if normalize_unicode:
        text = unicodedata.normalize("NFKC", text)

    # -------------------------
    # 2. Eliminar cabeceras típicas BOE
    # -------------------------
    if remove_headers:
        patterns = [
            r"BOLETÍN OFICIAL DEL ESTADO.*",
            r"LEGISLACIÓN CONSOLIDADA",
            r"Página\s+\d+",
            r"Núm\.\s*\d+",
        ]
        for p in patterns:
            text = re.sub(p, "", text, flags=re.IGNORECASE)

    # -------------------------
    # 3. Eliminar índice inicial
    # -------------------------
    text = re.sub(r"ÍNDICE.*?PREÁMBULO", "PREÁMBULO", text, flags=re.DOTALL)

    # -------------------------
    # 4. Normalizar saltos de línea
    # -------------------------
    text = text.replace("\r", "\n")

    # Unir líneas rotas
    text = re.sub(r"(?<!\n)\n(?!\n)", " ", text)

    # Mantener párrafos
    text = re.sub(r"\n\s*\n", "\n\n", text)

    # -------------------------
    # 5. Correcciones OCR
    # -------------------------
    if fix_ocr_errors:
        ocr_corrections = {
            r"\bArtlculo\b": "Artículo",
            r"\bDisposlción\b": "Disposición",
            r"\bConstituclon\b": "Constitución",
            r"\bEspafiola\b": "Española",
        }
        for pattern, repl in ocr_corrections.items():
            text = re.sub(pattern, repl, text, flags=re.IGNORECASE)

    # -------------------------
    # 6. Reparar palabras cortadas
    # -------------------------
    text = re.sub(r"(\w+)-\s+(\w+)", r"\1\2", text)

    # -------------------------
    # 7. PRESERVAR estructura legal completa
    # -------------------------

    # Artículos
    text = re.sub(r"\s*(Artículo\s+\d+\.?)", r"\n\n\1\n", text)

    # Disposiciones (TODAS)
    text = re.sub(
        r"\s*(Disposición\s+(adicional|transitoria|derogatoria|final)\s+\w+\.?)",
        r"\n\n\1\n",
        text,
        flags=re.IGNORECASE
    )

    # Títulos
    text = re.sub(r"\s*(TÍTULO\s+[IVXLC]+)", r"\n\n\1\n", text)

    # Capítulos
    text = re.sub(r"\s*(CAPÍTULO\s+\w+)", r"\n\n\1\n", text)

    # Secciones
    text = re.sub(r"\s*(Sección\s+\d+\.?\w*)", r"\n\n\1\n", text)

    # -------------------------
    # 8. Limpiar caracteres basura
    # -------------------------
    text = re.sub(r"[^\w\s\.,;:()\-\náéíóúÁÉÍÓÚñÑ]", " ", text)

    # -------------------------
    # 9. Normalización final
    # -------------------------
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n\s+", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()

def chunk_legal_text(
    text: str,
    min_chunk_length: int = 100,
    max_chunk_length: int = 1500
) -> List[Dict]:

    if not text:
        return []

    chunks = []

    
    # 1. Detectar artículos
    article_pattern = r"(Artículo\s+\d+\.?)"
    
    splits = re.split(article_pattern, text)

    for i in range(1, len(splits), 2):
        article_title = splits[i].strip()
        article_content = splits[i + 1].strip()

        full_text = f"{article_title} {article_content}"

    
        # 2. Limpieza ligera extra
        full_text = re.sub(r"\s+", " ", full_text).strip()

        
        # 3. Filtrar chunks basura
        if len(full_text) < min_chunk_length:
            continue

        
        # 4. Dividir si es demasiado largo        
        sub_chunks = _split_large_chunk(full_text, max_chunk_length)

        for idx, sub_chunk in enumerate(sub_chunks):
            chunks.append({
                "text": sub_chunk,
                "metadata": {
                    "article": article_title,
                    "chunk_id": f"{article_title}_{idx}",
                    "length": len(sub_chunk)
                }
            })

    return chunks

def _split_large_chunk(text: str, max_length: int) -> List[str]:

    if len(text) <= max_length:
        return [text]

    sentences = re.split(r"(?<=[.;])\s+", text)

    chunks = []
    current_chunk = ""

    for sentence in sentences:
        if len(current_chunk) + len(sentence) < max_length:
            current_chunk += " " + sentence
        else:
            chunks.append(current_chunk.strip())
            current_chunk = sentence

    if current_chunk:
        chunks.append(current_chunk.strip())

    return chunks


class LegalEmbedder:

    def __init__(
        self,
        model_name: str = "intfloat/multilingual-e5-large",
        device: str = None
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        self.model = SentenceTransformer(model_name, device=self.device)

    def embed_chunks(
        self,
        chunks: List[Dict],
        batch_size: int = 16,
        normalize: bool = True
    ) -> List[Dict]:

        texts = [f"passage: {chunk['metadata']['article']} {chunk['text']}" for chunk in chunks]

        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=True,
            normalize_embeddings=normalize,
            convert_to_numpy=True
        )

        enriched_chunks = []

        for chunk, emb in zip(chunks, embeddings):
            enriched_chunks.append({
                "text": chunk["text"],
                "embedding": emb,
                "metadata": chunk.get("metadata", {})
            })

        return enriched_chunks

    def embed_query(self, query: str, normalize: bool = True):

        query_text = f"query: {query}"

        embedding = self.model.encode(
            query_text,
            normalize_embeddings=normalize,
            convert_to_numpy=True
        )

        return embedding


class LegalVectorDB:
    def __init__(self, persist_dir: str = "./vector_db"):
        self.client = chromadb.PersistentClient(path=persist_dir)
        self.collection = self.client.get_or_create_collection(name="legal_documents")

    def add_documents(self, embedded_chunks: List[Dict]):
        ids = []
        documents = []
        embeddings = []
        metadatas = []

        for chunk in embedded_chunks:
            chunk_id = str(uuid.uuid4())

            ids.append(chunk_id)
            documents.append(chunk["text"])
            embeddings.append(chunk["embedding"].tolist())
            metadatas.append(chunk.get("metadata", {}))

        self.collection.add(
            ids=ids,
            documents=documents,
            embeddings=embeddings,
            metadatas=metadatas
        )

        print(f"✅ {len(ids)} documentos añadidos a la base de datos")

    def get_collection(self):
        return self.collection


if __name__ == "__main__":
    pdf_file = "constitucion2.pdf"

    texto = extract_text_from_pdf(pdf_file)
    with open("cleaned_text.txt", "w", encoding="utf-8") as f:
        f.write(texto)

    chunks = chunk_legal_text(texto)
    with open("chunks.txt", "w", encoding="utf-8") as f:
        for chunk in chunks:
            f.write(f"{chunk['metadata']['chunk_id']}\n")
            f.write(chunk["text"])
            f.write("\n\n" + "="*80 + "\n\n")

    embedder = LegalEmbedder()
    embeddings = embedder.embed_chunks(chunks)

    vector_db = LegalVectorDB()
    vector_db.add_documents(embeddings)

    #-------------------------
    # Pregunta query
    #-------------------------
    def cosine_similarity(a, b):
        return dot(a, b) / (norm(a) * norm(b))

"""
    queries = [
        "¿Qué dice el Artículo 1 de la Constitución?",
        "¿Cuál es la forma política del Estado español?",
        "¿Dónde reside la soberanía nacional?",
        "¿Cuál es la capital del Estado?",
        "¿Qué idioma es oficial en España?",
        "¿Qué derechos fundamentales se reconocen relacionados con la vida?",
        "¿Qué garantías existen sobre la libertad personal?",
        "¿Qué dice la Constitución sobre la igualdad de los ciudadanos?",
        "¿Cómo protege la Constitución la libertad de expresión?",
        "¿Qué derechos tienen los ciudadanos en relación con la educación y el trabajo?",
        "¿Qué papel tienen los poderes públicos en la igualdad y bienestar social?",
        "¿Qué garantías existen para los derechos fundamentales y cómo se protegen?",
        "¿Puedo ser detenido sin motivo en España?",
        "¿Me pueden obligar a decir mi religión?",
        "¿Puedo expresarme libremente en España?",
        "¿El Estado puede quitarme mis bienes?",
        "¿La Constitución permite la pena de muerte?",
        "¿España es una república?",
        "¿Los extranjeros pueden votar en elecciones generales?"
    ]

    for query in queries:
        print(f"\n🔎 Pregunta: {query}")
        q_emb = embedder.embed_query(query)
        best_score = -1
        best_chunk = None
        for chunk in embeddings:
            score = cosine_similarity(q_emb, chunk["embedding"])
            if score > best_score:
                best_score = score
                best_chunk = chunk
        print("📄 Mejor chunk:")
        print(best_chunk["text"])
        print("📊 Score:", best_score)"""