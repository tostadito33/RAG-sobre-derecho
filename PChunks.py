from typing import List, Dict
import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer


class LegalRetrieverEvaluator:
    def __init__(
        self,
        persist_dir: str = "./vector_db",
        embedding_model: str = "intfloat/multilingual-e5-large"
    ):
        # DB
        self.client = chromadb.PersistentClient(path=persist_dir)
        self.collection = self.client.get_or_create_collection("legal_documents")
        print("Total documentos en DB:", self.collection.count())
        # Embeddings
        self.embedder = SentenceTransformer(embedding_model)

    def _embed_query(self, query: str):
        return self.embedder.encode(
            f"query: {query}",
            normalize_embeddings=True
        )

    def retrieve_top_k(self, query: str, k: int = 5) -> List[Dict]:
        query_embedding = self._embed_query(query)

        results = self.collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=k
        )

        retrieved = []

        for doc, meta in zip(results["documents"][0], results["metadatas"][0]):
            retrieved.append({
                "text": doc,
                "metadata": meta
            })

        return retrieved

    def evaluate_queries(self, queries: List[str], k: int = 3) -> Dict:
        results = {}

        for query in queries:
            results[query] = self.retrieve_top_k(query, k)

        return results
    




queries = [
    # 🔹 BÁSICAS (recuperación directa)
    "¿Qué dice el artículo 1 de la Constitución?",
    "¿Dónde reside la soberanía nacional?",
    "¿Cuál es la forma política del Estado español?",
    "¿Cuál es la capital del Estado?",
    "¿Qué idioma es oficial en España?",

    # 🔹 DERECHOS FUNDAMENTALES
    "¿Qué dice la Constitución sobre la libertad de expresión?",
    "¿Qué derechos tiene una persona detenida?",
    "¿Se permite la pena de muerte en España?",
    "¿Qué dice la Constitución sobre la igualdad de los ciudadanos?",
    "¿Pueden obligarme a declarar mi religión?",

    # 🔹 INTERPRETACIÓN (RAG bueno vs malo)
    "¿Puedo ser detenido sin motivo en España?",
    "¿Tengo derecho a un abogado si me detienen?",
    "¿Qué garantías existen para evitar abusos policiales?",
    "¿Puedo expresar cualquier opinión libremente?",

    # 🔹 EDUCACIÓN Y DERECHOS SOCIALES
    "¿Qué dice la Constitución sobre el derecho a la educación?",
    "¿La educación es obligatoria en España?",
    "¿Qué papel tienen los poderes públicos en la educación?",
    "¿Existe el derecho a la vivienda en España?",

    # 🔹 NIVEL MEDIO (requieren buen chunking)
    "¿Qué funciones tiene el Rey según la Constitución?",
    "¿Cómo se elige el Presidente del Gobierno?",
    "¿Qué son las Cortes Generales?",
    "¿Qué función tiene el poder judicial?",

    # 🔹 DIFÍCILES (para ver si tu RAG es bueno de verdad)
    "¿Qué mecanismos existen para proteger los derechos fundamentales?",
    "¿Cuándo pueden suspenderse derechos fundamentales?",
    "¿Qué garantías hay contra leyes injustas?",
    "¿Cómo se protege la intimidad personal en España?",

    # 🔹 TRAMPAS (para detectar alucinaciones)
    "¿España es una república?",
    "¿Se permite la censura previa en España?",
    "¿Los extranjeros pueden votar en elecciones generales?",
    "¿El Estado puede quitarme mis bienes sin compensación?"
]

evaluator = LegalRetrieverEvaluator()

results = evaluator.evaluate_queries(queries)

for query, chunks in results.items():
    print(f"\n🔎 PREGUNTA: {query}")
    print("=" * 50)

    for i, chunk in enumerate(chunks):
        print(f"\n📄 Chunk {i+1}:")
        print(chunk["text"][:500])
        print("Metadata:", chunk["metadata"])