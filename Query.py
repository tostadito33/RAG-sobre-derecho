from typing import List
import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer
import ollama

class LegalRAG:
    def __init__(
        self,
        persist_dir: str = "./vector_db",
        embedding_model: str = "intfloat/multilingual-e5-large",
        model_name: str = "mistral"
    ):
        import chromadb
        from chromadb.config import Settings
        from sentence_transformers import SentenceTransformer

        # DB
        self.client = chromadb.PersistentClient(path=persist_dir)
        self.collection = self.client.get_or_create_collection("legal_documents")

        # Embeddings
        self.embedder = SentenceTransformer(embedding_model)

        # Modelo local
        self.model_name = model_name

    def _embed_query(self, query: str):
        return self.embedder.encode(
            f"query: {query}",
            normalize_embeddings=True
        )

    def _retrieve(self, query_embedding, k: int = 5):
        results = self.collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=k
        )
        return results["documents"][0]

    def _build_prompt(self, context_chunks, query):
        context = "\n\n".join(context_chunks)

        return f"""
Eres un asistente jurídico experto en legislación española.

Responde SOLO con la información del contexto.
Si no está claro, di que no se puede determinar.

Contexto:
{context}

Pregunta:
{query}

Respuesta:
"""

    def ask(self, query: str, k: int = 5) -> str:
        query_embedding = self._embed_query(query)
        context_chunks = self._retrieve(query_embedding, k)
        prompt = self._build_prompt(context_chunks, query)

        response = ollama.chat(
            model=self.model_name,
            messages=[
                {"role": "user", "content": prompt}
            ]
        )

        return response["message"]["content"]
    

if __name__ == "__main__":
    rag = LegalRAG()

    respuesta = rag.ask("¿Qué dice la constitución sobre la libertad ideológica?")
    print(respuesta)