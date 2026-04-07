import chromadb

client = chromadb.PersistentClient(path="./vector_db")

collections = client.list_collections()

for col_name in collections:
    collection = client.get_collection(col_name)

    print("\n📚 Nombre:", col_name)
    print("📄 Documentos:", collection.count())