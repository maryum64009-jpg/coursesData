import os
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings


def load_vectorstore():
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    return FAISS.load_local("faiss_index", embeddings, allow_dangerous_deserialization=True)

def main():
    print("✅ Loaded vector database")
    vectorstore = load_vectorstore()

    while True:
        query = input("\n❓ Enter your question (or type 'exit' to quit): ")
        if query.lower() == "exit":
            break

        docs = vectorstore.similarity_search(query, k=5)

        print("\n📌 Results:")
        for i, doc in enumerate(docs, 1):
            print(f"\nResult {i}:\n{doc.page_content[:500]}")  # show first 500 chars only

if __name__ == "__main__":
    main()
