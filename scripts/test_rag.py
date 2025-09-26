from app.rag.rag import build_retriever

def main():
    qa_chain = build_retriever()

    query = "What are the prerequisites for Machine Learning?"
    # Call the chain: pass a dict with "query"
    result = qa_chain({"query": query})

    print("\n🔎 Query:", query)
    print("💡 Answer:", result.get("result"))
    print("📚 Source docs metadata (first few):")
    for doc in result.get("source_documents", [])[:5]:
        print(" -", getattr(doc, "metadata", {}))

if __name__ == "__main__":
    main()
