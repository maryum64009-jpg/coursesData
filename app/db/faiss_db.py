from langchain_community.vectorstores import FAISS
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.docstore.document import Document

# Example: if you already have your course text data
docs = [Document(page_content="Course: Machine Learning"),
        Document(page_content="Course: Deep Learning"),
        Document(page_content="Course: Data Science")]

# Split text if needed
text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
split_docs = text_splitter.split_documents(docs)

# Build FAISS index
vectorstore = FAISS.from_documents(split_docs, embeddings)
vectorstore.save_local("faiss_index")

# Load FAISS index
vectorstore = FAISS.load_local("faiss_index", embeddings, allow_dangerous_deserialization=True)

query = "list all courses"
results = vectorstore.similarity_search(query, k=3)

for r in results:
    print(r.page_content)
