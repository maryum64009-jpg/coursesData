from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

import os
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

def get_db():
    persist_dir = "chroma_db"
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vectordb = Chroma(persist_directory=persist_dir, embedding_function=embeddings)
    return vectordb
