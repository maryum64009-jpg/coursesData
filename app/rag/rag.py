from langchain.chains import RetrievalQA
from langchain.chat_models import ChatOpenAI
from app.db.chroma import get_db

def build_retriever():
    """
    Build a RetrievalQA chain that uses Chroma as the vectorstore and an LLM as the reader.
    Make sure OPENAI_API_KEY is set if using ChatOpenAI.
    """
    vectordb = get_db()
    retriever = vectordb.as_retriever(search_kwargs={"k": 3})

    # You can change model param here if needed (or omit to use default)
    llm = ChatOpenAI(temperature=0)
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=retriever,
        return_source_documents=True
    )
    return qa_chain
