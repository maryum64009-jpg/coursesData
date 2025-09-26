from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.memory import ConversationBufferMemory

# --- 1. Initialize LLM ---
llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0,
)

# --- 2. Add memory ---
memory = ConversationBufferMemory(return_messages=True)

# --- 3. Simple prompt template ---
prompt_template = """
You are an assistant that answers university course-related questions clearly and concisely.
Conversation so far:
{history}
Question: {question}
"""

# --- 4. Build chain ---
chain = LLMChain(
    llm=llm,
    prompt=PromptTemplate.from_template(prompt_template),
    memory=memory,
)

# --- 5. Interactive REPL loop ---
if __name__ == "__main__":
    print("🤖 Gemini-2.5 LangGraph agent ready. (type 'exit' to quit, 'history' to view memory, 'clear' to reset)\n")

    while True:
        q = input("Enter your question (or command): ").strip()

        if q.lower() == "exit":
            print("👋 Bye!")
            break
        elif q.lower() == "history":
            print("\n=== Conversation History ===")
            for msg in memory.chat_memory.messages:
                print(f"{msg.type.upper()}: {msg.content}")
            print("============================\n")
            continue
        elif q.lower() == "clear":
            memory.clear()
            print("🧹 Memory cleared!\n")
            continue

        # Normal query
        answer = chain.run(question=q)
        print("\n=== ANSWER ===")
        print(answer)
        print("============================\n")

        
