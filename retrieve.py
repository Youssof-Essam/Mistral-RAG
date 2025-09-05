from langchain_core.prompts import ChatPromptTemplate
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_mistralai import ChatMistralAI
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore
import os
from dotenv import load_dotenv

load_dotenv()

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant. Use the context below to answer questions.Do not include any mention of the context in your answer."),
    ("human", "Context:\n{context}\n\nQuestion: {input}")
])

embedder = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

vectorstore = QdrantVectorStore.from_existing_collection(
    collection_name="ddb",
    embedding=embedder,
    url="http://localhost:6333"
)
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
api_key = os.getenv("MISTRAL_KEY")
llm = ChatMistralAI(
    api_key= api_key,
    model="mistral-small-2409",
    temperature=0.6,
)

combine_docs_chain = create_stuff_documents_chain(llm, prompt)
rag_chain = create_retrieval_chain(retriever, combine_docs_chain)

print("🤖 RAG Chatbot ready! Type 'exit' to quit.\n")

while True:
    query = input("You: ")
    if query.lower() in ["exit", "quit", "q"]:
        print("👋 Goodbye!")
        break

    result = rag_chain.invoke({"input": query})
    print(f"Bot: {result['answer']}\n")

