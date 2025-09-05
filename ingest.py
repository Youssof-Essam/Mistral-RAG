from langchain_huggingface import HuggingFaceEmbeddings
from dotenv import load_dotenv
import os
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from pathlib import Path
from pypdf import PdfReader
from langchain.text_splitter import RecursiveCharacterTextSplitter
import hashlib

load_dotenv()

def get_text(folder:str):
    texts = []
    for file in Path(folder).glob("*.pdf"):
        reader = PdfReader(file)
        full_text = ''
        for page in reader.pages:
            full_text += page.extract_text() + "\n"
        texts.append({"filename": file.name, "text": full_text})
    return texts

def split_text(docs,chunk_size = 500,chunk_overlap = 50):
    splitter = RecursiveCharacterTextSplitter(chunk_size = chunk_size,chunk_overlap = chunk_overlap)

    chunks = []
    for doc in docs:
        for chunk in splitter.split_text(doc['text']):
            chunks.append({"filename":doc["filename"],"text":chunk})

    return chunks

def make_id(text: str) -> str:
    return hashlib.md5(text.encode("utf-8")).hexdigest()

def embed_store(chunks):

    texts = [chunk['text'] for chunk in chunks]
    metadata = [{"filename":chunk["filename"]} for chunk in chunks]
    ids = [make_id(chunk["text"]) for chunk in chunks]
    client = QdrantClient(host="localhost", port=6333)

    embedder = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vectorstore = QdrantVectorStore(
        client=client,
        collection_name="ddb",
        embedding=embedder,
    )
    vectorstore.add_texts(texts, metadatas=metadata,ids=ids)



if __name__ == "__main__":
    texts = get_text(os.getenv("PDF_PATH"))
    chunks = split_text(texts)
    embed_store(chunks)

    print("DONE!!")