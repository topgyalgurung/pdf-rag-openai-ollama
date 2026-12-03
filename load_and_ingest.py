from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv
from embedding_function import get_embedding_function

import os

load_dotenv()

def load_document():
    loader = PyPDFLoader('data/rag_vs_fine_tuning.pdf')
    data = loader.load()

    print(data[0].page_content[:200])
    print(data[0].metadata)  # Includes source and page number
    return data

def split_document(data):
    # Split the document using RecursiveCharacterTextSplitter
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=300,
        chunk_overlap=50)
    docs = splitter.split_documents(data) 
    return docs


def add_to_chroma(docs):

    embeddings, db_path = get_embedding_function()
    
    vector_store = Chroma.from_documents(
        docs,
        embedding=embeddings,
        persist_directory=db_path
        # persist_directory=os.getcwd()
    )

    # Configure the vector store as a retriever
    retriever = vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 3}
    )

    return retriever
