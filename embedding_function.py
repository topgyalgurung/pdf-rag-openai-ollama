from langchain_openai import OpenAIEmbeddings
# from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import OllamaEmbeddings
from openai import OpenAIError

def get_embedding_function():
    try:
        embeddings = OpenAIEmbeddings(
            model="text-embedding-3-small",
            max_retries=0,
        )

        # Make a request to check whether OpenAI works.
        embeddings.embed_query("Test connection")
        return embeddings, "./chroma_openai"

    except OpenAIError:
        # Inside your except block:
        print("OpenAI unavailable. Falling back to Ollama.")
        # print("OpenAI unavailable. Falling back to local Qwen.")

        # embeddings = HuggingFaceEmbeddings(
        #     model_name="Qwen/Qwen3-Embedding-0.6B",
        #     model_kwargs={"device": "cpu"},
        #     encode_kwargs={"normalize_embeddings": True},
        # )
        embeddings = OllamaEmbeddings(
            model="nomic-embed-text:latest"
        )

        return embeddings, "./chroma_nomic"
