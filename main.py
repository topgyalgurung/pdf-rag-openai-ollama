
from load_and_ingest import load_document, split_document, add_to_chroma
from retrieval_prompt_template import prompt_template
from models import openai_llm
from langchain_core.runnables import RunnablePassthrough
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
from embedding_function import get_embedding_function

def main():

    embeddings, db_path = get_embedding_function()

    vector_store = Chroma(
        persist_directory=db_path,
        embedding_function=embeddings
    )

    if vector_store.get(limit=1)["ids"]:
        retriever = vector_store.as_retriever(
            search_type="similarity",
            search_kwargs={"k": 3},
        )
    else:
        data = load_document()
        docs = split_document(data)
        retriever = add_to_chroma(docs)

    # Create a chain to link retriever, prompt_template, and llm
    rag_chain = ({"context": retriever, "question": RunnablePassthrough()}
            | prompt_template
            | openai_llm)

    # invoke the chain
    response = rag_chain.invoke("Which popular LLMs were considered in the paper?")
    print(response.content)



if __name__=="__main__":
    main()
