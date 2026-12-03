
# from langchain_huggingface import HuggingFacePipeline

from langchain_openai import ChatOpenAI
from langchain_ollama import ChatOllama
from openai import OpenAIError

openai_llm = ChatOpenAI(
    model="gpt-4o-mini",
    max_retries=0,
).with_fallbacks(
    [ChatOllama(model="qwen2:7b")],
    exceptions_to_handle=(OpenAIError,),
)

# hf_llm = HuggingFacePipeline.model_id(
#     model_id="crumb/nano-mistral",
#     task="text-generation",
#     pipeline_kwargs={"max_new_tokens": 20}
# )

