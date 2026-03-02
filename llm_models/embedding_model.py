from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI, OpenAI, OpenAIEmbeddings

from RAG_project.my_RAG.utils.env_utils_test import XIAOAI_API_KEY, XIAOAI_BASE_URL


openai_embedding_model = OpenAIEmbeddings(
    api_key = XIAOAI_API_KEY,
    base_url = XIAOAI_BASE_URL,
)
print(openai_embedding_model)

model_name = "BAAI/bge-small-zh-v1.5"
model_kwargs = {"device": "cpu"}
encode_kwargs = {"normalize_embeddings": True}
bge_embedding = HuggingFaceEmbeddings(
    model_name=model_name, model_kwargs=model_kwargs, encode_kwargs=encode_kwargs
)
# 这样运行之后，电脑在本地私有化部署了这个bge模型。在189-.cache-huggingface-hub中可以查看。
print(bge_embedding)