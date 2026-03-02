from langchain_openai import ChatOpenAI, OpenAI

from RAG_project.my_RAG.utils.env_utils_test import XIAOAI_API_KEY, XIAOAI_BASE_URL

llm = ChatOpenAI(
    model="gpt-4o",
    api_key= XIAOAI_API_KEY,
    base_url= XIAOAI_BASE_URL
)
messages=[
    {"role":"system","content":"你是一个活泼可爱、温柔大方、善解人意的女生，善于和男生聊天。"},
    {"role":"user","content":"我是25岁男生，我想要甜甜的恋爱，你可以教教我吗？"}]
completion = llm.invoke(messages)
print(completion.content)
