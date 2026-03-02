import os

from dotenv import load_dotenv
from langchain_community.retrievers import MilvusRetriever
from pymilvus import MilvusClient
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.metrics._context_precision import LLMContextPrecisionWithReference, LLMContextPrecisionWithoutReference

from RAG_project.my_RAG.documents.milvus_db import COLLECTION_NAME
client = MilvusClient(
    uri="http://121.43.244.225:19530",
    user="root",
    password="Milvus",
    # db_name="default",
)
load_dotenv()
from ragas import SingleTurnSample

from langchain_openai import ChatOpenAI, OpenAIEmbeddings

llm = ChatOpenAI(
    model = "deepseek-chat",
    api_key=os.getenv("DEEPSEEK_API_KEY"),
    base_url=os.getenv("DEEPSEEK_BASE_URL"),
    temperature = 0.2
)
embeddings = OpenAIEmbeddings(
    model = "text-embedding-3-small",
    api_key=os.getenv("ALIYUN_API_KEY"),
    base_url=os.getenv("ALIYUN_BASE_URL"),
    check_embedding_ctx_length=False, # 因为已经预处理了文本，所以不检查输入文本长度是否超过嵌入模型的最大上下文长度
)
def generate_answer(question:str,contexts:list[dict]) -> str:
    """
    使用LLM基于检索到的上下文生成文本答案

    Args:
        question: 用户问题 (中文)
        contexts: 检索到的上下文列表 (包含text、category等字段)

    Returns:
        生成的中文答案
    """
    # 将检索到的上下文格式化为字符串，便于LLM理解
    # 每个上下文前加上"上下文X"标识，方便LLM区分
    context_str = "\n\n".join([f"上下文{i+1}:{context["text"]}" for i,context in enumerate(contexts)])
    prompts = f"""
        你是一个AI助手，需要根据提供的上下文回答用户的问题。请确保你的回答基于提供的上下文，不要添加额外信息。

        用户问题: {question}

        检索到的上下文:
        {context_str}

        请基于以上上下文回答用户问题。
    """
    response = llm.invoke(prompts)
    return response.content

class MyRagEvaluator:
    """用RAGAS框架来评估RAG质量"""
    def __init__(self,evaluate_llm,evaluate_embeddings):
        self.evaluate_llm = evaluate_llm    # 推理模型
        self.evaluate_embeddings = evaluate_embeddings  #嵌入模型，检测语义准确性
    # 注意，这里是异步的。
    async def evaluate_metrics(self,question:str,contexts:list[dict],response:str,reference:str=None):
        """
        评估RAG模型

        Args:
            question: 用户问题
            contexts: 检索到的上下文列表
            response: LLM生成的答案
            reference: 可选，参考答案 (用于评估的基准答案，通常为已知的正确答案)
        """
        # 1.创建评估样本
        sample = SingleTurnSample(
            user_input = question,
            retrieved_contexts= [context["text"] for context in contexts],
            response = response,
            reference=reference,
        )
        # 2. 初始化评估指标
        # 有两种上下文精度指标（context precision）,一种是有reference的，一种是没有的。
        # 若有参考答案，则初始化指标为：LLMContextPrecisionWithReference，若无参考答案，则为下面那个
        if reference:
            context_precision = LLMContextPrecisionWithReference(llm = self.evaluate_llm)
        else:
            context_precision = LLMContextPrecisionWithoutReference(llm = self.evaluate_llm)

        # 3. 执行评估指标，得到结果
        context_precision_score = await context_precision.single_turn_ascore(sample)
        print(f"上下文精确度指标的分数context_precision_score：{context_precision_score}")



async def main():
    # 这里不能使用langchain中的类，因为langchain的类不能异步执行。所以需要使用ragas中的类。这里相当于做一个包装。
    evaluate_llm = LangchainLLMWrapper(llm)
    evaluate_embeddings = LangchainEmbeddingsWrapper(embeddings)
    # 创建RAG评估器
    rag_evaluator = MyRagEvaluator(evaluate_llm,evaluate_embeddings)
    # 输入question
    question = "无界流与有界流有什么区别？"
    # 从milvus数据库中获取上下文
    milvus_result = MilvusRetriever(
        collection_name= COLLECTION_NAME,
        client = client,
        # connection_args={"uri": "http://121.43.244.225:19530"},  # 连接参数
        embedding_function=embeddings,
        collection_properties={
            "embedding_field": "embedding",  # 向量字段名
            "text_field": "text"  # 文本字段名
        }
    )
    contexts = milvus_result.retrieve(question)
    # 生成答案
    generated_answer = generate_answer(question,contexts)
    print(f"生成的答案：{generated_answer}")

    # 注意是异步的。并且只传了3个参数，因为无reference参考答案。
    await rag_evaluator.evaluate_metrics(question,contexts,generated_answer)

if __name__ == "__main__":
    import asyncio
    asyncio.run(main())





