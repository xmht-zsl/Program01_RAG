from langchain_core.documents import Document
from langchain_milvus import Milvus, BM25BuiltInFunction
from pymilvus import MilvusClient, IndexType
from pymilvus.client.types import MetricType

from RAG_project.my_RAG.documents.markdown_parser import MarkdownParser
from RAG_project.my_RAG.llm_models.embedding_model import bge_embedding

MILVUS_URI = "http://121.43.244.225:19530"  # 根据阿里云弹性云服务器给出的动态公网IP，每次运行都需要调整。
COLLECTION_NAME = "collection01"
class MilvusVectorSave:
    """将新的document数据插入到milvus中"""
    def __init__(self):
        """自定义collection的索引"""
        self.vector_store_saved = None
        self.index_params = [
            {   # 密集向量的字段
                "field_name":"dense",
                "index_name":"dense_vector_index",
                "index_type":IndexType.HNSW,    # 索引类型。pymilvus中导入,HNSW:分层可导航小世界，一种基于图的近似最近邻搜索算法
                "metric_type":MetricType.IP,    # 相似度的度量方式。pymilvus中导入,IP(内积，用于衡量向量方向的相似性)
                "params":{"M":16,"efConstruction":64},
                # M(邻接节点数), efConstruction(索引构建时的搜索范围)
                # M：在 HNSW 索引中，这代表每个节点在图中连接的邻居数量。M值越大，图的连通性越好，搜索精度可能越高，但对显存要求高，也会增加索引的存储需求和构建时间。
                # efConstruction：这个参数决定了在构建 HNSW 索引的每一层时，搜索候选邻居的范围大小。较大的 efConstruction值有助于构建更高质量的图结构，从而提升搜索准确性，但也会增加索引构建时间。
            },
            {   # 稀疏向量的字段
                "field_name": "sparse",
                "index_name": "sparse_inverted_index",      # inverted反向的
                "index_type": "SPARSE_INVERTED_INDEX",
                "metric_type": "BM25",
                "params": {
                "inverted_index_algo": "DAAT_MAXSCORE",
                # Algorithm for building and querying the index. Valid values: DAAT_MAXSCORE, DAAT_WAND, TAAT_NAIVE.
                "bm25_k1": 1.2,
                "bm25_b": 0.75}
            }
        ]

    def create_connection(self, is_first = False):
        """创建一个连接，过程中会创建collection： milvus + langchain。pip install  langchain-milvus"""
        milvus_client = MilvusClient(uri = MILVUS_URI)      # uri是公网IP,似乎每次启动都不一样
        # 先判断collection是否存在，若存在则删掉(之后重新创建)。
        if is_first:
            if COLLECTION_NAME in milvus_client.list_collections():
                # 删除collection前先释放，就是把里面的内容清空。否则会报错。
                milvus_client.release_collection(collection_name = COLLECTION_NAME)
                # 再删除collection中的索引
                milvus_client.drop_index(collection_name=COLLECTION_NAME, index_name="dense_vector_index")
                milvus_client.drop_index(collection_name=COLLECTION_NAME, index_name="sparse_inverted_index")
                # 最后删除collection
                milvus_client.drop_collection(collection_name=COLLECTION_NAME)

        # 若collection存在则加载；若不存在则创建。
        self.vector_store_saved = Milvus(       # 这里的Milvus是langchain中的milvus，不是pymilvus中的。
            embedding_function= bge_embedding,          # 这个是自定义的
            collection_name = COLLECTION_NAME,  # 若collection存在则加载；若不存在则创建。
            builtin_function = BM25BuiltInFunction(),       # 这个function要从langchain——milvus中导入
            # 定义向量字段，必须要按顺序
            vector_field= ["dense","sparse"],
            index_params=self.index_params,
            consistency_level="Strong",     # strong是最高一致性，所有查询都能看到最新数据
            auto_id=True,
            connection_args={"uri": MILVUS_URI}
        )
    def add_docs(self,docs:list[Document]):
        """添加新的数据，保存到milvus中"""
        self.vector_store_saved.add_documents(docs)  # docs是list(Document)

if __name__ == '__main__':
    test1 = MarkdownParser()
    md_path = r'C:\Users\86189\Desktop\MashibingAI\RAG_project\RAG_PROJECT\datas\md\tech_report_0tfhhamx.md'
    test1_docs = test1.parse_md_to_doc(md_path)

    mv = MilvusVectorSave()
    mv.create_connection(is_first=True)
    mv.add_docs(test1_docs)
    client = mv.vector_store_saved.client
    description_collection= client.describe_collection(
        collection_name = COLLECTION_NAME
    )
    print(f"表结构是：{description_collection}")
    # 得到当前表的所有的index
    res = client.list_indexes(
        collection_name=COLLECTION_NAME
    )
    print(f"表中所有的索引是：{res}")
    if res:
        for i in res:
            # 得到索引的描述
            description_index = client.describe_index(
                collection_name=COLLECTION_NAME,
                index_name=i
            )
            print(description_index)
    result = client.query(
        collection_name = COLLECTION_NAME,
        filter = "category == 'Title'", # 查询所有category是Title的数据
        output_fields = ["text","category","filename"],    # 指定要返回的字段
    )
    print(f"测试“过滤查询”已完成，结果是{result}")
    # milvus数据库中，不支持列表中的字符串。language中一般是:["zho","kor"]，所以会报错。
    # 所以可以把language去掉，或者把language的列表变成字符串。

