from langchain_milvus import Milvus, BM25BuiltInFunction
from pymilvus import MilvusClient, DataType, Function, FunctionType

from RAG_project.my_RAG.documents.markdown_parser import MarkdownParser
from RAG_project.my_RAG.documents.milvus_db import MilvusVectorSave, MILVUS_URI



def test1():
    # 第一种：相似性搜索 + 过滤搜索
    mv = MilvusVectorSave()
    mv.create_connection(is_first=False)
    # result = mv.vector_store_saved.similarity_search(
    #     query= "现在最先进的纳米级清洗技术是什么？",
    #     k = 2,   # 最多返回多少个数据
    #     expr = "category == 'Title'"    # 这里的功能是过滤检索
    # )
    result_score = mv.vector_store_saved.similarity_search_with_score(  # 这个会返回一个包含元组的列表，会显示score
        query= "现在最先进的纳米级清洗技术是什么？",
        k = 2,   # 最多返回多少个数据
        expr = "category == 'Title'"    # 这里的功能是过滤检索
    )
    # for doc in result:
    #     print(doc)
    for doc in result_score:
        print(doc)


def test2():
    """创建一个新的collection"""
    client = MilvusClient(uri = MILVUS_URI) # 这里是从pymilvus导入，而非langchain，因为langchain不支持调整表的结构
    schema = client.create_schema()     # 表结构
    schema.add_field(           # 添加字段
        field_name="id",
        datatype=DataType.INT64,    # DataType是pymilvus中的
        is_primary = True,      #将id字段设置为collection的主键（唯一且非空的字段）
        auto_id = True          # 自动生成值
    )
    schema.add_field(           # 添加字段,需要全文检索的时候再加分词器
        field_name="text",
        datatype=DataType.VARCHAR,    # DataType是pymilvus中的
        enable_analyzer = True,     # 开启分词（其实本来就开启了分词器，但是是英文，我们需要额外加入中文分词器）
        analyzer_params = {"type":"chinese"},
        max_length = 6000,
    )
    schema.add_field(           # 添加字段
        field_name="sparse",
        datatype=DataType.SPARSE_FLOAT_VECTOR,    # DataType是pymilvus中的
    )
    schema.add_field(           # 添加字段，不需要全文检索的时候不要加分词，否则检索速度会慢。这里category不需要全文检索，只需匹配即可
        field_name="category",
        datatype=DataType.VARCHAR,    # DataType是pymilvus中的
        max_length = 1000,
    )
    bm25_function = Function(
        name = "text_bm25_emb",
        input_field_names = ["text"],
        output_field_names = ["sparse"],
        function_type = FunctionType.BM25,
    )
    schema.add_function(bm25_function)

    index_params = client.prepare_index_params()
    index_params.add_index(
        field_name="sparse",
        index_name="sparse_inverted_index",
        index_type="SPARSE_INVERTED_INDEX",  # Inverted index type for sparse vectors
        metric_type="BM25",
        params={
            "inverted_index_algo": "DAAT_MAXSCORE",
            # Algorithm for building and querying the index. Valid values: DAAT_MAXSCORE, DAAT_WAND, TAAT_NAIVE.
            "bm25_k1": 1.6,  # 范围：[1.2 ~ 2.0]
            "bm25_b": 0.75
        },
    )
    # 先判断是否存在，若存在则删除。再创建collection
    if 'demo' in client.list_collections():
        # 先释放， 再删除索引，再删除collection
        client.release_collection(collection_name='demo')
        client.drop_index(collection_name='demo', index_name='sparse_inverted_index')
        # client.drop_index(collection_name='demo', index_name='dense_inverted_index')
        client.drop_collection(collection_name='demo')

    client.create_collection(
        collection_name='demo',
        schema=schema,
        index_params=index_params
    )
def test3():
    """往collection中插入数据"""
    vector_store = Milvus(      # 这里是导入langchain_milvus中的Milvus
        embedding_function= None,
        collection_name="demo",
        builtin_function=BM25BuiltInFunction(output_field_names="sparse"),
        vector_field=["sparse"],    # 这里不需要index_params,因为创建表的时候已经用上了
        consistency_level="Strong",
        auto_id=True,
        connection_args={"uri": MILVUS_URI}
    )
    # 获得文件内容
    test1 = MarkdownParser()
    md_path = r'C:\Users\86189\Desktop\MashibingAI\RAG_project\RAG_PROJECT\datas\md\tech_report_0tfhhamx.md'
    test1_docs = test1.parse_md_to_doc(md_path)
    # 将docs插入到collection中，其实是插入到上面新建的的vector_store中
    vector_store.add_documents(test1_docs)    # 实际的documents中不止上面我们定义的4个字段（add_field），所以再milvus中是把其他字段都丢弃了。
def test4():
    """全文搜索测试"""
    vector_store = Milvus(      # 这里是导入langchain_milvus中的Milvus
        embedding_function= None,   # 这里不做密集向量检索，所以设置为空。
        collection_name="demo",
        builtin_function=BM25BuiltInFunction(output_field_names="sparse"),
        vector_field=["sparse"],    # 这里不需要index_params,因为创建表的时候已经用上了
        consistency_level="Strong",
        auto_id=True,
        connection_args={"uri": MILVUS_URI}
    )
    res = vector_store.similarity_search_with_score(
        query="活性氧原子",
        k = 2,
    )
    for doc in res:
        print(doc)

if __name__ == '__main__':
    # test2()     # 创建表结构
    # test3()     # 插入数据
    test4()     # 测试全文检索（BM25稀疏向量检索）
    # 特别注意！ 如果全文搜索是中文内容，必须在添加字段add_field时加上
    # enable_analyzer = True,
    # analyzer_params = {"type":"chinese"},
    # 否则会搜索失败。
