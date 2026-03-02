from langchain_community.document_loaders import UnstructuredMarkdownLoader
from langchain_core.documents import Document
from langchain_experimental.text_splitter import SemanticChunker

from RAG_project.my_RAG.llm_models.embedding_model import bge_embedding
from RAG_project.my_RAG.utils.log_utils import log

class MarkdownParser:
    """专门负责markdown文件的加载和解析，相当于将md文件变成langchain中的documents列表"""
    def __init__(self):
        """这是一个语义切割的库：SemanticChunker,
        参数1 embedding_model：是我自己用小爱AI，调用的是BGE的embedding模型
        参数2 breakpoint_threshold_type="percentile"是指句子间差异的百分比。还有3种，见markdown或者录播课。
        """
        self.text_splitter = SemanticChunker(
            bge_embedding, breakpoint_threshold_type="percentile"
        )

    def text_chunker(self, docs: list[Document]) -> list[Document]:
        new_docs = []
        for d in docs:
            if len(d.page_content) > 5000:  # 内容超出了阈值，则按照语义再切割
                new_docs.extend(self.text_splitter.split_documents([d]))
                continue        # 跳出循环（这里就是忽略下面的append）
            new_docs.append(d)
        return new_docs
    def parse_md(self,md_file:str) -> list[Document]:
        """加载markdown文件，用UnstructuredMarkdownLoader解析，逐个放到docs列表中"""
        loader= UnstructuredMarkdownLoader(
            file_path=md_file,
            mode='elements',
            strategy='fast'
        )
        docs = []
        for doc in loader.lazy_load():
            docs.append(doc)
        return docs

    def merge_title_content(self, docs: list[Document]) -> list[Document]:
        """
        由于默认的切片方式太细了，需要把它合并一下。
        最终的merged_data中，包含：无标题的叙述性文本+有标题的文本（根据parent_id划分）
        """
        merged_data = []
        parent_dict = {}  # 是一个字典，保存所有的父document， key为当前父document的ID
        for document in docs:
            # 获取document中的metadata
            metadata = document.metadata
            # 去除元数据中的language字段
            if 'languages' in metadata:
                metadata.pop('languages')
            # 获取元数据中的parent_id, category
            parent_id = metadata.get('parent_id', None)
            category = metadata.get('category', None)
            element_id = metadata.get('element_id', None)
            # 将叙述性文本都放入merged_data
            if category == 'NarrativeText' and parent_id is None:   # 无标题的叙述性文字
                merged_data.append(document)
            # 将标题、有parent_id 的非标题，放入parent_dict中,并修改其中的page_content 内容。
            if category == 'Title':                                 # 标题
                document.metadata['title'] = document.page_content
                if parent_id in parent_dict:
                    document.page_content = parent_dict[parent_id].page_content + ' -> ' + document.page_content
                parent_dict[element_id] = document
            if category != 'Title' and parent_id:
                parent_dict[parent_id].page_content = parent_dict[parent_id].page_content + ' ' + document.page_content
                parent_dict[parent_id].metadata['category'] = 'content'     # 设置字段，便于后续的过滤处理
        # 处理字典:将parent_dict这个字典中的value都逐个放进merged_data
        # extend函数：将可迭代对象中的所有元素逐个添加到列表末尾，列表长度增加对应元素个数
        if parent_dict is not None:
            merged_data.extend(parent_dict.values())

        return merged_data

    def parse_md_to_doc(self,md_file:str,encoding = "utf-8") -> list[Document]:
        """将做好的docs列表进一步变成langchain的Document格式"""
        docs = self.parse_md(md_file)
        log.info(f"文件解析之后的docs长度为：{len(docs)}")

        merged_documents = self.merge_title_content(docs)
        log.info(f'文件合并后的长度: {len(merged_documents)}')

        chunk_documents = self.text_chunker(merged_documents)
        log.info(f'语义切割后的长度: {len(chunk_documents)}')
        return chunk_documents

if __name__ == '__main__':
    test1 = MarkdownParser()
    md_path = r'C:\Users\86189\Desktop\MashibingAI\RAG_project\RAG_PROJECT\datas\md\overview.md'
    test1_docs = test1.parse_md_to_doc(md_path)
    for item in test1_docs:
        print(f"元数据: {item.metadata}")
        print(f"标题: {item.metadata.get('title', None)}")
        print(f"doc的内容: {item.page_content}\n")
        print("------" * 10)




