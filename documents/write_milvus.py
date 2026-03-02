
"""
采用分布式、多进程的方式，将海量的数据写入milvus数据库。
两个进程：
    进程1： 解析markdown文件，变成documents，放入队列中。
    进程2：从队列中取到document数据，放入milvus中。
"""
import multiprocessing
import os
from multiprocessing import Queue

from RAG_project.my_RAG.documents.markdown_parser import MarkdownParser
from RAG_project.my_RAG.documents.milvus_db import MilvusVectorSave
from RAG_project.my_RAG.utils.log_utils import log


def file_parser_process(dir_path:str,output_queue:Queue, batch_size:int = 20):
    """
    这是进程1，相当于是解析目录下所有markdown文件，并分批放入队列output_queue中。
    Queue是一个Python中多进程的库，专门负责进程与进程之间通信
    """
    log.info(f"解析进程开始。正在扫描目录：{dir_path}")
    # 获取目录下的所有md文件。
    md_files = [
        os.path.join(dir_path,f)
        for f in os.listdir(dir_path)
        if f.endswith(".md")
    ]
    if not md_files:
        log.info("警告：未找到任何.md文件。")
        output_queue.put(None)      # 发送终止信号。
        return
    """
    在多进程通信中，发送方（如 file_parser_process）会在所有数据发送完成后，主动向队列中放入一个特殊值 None，作为终止信号。
    接收方（如 milvus_writer_process）通过检查 .get() 返回的值是否为 None，来判断是否所有数据已处理完毕，从而决定是否退出循环。
    """
    parser = MarkdownParser()
    doc_batch = []
    for file_path in md_files:
        try:
            docs = parser.parse_md_to_doc(file_path)
            if docs:
                doc_batch.extend(docs)
            # 达到批次大小（默认值20）时，发送到队列中
            if len(doc_batch)>=batch_size:
                output_queue.put(doc_batch.copy())  # put函数是 Python标准库 multiprocessing.Queue 类的一个方法，用于将数据放入队列中。
                doc_batch.clear()   # 清空当前缓冲区所有的批次的数据
        except Exception as e:
            log.error(f"解析失败，{file_path}:{e}")
            log.exception(e)
    # 发送剩余文档
    if doc_batch:
        output_queue.put(doc_batch)
    # 发送终止信号。.put(None) 是一种常见的多进程通信约定，用于优雅地结束数据传输过程，确保双方都能正确识别数据流的终点。
    output_queue.put(None)
    # 打印结束日志
    log.info(f"解析完成，共处理了{len(md_files)}个文件")

def milvus_writer_process(input_queue: Queue):
    """进程2：从队列中读取数据并写入milvus"""
    log.info(f"写入milvus的进程开始，正在从队列中读取数据")
    mv = MilvusVectorSave()
    mv.create_connection(is_first=True)
    total_count = 0
    while True:
        # 先设置一个阻塞的函数，只有拿到数据了才执行下面的代码
        # .get() 是 multiprocessing.Queue 类的一个方法，用于从队列中取出数据。
        # 它是阻塞式的：如果队列为空，调用 .get() 的进程会一直等待，直到队列中有数据为止。
        try:
            data = input_queue.get()
            if data is None:  # 意味着收到了终止的信号。
                break
            # isinstance 是 Python 内置函数，用于判断一个对象是否是指定类型或类型的子类。
            # 这里是判断data是否是list。
            if isinstance(data,list):
                mv.add_docs(data)
                total_count += len(data)    # data中是多个documents
                log.info(f"累计已写入{total_count}个documents")
        except Exception as e:
            log.error(f"写入数据失败！")
            log.exception(e)

    log.info(f"写入进程已完成，总计写入{total_count}个documents")


if __name__ == '__main__':
    # 配置参数
    md_dir = r'C:\Users\86189\Desktop\MashibingAI\RAG_project\files\md'  # Markdown文件目录
    queue_maxsize = 20  # 队列最大容量（防止内存溢出）

    mv = MilvusVectorSave()
    mv.create_connection()

    # 创建进程间通信队列
    docs_queue = Queue(maxsize=queue_maxsize)

    # 启动子进程
    parser_proc = multiprocessing.Process(
        target=file_parser_process,
        args=(md_dir, docs_queue)
    )
    writer_proc = multiprocessing.Process(
        target=milvus_writer_process,
        args=(docs_queue,)
    )

    parser_proc.start()
    writer_proc.start()

    # 等待进程结束
    parser_proc.join()
    writer_proc.join()

    print("系统提示：所有任务完成")











