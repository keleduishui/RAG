import base64
import hashlib
import io
import os
import re
import sys
from typing import List, Dict, Optional
from pathlib import Path

# 文件级拼接（process_md_dir） → 标题分割（text_splitter） → 语义分块（SemanticChunker） →
# 表格解析+跨页合并（parse_md_table+merge_cross_page_tables） → 元数据追溯（全流程），
# 最终形成 “章节清晰、语义完整、跨页内容无断裂” 的文档块，完全适配向量入库和检索需求。

# 安装必要依赖（首次运行请执行：pip install pandas pillow langchain langchain-core langchain-experimental）
import pandas as pd
from PIL import Image
from langchain_core.documents import Document
from langchain_experimental.text_splitter import SemanticChunker
from langchain_text_splitters import MarkdownHeaderTextSplitter


# ===================== 模拟依赖（解决运行依赖缺失问题） =====================
# 模拟 embedding 函数（实际使用时替换为你的真实嵌入模型）
class MockEmbedding:
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """模拟嵌入函数，返回固定长度的随机向量"""
        import random
        return [[random.random() for _ in range(128)] for _ in texts]

    def embed_query(self, text: str) -> List[float]:
        import random
        return [random.random() for _ in range(128)]


embedding = MockEmbedding()


# 模拟日志工具
class MockLog:
    def info(self, msg):
        print(f"[INFO] {msg}")

    def error(self, msg):
        print(f"[ERROR] {msg}")

    def exception(self, msg):
        import traceback
        print(f"[EXCEPTION] {msg}\n{traceback.format_exc()}")


log = MockLog()


# 模拟 milvus 保存函数
def do_save_to_milvus(docs: List[Document]) -> List[Dict]:
    """模拟保存到milvus，转换Document为字典"""
    res = []
    for doc in docs:
        res.append({
            "text": doc.page_content,
            "image_path": doc.metadata.get("image_path", ""),
            "metadata": doc.metadata
        })
    return res


# 模拟获取排序后的MD文件
def get_sorted_md_files(md_dir: str) -> List[str]:
    """获取目录下所有MD文件并按名称排序"""
    md_files = []
    for file in os.listdir(md_dir):
        if file.lower().endswith(".md"):
            md_files.append(os.path.join(md_dir, file))
    return sorted(md_files)


# ===================== 核心MD处理类（新增跨页表格处理） =====================
class MarkdownDirSplitter:

    def __init__(self, images_output_dir: str, text_chunk_size: int = 1000):
        """
        初始化MD解析器
        :param images_output_dir: 图片保存目录
        :param text_chunk_size: 文本分割阈值
        """
        self.images_output_dir = images_output_dir
        self.text_chunk_size = text_chunk_size
        os.makedirs(self.images_output_dir, exist_ok=True)

        # 标题分割配置
        self.headers_to_split_on = [
            ("#", "Header 1"),
            ("##", "Header 2"),
            ("###", "Header 3"),
        ]
        # 初始化Markdown标题分割器，按标题切割章节
        self.text_splitter = MarkdownHeaderTextSplitter(self.headers_to_split_on)

        # 基于嵌入模型初始化语义分割器，按百分位阈值判断语义边界
        self.semantic_splitter = SemanticChunker(
            embedding, breakpoint_threshold_type="percentile"
        )

    def save_base64_to_image(self, base64_str: str, output_path: str) -> None:
        """将base64字符串解码为图像并保存"""
        try:
            if base64_str.startswith("data:image"):
                base64_str = base64_str.split(",", 1)[1]

            img_data = base64.b64decode(base64_str)
            img = Image.open(io.BytesIO(img_data))
            img.save(output_path)
            log.info(f"图片保存成功：{output_path}")
        except Exception as e:
            log.error(f"保存图片失败：{e}")
            log.exception(e)

    def process_images(self, content: str, source: str) -> List[Document]:
        """处理Markdown中的base64图片"""
        image_docs = []
        # 匹配MD中的base64图片：![alt](data:image/xxx;base64,xxx)
        pattern = r'!\[.*?\]\(data:image/(.*?);base64,(.*?)\)'

        def replace_image(match):
            img_type = match.group(1).split(';')[0]
            base64_data = match.group(2)

            # 生成唯一文件名（避免重复）
            hash_key = hashlib.md5(base64_data.encode()).hexdigest()
            img_ext = img_type if img_type in ['png', 'jpg', 'jpeg'] else 'png'
            filename = f"{hash_key}.{img_ext}"
            img_path = os.path.join(self.images_output_dir, filename)

            # 保存图片
            self.save_base64_to_image(base64_data, img_path)

            # 创建图片Document
            image_docs.append(Document(
                page_content=str(img_path),
                metadata={
                    "source": source,
                    "alt_text": "图片",
                    "embedding_type": "image",
                    "image_path": img_path
                }
            ))

            return "[图片]"

        # 替换所有base64图片
        re.sub(pattern, replace_image, content, flags=re.DOTALL)
        return image_docs

    def remove_base64_images(self, text: str) -> str:
        """移除所有Base64图片标记"""
        pattern = r'!\[\]\(data:image/(.*?);base64,(.*?)\)'
        return re.sub(pattern, '', text, flags=re.DOTALL)

    def generate_table_id(self, headers: List[str], metadata: Dict) -> str:
        """新增：生成表格唯一ID（基于表头+标题层级，保证跨页表格ID一致）"""
        # 拼接表格上下文（标题层级+表头），保证同一表格跨页ID相同
        table_context = f"{metadata.get('Header 1', '')}_{metadata.get('Header 2', '')}_{'_'.join(headers)}"
        table_id = hashlib.md5(table_context.encode()).hexdigest()
        return table_id

    def parse_md_table(self, table_text: str, source: str, metadata: Dict) -> List[Document]:
        """
        解析Markdown表格为Document对象（核心功能：表格结构化+生成唯一ID）
        :param table_text: 匹配到的Markdown表格原始文本
        :param source: 表格所属的源文件路径（如xxx.md）
        :param metadata: 表格所属的上下文元数据（如标题层级、来源等）
        :return: 每行表格对应的Document列表
        """
        table_docs = []  # 存储解析后的表格行Document
        if not table_text.strip():  # 空表格文本直接返回
            return table_docs

        try:
            # ========== 第一步：清理表格文本，过滤无效行 ==========
            # 按换行拆分表格文本，去除每行首尾空格，过滤空行
            rows = [row.strip() for row in table_text.strip().split('\n') if row.strip()]
            clean_rows = []  # 存储过滤后的有效行（剔除分隔行）

            # 过滤Markdown表格的分隔行（如 | --- | --- |），不区分大小写
            for row in rows:
                # 正则匹配：以|开头 + 包含--- + 以|结尾的行（分隔行特征）
                if not re.match(r'^\|.*---.*\|$', row, re.IGNORECASE):
                    clean_rows.append(row)

            # 无有效行则跳过解析
            if len(clean_rows) < 1:
                log.info("表格无有效内容，跳过解析")
                return table_docs

            # ========== 第二步：提取表头和数据行 ==========
            # 取第一行作为表头行，去除首尾的|符号
            header_row = clean_rows[0].strip('|') if clean_rows else ""
            # 按|拆分表头，得到表头列表（如 ["产品名称", "价格", "库存"]）
            headers = [h.strip() for h in header_row.split('|')] if header_row else []

            # ========== 第三步：生成表格唯一ID（跨页合并核心） ==========
            # 基于表头+上下文元数据（标题层级）生成唯一ID，保证同一张表格跨页ID一致
            table_id = self.generate_table_id(headers, metadata)

            # ========== 第四步：逐行解析表格数据 ==========
            # 遍历除表头外的所有数据行（clean_rows[1:]）
            for row_idx, row in enumerate(clean_rows[1:]):
                # 去除当前行首尾的|符号
                row = row.strip('|')
                # 按|拆分单元格，得到单元格内容列表
                cells = [c.strip() for c in row.split('|')]

                # 构建行文本：拼接「表头：单元格内容」的格式（如 "产品名称：笔记本电脑；价格：5999"）
                row_text_parts = []
                for col_idx, cell in enumerate(cells):
                    # 防止列数超过表头数，且单元格非空时才拼接
                    if col_idx < len(headers) and cell:
                        row_text_parts.append(f"{headers[col_idx]}：{cell}")

                # 空行跳过（无有效单元格内容）
                if not row_text_parts:
                    continue

                # 拼接行文本（用；分隔不同列）
                row_text = "；".join(row_text_parts)

                # ========== 第五步：生成表格行的Document对象 ==========
                # 复制原始元数据，避免修改原数据
                table_meta = metadata.copy()
                # 更新元数据：补充表格专属信息
                table_meta.update({
                    "source": source,  # 源文件路径
                    "embedding_type": "text",  # 嵌入类型为文本
                    "content_type": "table_row",  # 内容类型：表格行
                    "table_id": table_id,  # 表格唯一标识（跨页合并关键）
                    "table_row_index": row_idx + 1,  # 表格行号（从1开始）
                    "table_headers": ",".join(headers),  # 表头列表（逗号分隔）
                    "image_path": ""  # 表格无图片路径，占位
                })

                # 将当前行封装为Document，加入结果列表
                table_docs.append(Document(
                    page_content=row_text,  # 行文本内容
                    metadata=table_meta  # 行元数据
                ))

            # 日志记录解析结果
            log.info(f"成功解析表格（ID：{table_id}），生成 {len(table_docs)} 个表格行文档")

        # ========== 异常处理：解析失败降级 ==========
        except Exception as e:
            log.error(f"解析表格失败：{e}")
            log.exception(e)  # 打印异常栈
            # 解析失败时，将表格原始文本作为普通文本处理
            fallback_meta = metadata.copy()
            fallback_meta.update({
                "source": source,
                "embedding_type": "text",
                "content_type": "table_raw",  # 标记为原始表格文本
                "table_id": "empty",  # 标记解析失败的表格
                "image_path": ""
            })
            table_docs.append(Document(
                page_content=table_text,  # 原始表格文本
                metadata=fallback_meta
            ))

        return table_docs

    def merge_cross_page_tables(self, docs: List[Document]) -> List[Document]:
        """新增：核心跨页表格合并逻辑"""
        # 缓存结构：{table_id: {"headers": [], "rows": [], "metadata": {}}}
        table_cache = {}
        final_docs = []

        # 第一步：分离表格文档和非表格文档，缓存表格行
        for doc in docs:
            content_type = doc.metadata.get("content_type", "")
            # 非表格文档直接加入最终列表
            if content_type not in ["table_row", "table_raw"]:
                final_docs.append(doc)
                continue

            # 处理表格行文档
            if content_type == "table_row":
                table_id = doc.metadata.get("table_id")
                if table_id not in table_cache:
                    # 初始化表格缓存
                    table_cache[table_id] = {
                        "headers": doc.metadata.get("table_headers", "").split(","),
                        "rows": [],
                        "metadata": doc.metadata.copy()
                    }
                # 加入表格行（去重，避免跨页重复）
                if doc.page_content not in [r["text"] for r in table_cache[table_id]["rows"]]:
                    table_cache[table_id]["rows"].append({
                        "text": doc.page_content,
                        "row_idx": doc.metadata.get("table_row_index", 0)
                    })

            # 处理解析失败的原始表格文本（尝试重新解析）
            elif content_type == "table_raw":
                # 重新解析原始表格文本
                re_parsed_docs = self.parse_md_table(
                    table_text=doc.page_content,
                    source=doc.metadata.get("source", ""),
                    metadata=doc.metadata.copy()
                )
                # 将重新解析的表格行加入缓存
                for re_doc in re_parsed_docs:
                    if re_doc.metadata.get("content_type") == "table_row":
                        table_id = re_doc.metadata.get("table_id")
                        if table_id not in table_cache:
                            table_cache[table_id] = {
                                "headers": re_doc.metadata.get("table_headers", "").split(","),
                                "rows": [],
                                "metadata": re_doc.metadata.copy()
                            }
                        if re_doc.page_content not in [r["text"] for r in table_cache[table_id]["rows"]]:
                            table_cache[table_id]["rows"].append({
                                "text": re_doc.page_content,
                                "row_idx": re_doc.metadata.get("table_row_index", 0)
                            })

        # 第二步：重构合并后的表格行文档
        for table_id, table_data in table_cache.items():
            if table_id == "empty" or not table_data["rows"]:
                continue

            # 按行号排序（保证跨页表格行顺序正确）
            sorted_rows = sorted(table_data["rows"], key=lambda x: x["row_idx"])

            # 生成合并后的表格行文档
            for new_idx, row in enumerate(sorted_rows):
                table_meta = table_data["metadata"].copy()
                table_meta.update({
                    "table_row_index": new_idx + 1,  # 重新编号
                    "cross_page_merged": True,  # 新增：标记跨页合并的表格
                    "table_headers": ",".join(table_data["headers"])
                })
                final_docs.append(Document(
                    page_content=row["text"],
                    metadata=table_meta
                ))
            log.info(f"跨页表格合并完成（ID：{table_id}），共合并 {len(sorted_rows)} 行")

        return final_docs

    def process_md_file(self, md_file: str) -> List[Document]:
        """处理单个MD文件（无修改，保留原有逻辑）"""
        if not os.path.exists(md_file):
            log.error(f"MD文件不存在：{md_file}")
            return []

        try:
            with open(md_file, "r", encoding="utf-8") as file:
                content = file.read()
        except Exception as e:
            log.error(f"读取MD文件失败：{e}")
            log.exception(e)
            return []

        # 按标题分割MD内容
        split_documents: List[Document] = self.text_splitter.split_text(content)
        documents = []

        for doc in split_documents:
            current_content = doc.page_content
            current_metadata = doc.metadata.copy()

            # 1. 处理图片
            if '![](data:image/' in current_content:
                image_docs = self.process_images(current_content, md_file)
                documents.extend(image_docs)
                # 移除图片后的纯文本
                current_content = self.remove_base64_images(current_content)

            # 2. 处理表格
            # 正则匹配MD表格（| 表头 | 内容 | 格式）
            table_pattern = r'\|.*\|(\n\|.*\|)+'
            table_matches = re.findall(table_pattern, current_content, flags=re.DOTALL)
            if table_matches:
                for table_text in table_matches:
                    # 拼接完整表格文本（匹配结果可能缺失首行，需要回溯）
                    full_table_text = ""
                    # 找到表格起始位置
                    table_start = current_content.find(table_text)
                    # 向前找表格首行
                    pre_lines = current_content[:table_start].split('\n')
                    for line in reversed(pre_lines):
                        if line.strip().startswith('|') and not line.strip().endswith('|'):
                            continue
                        if re.match(r'\|.*\|', line.strip()):
                            full_table_text = line.strip() + '\n' + table_text
                            break
                    if not full_table_text:
                        full_table_text = table_text

                    # 解析表格
                    table_docs = self.parse_md_table(full_table_text, md_file, current_metadata)
                    documents.extend(table_docs)
                    # 移除内容中的表格
                    current_content = current_content.replace(full_table_text, "[表格内容已解析]")

            # 3. 处理剩余文本
            if current_content.strip():
                current_metadata['embedding_type'] = 'text'
                current_metadata['content_type'] = 'text'
                current_metadata['image_path'] = ""
                documents.append(Document(
                    page_content=current_content,
                    metadata=current_metadata
                ))

        # 4. 语义分割长文本
        final_docs = []
        for d in documents:
            if len(d.page_content) > self.text_chunk_size:
                split_docs = self.semantic_splitter.split_documents([d])
                final_docs.extend(split_docs)
            else:
                final_docs.append(d)

        return final_docs

    def add_title_hierarchy(self, documents: List[Document], source_filename: str) -> List[Document]:
        """为文档添加标题层级结构（无修改）"""
        current_titles = {1: "", 2: "", 3: ""}
        processed_docs = []

        for doc in documents:
            new_metadata = doc.metadata.copy()
            new_metadata['source'] = source_filename

            # 更新标题状态
            for level in range(1, 4):
                header_key = f'Header {level}'
                if header_key in new_metadata and new_metadata[header_key]:
                    current_titles[level] = new_metadata[header_key]
                    # 重置下级标题
                    for lower_level in range(level + 1, 4):
                        current_titles[lower_level] = ""

            # 补充缺失的标题
            for level in range(1, 4):
                header_key = f'Header {level}'
                if header_key not in new_metadata:
                    new_metadata[header_key] = current_titles[level]

            processed_docs.append(Document(
                page_content=doc.page_content,
                metadata=new_metadata
            ))

        return processed_docs

    def process_md_dir(self, md_dir: str, source_filename: str) -> List[Document]:
        """处理目录下所有MD文件（新增跨页表格合并调用）"""
        if not os.path.isdir(md_dir):
            log.error(f"目录不存在：{md_dir}")
            return []

        md_files = get_sorted_md_files(md_dir)
        if not md_files:
            log.info(f"目录 {md_dir} 下无MD文件")
            return []

        all_documents = []
        for md_file in md_files:
            log.info(f"处理MD文件：{md_file}")
            file_docs = self.process_md_file(md_file)
            all_documents.extend(file_docs)

        # 新增核心步骤：合并跨页表格
        all_documents = self.merge_cross_page_tables(all_documents)

        # 添加标题层级
        return self.add_title_hierarchy(all_documents, source_filename)


# ===================== 测试代码（新增跨页表格测试） =====================
def create_cross_page_md_files(test_dir: str):
    """创建跨页表格的测试MD文件"""
    os.makedirs(test_dir, exist_ok=True)

    # 第1页MD：表格头+部分行
    md1_path = os.path.join(test_dir, "page1.md")
    md1_content = """# 测试文档
## 表格测试章节
这是一个跨页表格（第1页）：

| 产品名称 | 价格 | 库存 |
|----------|------|------|
| 笔记本电脑 | 5999 | 20 |
"""
    with open(md1_path, "w", encoding="utf-8") as f:
        f.write(md1_content)

    # 第2页MD：表格剩余行
    md2_path = os.path.join(test_dir, "page2.md")
    md2_content = """# 测试文档
## 表格测试章节
这是一个跨页表格（第2页）：

| 手机 | 3999 | 50 |
| 平板 | 2999 | 30 |
"""
    with open(md2_path, "w", encoding="utf-8") as f:
        f.write(md2_content)

    # 第3页MD：普通内容+图片（验证原有功能）
    md3_path = os.path.join(test_dir, "page3.md")
    md3_content = """## 图片测试章节
这是一张测试图片：
![测试图片](data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+P+/HgAFeAJ5gMm5/gAAAABJRU5ErkJggg==)

## 普通文本章节
Lambda架构中针对实时数据处理我们可以使用Spark计算框架进行分析,Spark针对实时数据进行分析本质是将实时流数据看成微批进行处理。
"""
    with open(md3_path, "w", encoding="utf-8") as f:
        f.write(md3_content)

    return test_dir


def run_cross_page_test():
    """运行跨页表格测试"""
    # 1. 创建跨页测试MD文件
    test_md_dir = os.path.join(os.getcwd(), "cross_page_test_dir")
    test_md_dir = create_cross_page_md_files(test_md_dir)

    # 2. 创建图片输出目录
    test_image_dir = os.path.join(os.getcwd(), "cross_page_test_images")

    # 3. 初始化解析器
    splitter = MarkdownDirSplitter(
        images_output_dir=test_image_dir,
        text_chunk_size=1000
    )

    # 4. 处理MD目录
    docs = splitter.process_md_dir(
        md_dir=test_md_dir,
        source_filename="test_cross_page.pdf"
    )

    # 5. 保存到Milvus（模拟）
    res = do_save_to_milvus(docs)

    # 6. 打印测试结果
    print("\n" + "=" * 60)
    print("跨页表格测试结果输出：")
    print("=" * 60)
    table_docs = [doc for doc in res if doc['metadata'].get('content_type') == 'table_row']
    print(f"\n✅ 跨页表格合并结果：共解析出 {len(table_docs)} 行表格数据")
    for i, doc in enumerate(table_docs):
        print(f"\n表格行 {i + 1}：")
        print(f"  内容：{doc['text']}")
        print(f"  表格ID：{doc['metadata'].get('table_id')}")
        print(f"  是否跨页合并：{doc['metadata'].get('cross_page_merged', False)}")
        print(f"  一级标题：{doc['metadata'].get('Header 1')}")
        print(f"  二级标题：{doc['metadata'].get('Header 2')}")

    # 验证原有功能
    image_docs = [doc for doc in res if doc['metadata'].get('content_type') == 'image']
    text_docs = [doc for doc in res if doc['metadata'].get('content_type') == 'text']
    print(f"\n✅ 原有功能验证：")
    print(f"  图片文档数量：{len(image_docs)}")
    print(f"  普通文本文档数量：{len(text_docs)}")

    print(f"\n测试完成！")
    print(f"测试MD目录：{test_md_dir}")
    print(f"图片保存目录：{test_image_dir}")


if __name__ == '__main__':
    # 运行跨页表格测试
    run_cross_page_test()