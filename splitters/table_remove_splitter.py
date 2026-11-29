import hashlib
import io
import os
import re
from typing import List, Dict, Optional, Generator

import pandas as pd
from markdown_it import MarkdownIt
from markdown_it.tree import SyntaxTreeNode
from PIL import Image
from langchain_core.documents import Document
from langchain_experimental.text_splitter import SemanticChunker
from langchain_text_splitters import MarkdownHeaderTextSplitter


# 模拟缺失的依赖（实际使用时替换为你的真实导入）
class MockEmbedding:
    def embed_documents(self, texts):
        return [[0.1] * 128 for _ in texts]

    def embed_query(self, text):
        return [0.1] * 128


embedding = MockEmbedding()


def get_sorted_md_files(md_dir):
    return [os.path.join(md_dir, f) for f in os.listdir(md_dir) if f.endswith('.md') and not f.startswith('.')]


import logging

log = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


def do_save_to_milvus(docs):
    res = []
    for doc in docs:
        res.append({
            'text': doc.page_content,
            'image_path': doc.metadata.get('image_path', ''),
            'metadata': doc.metadata
        })
    return res


class MarkdownDirSplitter:

    def __init__(self, images_output_dir: str, text_chunk_size: int = 1000):
        """
        :param images_output_dir:  md中的图片存放目录
        :param text_chunk_size: 文本块大小阈值
        """
        self.images_output_dir = images_output_dir
        self.text_chunk_size = text_chunk_size
        os.makedirs(self.images_output_dir, exist_ok=True)

        # 标题层级配置
        self.headers_to_split_on = [
            ("#", "Header 1"),
            ("##", "Header 2"),
            ("###", "Header 3"),
        ]
        self.text_splitter = MarkdownHeaderTextSplitter(self.headers_to_split_on)

        # 语义分割器
        self.semantic_splitter = SemanticChunker(
            embedding, breakpoint_threshold_type="percentile"
        )

        # 初始化Markdown解析器（用于表格解析）
        self.md_parser = MarkdownIt()

    def save_base64_to_image(self, base64_str: str, output_path: str) -> None:
        """将base64字符串解码为图像并保存"""
        if base64_str.startswith("data:image"):
            base64_str = base64_str.split(",", 1)[1]

        img_data = base64.b64decode(base64_str)
        img = Image.open(io.BytesIO(img_data))
        img.save(output_path)

    def find_all_nodes(self, node: SyntaxTreeNode, node_type: str) -> Generator[SyntaxTreeNode, None, None]:
        """
        递归查找指定类型的AST节点（兼容所有版本）
        :param node: 根节点
        :param node_type: 要查找的节点类型（如table）
        :return: 符合条件的节点生成器
        """
        if node.type == node_type:
            yield node
        for child in node.children:
            yield from self.find_all_nodes(child, node_type)

    def parse_markdown_table(self, table_tokens: list) -> Optional[pd.DataFrame]:
        """
        直接解析表格tokens（避开SyntaxTreeNode的版本兼容问题）
        :param table_tokens: markdown-it解析出的表格tokens列表
        :return: 结构化的DataFrame或None
        """
        try:
            rows = []
            for token in table_tokens:
                if token.type == 'table_row':
                    row_cells = []
                    # 遍历行内的单元格token
                    for child in token.children:
                        if child.type in ['table_cell', 'table_header']:
                            # 提取单元格文本
                            cell_text = ''.join([t.content for t in child.children if t.type == 'text']).strip()
                            row_cells.append(cell_text)
                    # 跳过分隔线行（全是短横线的行）
                    if row_cells and not all(c == '-' * len(c) for c in row_cells):
                        rows.append(row_cells)

            if len(rows) < 2:  # 至少需要表头+1行内容
                return None

            # 转换为DataFrame
            df = pd.DataFrame(rows[1:], columns=rows[0])
            return df
        except Exception as e:
            log.error(f"解析表格失败: {e}")
            return None

    def extract_tables_and_clean_text(self, content: str) -> (str, List[pd.DataFrame]):
        """
        提取表格并清理文本（纯Token解析，无AST依赖）
        :param content: Markdown文本
        :return: 移除表格后的文本、表格DataFrame列表
        """
        tables = []
        tokens = self.md_parser.parse(content)

        # 标记表格token的位置
        table_token_indices = []
        i = 0
        while i < len(tokens):
            if tokens[i].type == 'table_open':
                # 找到表格的所有token（table_open -> ... -> table_close）
                table_start = i
                while i < len(tokens) and tokens[i].type != 'table_close':
                    i += 1
                table_end = i + 1
                table_token_indices.append((table_start, table_end))
                # 解析当前表格
                table_tokens = tokens[table_start:table_end]
                df = self.parse_markdown_table(table_tokens)
                if df is not None:
                    tables.append(df)
            i += 1

        # 重新生成移除表格后的文本
        cleaned_tokens = []
        skip_until = -1
        for idx, token in enumerate(tokens):
            if idx < skip_until:
                continue
            # 检查是否是表格起始
            if token.type == 'table_open':
                # 跳过整个表格的token
                while idx < len(tokens) and tokens[idx].type != 'table_close':
                    idx += 1
                skip_until = idx + 1
                continue
            cleaned_tokens.append(token)

        # 将tokens转回文本
        cleaned_content = self.md_parser.renderer.render(cleaned_tokens, self.md_parser.options, {})
        return cleaned_content.strip(), tables

    def process_tables(self, content: str, source: str) -> (str, List[Document]):
        """
        处理Markdown中的表格，提取结构化信息（最终兼容版）
        :param content: Markdown文本内容
        :param source: 源文件路径
        :return: 移除表格后的文本、表格Document列表
        """
        table_docs = []
        if '|' not in content:  # 快速过滤无表格内容
            return content, table_docs

        try:
            # 提取表格并清理文本（纯Token解析，无AST依赖）
            cleaned_content, tables = self.extract_tables_and_clean_text(content)

            # 为每个表格生成Document
            for idx, df in enumerate(tables):
                # 生成表格的结构化描述
                table_text = f"表格{idx + 1}：\n"
                table_text += f"表头：{list(df.columns)}\n"
                table_text += f"行数：{len(df)}\n"
                table_text += f"列数：{len(df.columns)}\n"
                table_text += f"表格内容预览：\n{df.to_string(max_rows=5)}\n"
                table_text += f"表格完整结构化数据（JSON）：\n{df.to_json(ensure_ascii=False, orient='records')}"

                # 创建表格Document
                table_doc = Document(
                    page_content=table_text,
                    metadata={
                        "source": source,
                        "embedding_type": "table",
                        "table_index": idx,
                        "table_rows": len(df),
                        "table_columns": len(df.columns),
                        "table_headers": list(df.columns)
                    }
                )
                table_docs.append(table_doc)

            return cleaned_content, table_docs
        except Exception as e:
            log.error(f"处理表格时出错: {e}")
            return content, table_docs

    def process_images(self, content: str, source: str) -> (str, List[Document]):
        """处理Markdown中的base64图片"""
        image_docs = []
        pattern = r'!\[.*?\]\(data:image/(.*?);base64,(.*?)\)'  # 支持带alt文本的图片

        def replace_image(match):
            img_type = match.group(1).split(';')[0]
            base64_data = match.group(2)

            # 生成唯一文件名
            hash_key = hashlib.md5(base64_data.encode()).hexdigest()
            filename = f"{hash_key}.{img_type if img_type in ['png', 'jpg', 'jpeg'] else 'png'}"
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
        content = re.sub(pattern, replace_image, content, flags=re.DOTALL)
        return content.strip(), image_docs

    def process_md_file(self, md_file: str) -> List[Document]:
        """
        单独处理一个md文件（最终稳定版）
        :param md_file:
        :return:
        """
        with open(md_file, "r", encoding="utf-8") as file:
            content = file.read().strip()

        # 第一步：处理表格（纯Token解析，无AST依赖）
        content, table_docs = self.process_tables(content, md_file)

        # 第二步：处理图片
        content, image_docs = self.process_images(content, md_file)

        # 第三步：分割Markdown内容（仅处理非空文本）
        text_docs = []
        if content:
            split_documents = self.text_splitter.split_text(content)
            for doc in split_documents:
                if doc.page_content.strip():
                    doc.metadata['embedding_type'] = 'text'
                    text_docs.append(doc)

        # 第四步：语义分割长文本
        final_docs = []
        for d in text_docs:
            if len(d.page_content) > self.text_chunk_size:
                final_docs.extend(self.semantic_splitter.split_documents([d]))
            else:
                final_docs.append(d)

        # 合并所有文档（文本+表格+图片）
        final_docs.extend(table_docs)
        final_docs.extend(image_docs)

        return final_docs

    def add_title_hierarchy(self, documents: List[Document], source_filename: str) -> List[Document]:
        """为文档添加标题层级结构"""
        current_titles = {1: "", 2: "", 3: ""}
        processed_docs = []

        for doc in documents:
            new_metadata = doc.metadata.copy()
            new_metadata['source'] = source_filename

            # 更新标题状态
            for level in range(1, 4):
                header_key = f'Header {level}'
                if header_key in new_metadata:
                    current_titles[level] = new_metadata[header_key]
                    for lower_level in range(level + 1, 4):
                        current_titles[lower_level] = ""

            # 补充缺失的标题
            for level in range(1, 4):
                header_key = f'Header {level}'
                if header_key not in new_metadata:
                    new_metadata[header_key] = current_titles[level]

            processed_docs.append(Document(page_content=doc.page_content, metadata=new_metadata))

        return processed_docs

    def process_md_dir(self, md_dir: str, source_filename: str) -> List[Document]:
        """处理指定目录下的所有md文件"""
        md_files = get_sorted_md_files(md_dir)
        all_documents = []
        for md_file in md_files:
            log.info(f"真正处理的文件为： {md_file}")
            all_documents.extend(self.process_md_file(md_file))
        # 添加标题层级
        return self.add_title_hierarchy(all_documents, source_filename)


if __name__ == '__main__':
    # 测试用的临时目录
    md_dir = r'./test_md_dir'
    os.makedirs(md_dir, exist_ok=True)

    # 创建测试Markdown文件（包含表格+图片+文本）
    test_md_content = """# 测试文档
## 测试表格
| 姓名 | 年龄 | 职业 |
|------|------|------|
| 张三 | 25   | 工程师 |
| 李四 | 30   | 设计师 |

## 测试图片
![测试图片](data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==)

## 测试文本
Lambda架构中针对实时数据处理我们可以使用Spark计算框架进行分析,Spark针对实时数据进行分析本质是将实时流数据看成微批进行处理。
"""
    test_md_path = os.path.join(md_dir, 'test.md')
    with open(test_md_path, 'w', encoding='utf-8') as f:
        f.write(test_md_content)

    # 初始化分割器
    splitter = MarkdownDirSplitter(images_output_dir=r'./test_images')
    docs = splitter.process_md_dir(md_dir, source_filename='test.pdf')

    # 保存到Milvus并打印结果
    res: List[Dict] = do_save_to_milvus(docs)
    for i, doc in enumerate(res):
        print(f"\n文档 #{i + 1}:")
        print(f"类型: {doc['metadata']['embedding_type']}")
        if doc['metadata']['embedding_type'] == 'table':
            print(f"内容预览: {doc['text'][:300]}...")
            print(f"表格维度: {doc['metadata']['table_rows']}行 x {doc['metadata']['table_columns']}列")
        else:
            print(f"内容预览: {doc['text'][:200]}...")
        print(f"源文件: {doc['metadata']['source']}")