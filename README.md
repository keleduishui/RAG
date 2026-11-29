# Multimodal RAG

一个基于 **LangGraph + Milvus + Gradio** 的多模态检索增强生成（RAG）项目：把 PDF 文档解析成 Markdown 与图片，切分后写入向量数据库，再用多模态大模型做检索问答。

## 功能

- **PDF 解析**：调用 dots_ocr 把 PDF 逐页解析成 Markdown + 页面图片
- **文档切分**：按标题层级切分 Markdown，保持章节结构，图片与文本对齐
- **向量入库**：文本走 dense + sparse 双路向量，写入 Milvus
- **检索问答**：LangGraph 编排检索、评估、生成节点，支持多轮上下文
- **Web 界面**：Gradio 提供上传、解析、入库、问答的完整流程
- **前端**：`frontend/` 下有独立的 Vite 前端

## 目录结构

```
Multimodal_RAG/
├── main.py                    # Gradio 主入口：上传 → 解析 → 入库
├── my_llm.py                  # 各类大模型客户端初始化
├── dots_ocr/                  # PDF 解析（OCR + 版面分析）
├── splitters/                 # Markdown 切分
├── milvus_db/                 # Milvus 集合与读写操作
├── graph/                     # LangGraph 工作流（检索/评估/生成/记忆）
├── evaluate/                  # 评估脚本
├── frontend/                  # Vite 前端
├── utils/                     # 环境变量、日志、嵌入、通用工具
└── 学习笔记/                   # 开发过程记录
```

## 环境准备

```bash
# 1. 创建环境（示例用 conda）
conda create -n multimodal-rag python=3.10
conda activate multimodal-rag

# 2. 安装依赖
pip install -r requirements.txt

# 3. 配置密钥
cp .env.example .env
# 编辑 .env，填入你自己的 API Key 与 Milvus 连接信息
```

`.env` 已被 `.gitignore` 排除，**不要提交**。

## 运行

```bash
# 启动 Gradio 界面
python main.py
```

默认在 `http://127.0.0.1:7860` 打开。

## 配置项

| 变量 | 说明 |
|---|---|
| `OPENAI_HK_API_KEY` / `OPENAI_HK_BASE_URL` | OpenAI 兼容中转站（gpt-4o-mini） |
| `DASHSCOPE_API_KEY` / `DASHSCOPE_BASE_URL` | 阿里云百炼（qwen3-vl-plus 多模态、text-embedding-v4） |
| `ZHIPU_API_KEY` | 智谱 GLM |
| `MILVUS_URI` / `MILVUS_USER` / `MILVUS_PASSWORD` | Milvus 连接 |
| `REDIS_HOST` / `REDIS_PORT` / `REDIS_DB` | Redis 上下文存储 |
| `OUTPUT_DIR` | 解析产物目录，默认 `./output` |

## 运行产物

`output/`、`dots_ocr/output/`、`logs/` 都是运行期产物，已在 `.gitignore` 中排除，不会入库。
