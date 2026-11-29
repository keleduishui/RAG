# Stage 3：混合向量索引与检索（DAAT + HNSW）

> 🔴 **P0 必读** — RAG 最核心问题"怎么搜得准"。一(混合检索原理)、三(执行流程)、四(应用层过滤)必须精读；二里面的 BM25 公式和 DAAT 细节可略读。场景题7(权重自适应)是高频面试题。
>
> **对应源码**：[milvus_db/collections_operator.py](https://d:/my_project/Multimodal_RAG/milvus_db/collections_operator.py) ｜ [milvus_db/db_retriever.py](https://d:/my_project/Multimodal_RAG/milvus_db/db_retriever.py) ｜ [graph/tools.py](https://d:/my_project/Multimodal_RAG/graph/tools.py)
> **关键词**：Milvus、DAAT_MAXSCORE、BM25、HNSW、WeightedRanker、混合检索

---

## 一、为什么需要混合索引

### 1.1 稠密检索的盲区

HNSW + 稠密向量擅长语义匹配：

```
Query: "流处理引擎的容错机制"
  → embedding → 找到 "Apache Flink的Checkpoint机制"   ✅
  → embedding → 找到 "Spark Streaming的WAL机制"        ✅ （语义相近）
```

但存在典型失败case：

```
Query: "Flink-3782 Bug修复"
  → embedding → "Flink"、"修复"语义匹配 → 返回大量不相关结果 ❌
  → Flink-3782 是精确的issue编号，稠密语义无法区分
```

### 1.2 稀疏检索的盲区

BM25基于关键词匹配：

```
Query: "流处理引擎的容错机制"
  → 匹配"流处理"、"容错" → 找不到 "Checkpoint机制" ❌
  → 因为"Checkpoint"和"容错"是语义等价但词形不同
```

### 1.3 混合检索 = 取长补短

| 场景 | 稠密向量（HNSW） | 稀疏向量（BM25） |
|------|-----------------|-----------------|
| 技术编号 "Flink-3782" | ✗ 语义不敏感 | ✅ 精确字符串匹配 |
| 同义改写 "容错"→"高可用" | ✅ 语义匹配 | ✗ 词形不同 |
| 长文本描述 "如何处理..." | ✅ 理解整体语义 | ✗ 关键词被稀释 |
| 表格列名 "task_id" | ✗ 未见过该token | ✅ 精确匹配 |

---

## 二、Milvus中的双索引构建

### 2.1 Schema设计（知识库集合 t_doc_collection）

```python
# collections_operator.py
# 稀疏向量字段
schema.add_field(field_name='sparse', datatype=DataType.SPARSE_FLOAT_VECTOR)

# BM25函数：自动将text字段转为稀疏向量
bm25_function = Function(
    name="text_bm25_emb",
    input_field_names=["text"],       # 输入：原始文本
    output_field_names=["sparse"],    # 输出：BM25稀疏向量
    function_type=FunctionType.BM25,
)

# 稠密向量字段
schema.add_field(field_name='dense', datatype=DataType.FLOAT_VECTOR, dim=1024)
```

**关键**：你只需要写入 `text` 和 `dense`，Milvus自动计算 `sparse`。

### 2.2 稀疏索引：DAAT + BM25

```python
index_params.add_index(
    field_name="sparse",
    index_type="SPARSE_INVERTED_INDEX",
    metric_type="BM25",
    params={
        "inverted_index_algo": "DAAT_MAXSCORE",
        "bm25_k1": 1.2,   # 词频饱和度
        "bm25_b": 0.75,    # 文档长度归一化
    },
)
```

**BM25公式理解**：

```
BM25(q, d) = Σ IDF(qi) × [ f(qi,d) × (k1+1) ] / [ f(qi,d) + k1 × (1 - b + b × |d|/avgdl) ]

其中：
- IDF(qi)：词qi的逆文档频率，稀有词权重更高
- f(qi,d)：词qi在文档d中的词频
- |d|/avgdl：文档长度相对于平均长度的比率
- k1：控制词频饱和度（1.2 → 词出现3次和5次差别不大）
- b：控制长度归一化强度（0.75 → 长文档受到明显惩罚）
```

**DAAT_MAXSCORE**：DAAT（Document-At-A-Time）是一种倒排索引扫描策略。MAXSCORE变体在扫描时维护一个分数上界，一旦当前候选分数低于已找到的Top-K最低分就停止扫描（剪枝），极大提升检索速度。

### 2.3 稠密索引：AUTOINDEX（HNSW）

```python
index_params.add_index(
    field_name="dense",
    index_type="AUTOINDEX",    # Milvus自动选最优HNSW参数
    metric_type="IP"           # Inner Product（内积）
)
```

**AUTOINDEX的本质**：Milvus根据数据量、维度自动配置HNSW的 `M`（每层连接数）和 `efConstruction`（构建时搜索宽度），不需要手动调。

---

## 三、混合检索的执行流程

### 3.1 核心代码路径

```python
# milvus_db/db_retriever.py: hybrid_search()
def hybrid_search(self, query_dense_embedding, query_sparse_embedding, ...):
    # 第1步：并行执行两个检索
    dense_req = AnnSearchRequest(
        [query_dense_embedding], "dense", dense_search_params, limit=limit
    )
    sparse_req = AnnSearchRequest(
        [query_sparse_embedding], "sparse", sparse_search_params, limit=limit
    )

    # 第2步：WeightedRanker加权重排
    rerank = WeightedRanker(sparse_weight=1.0, dense_weight=1.0)

    # 第3步：Milvus内部执行hybrid_search
    return self.milvus_client.hybrid_search(
        collection_name=self.collection_name,
        reqs=[sparse_req, dense_req],
        ranker=rerank,
        limit=limit,
    )[0]
```

### 3.2 WeightedRanker的工作原理

每个候选文档的最终分数 = `sparse_weight × BM25归一化分数 + dense_weight × IP归一化分数`。

你当前设置 `(1.0, 1.0)` 表示两种检索等权。调参方向：
- 精确匹配场景多 → 提高 sparse_weight（如 1.5:1.0）
- 模糊语义查询多 → 提高 dense_weight（如 0.8:1.2）

### 3.3 上下文检索的独立过滤

```python
# graph/tools.py: search_context()
filter_expr = f'user == "{user_name}"'   # 只检索当前用户的上下文
dense_req = AnnSearchRequest(..., expr=filter_expr)
sparse_req = AnnSearchRequest(..., expr=filter_expr)
```

上下文集合 `t_context_collection` 存了所有用户的历史对话，检索时必须加用户过滤，否则搜到别人的对话。

---

## 四、应用层过滤：RAGAS评估 + 分数过滤

```python
# graph/tools.py
for hit in res[0]:
    context_pieces.append(hit.get('context_text'))

score = await rag_evaluator.evaluate_context(query, context_pieces)
if score < 1.0:
    context_pieces = []  # 相关性不够，清空结果
```

这是在混合检索之上再加一层语义验证，确保返回的上下文确实和query相关。`score < 1.0` 意味着"不完全相关"，宁可不返回上下文也不返回错误上下文。

---

## 五、核心知识点速查表

| 概念 | 一句话解释 |
|------|-----------|
| BM25 | 经典稀疏检索算法，基于词频和逆文档频率打分 |
| DAAT_MAXSCORE | 倒排索引扫描策略，用分数上界剪枝加速 |
| HNSW | 分层可导航小世界图，高效的稠密向量ANN索引 |
| WeightedRanker | 对稀疏和稠密检索结果进行加权融合排序 |
| IP metric | Inner Product，等价于归一化后的cosine相似度 |
| drop_ratio_search | BM25检索时忽略低重要性词的比例（0.2=忽略20%最低权重词） |

---

## 六、场景题

### 场景题 7：混合检索权重调优

> 上线后分析检索日志发现：
> - 60%的query是精确查询（如 "Flink-3782"、"task_manager_memory"）
> - 40%的query是模糊查询（如 "Flink的容错怎么做的"）
>
> 当前 `sparse_weight=1.0, dense_weight=1.0` 对两类都不是最优。你如何让系统**根据query类型自动选择权重**？设计一个判断逻辑，画出流程图。

---

### 场景题 8：新文档类型索引退化

> 知识库新增了一批纯代码文件（.java .scala），BM25倒排索引在代码上效果很差——`checkpoint` 和 `Checkpointing` 被当作两个不同的term，无法匹配。
>
> 你有哪些方案可以让代码文件的检索质量提升？请至少列出两种，并说明trade-off。

---

### 场景题 9：跨模态检索一致性

> 用户用一段文本query检索到了一个chunk，但该chunk中引用了图片 `flink_arch.png`。当前代码返回的 `images_retrieved` 中确实有这个图片路径，但前端渲染时图片和文本对不上号。
>
> 怎么保证"文本和它关联的图片总是一起返回"？请检查当前代码中 `retriever_node` 的逻辑，找出潜在问题并给出修复方案。

---

## 七、场景题答案

### 答案 7：混合检索权重自适应

**核心思路：用规则引擎对query做分类，不同类别匹配不同权重，而不是一刀切的(1.0, 1.0)。**

分类维度可以包括：
- **技术编号特征**：query中如果包含 `FLINK-3782` 这类issue编号模式，分数+3，强烈偏向稀疏。因为编号的token极少见（OOV），embedding几乎没学过，但倒排索引命中率100%
- **编程标识符特征**：`task_manager.memory.timeout` 这类点号分隔的标识符，稀疏检索精确匹配远好于语义匹配
- **ASCII占比 + 短query**：如果query长度<15字且80%以上是ASCII字符，大概率是配置项/参数名/类名查询，偏稀疏
- **中文占比**：中文自然语言占比>30%，说明是语义型提问，偏稠密

每个规则给一个加减分，总分映射到权重区间：
- score ≥ 2：sparse=1.5, dense=0.5（精确查询）
- score ≤ -1：sparse=0.5, dense=1.5（语义查询）
- 中间：sparse=1.0, dense=1.0（均衡）

这个分类器应该放在hybrid_search调用之前，作为检索前的一个轻量预处理步骤。它不需要任何模型推理——纯规则匹配，延迟<1ms。后续可以升级为基于历史日志训练一个小分类模型（如决策树），但规则版本已经能覆盖80%的case。

---

### 答案 8：代码文件检索退化

**问题本质**：BM25的term匹配粒度是"分词后的token"，而jieba分词器对代码束手无策——`CheckpointingMode`不会被拆分，`checkpoint_interval`中下划线被视为普通字符。导致`checkpoint`这个query term完全匹配不到`CheckpointingMode`这个文档term。

**方案A：入库前预处理拆词。** 在代码文件写入Milvus之前，做词形规范化——CamelCase按大小写边界拆分（`CheckpointingMode`→`Checkpointing Mode`），snake_case下划线替换为空格（`checkpoint_interval`→`checkpoint interval`）。同时保留原始token不做替换，确保精确查询也能命中。这样处理后，query中的`checkpoint`就能通过BM25匹配到拆分后的`Checkpointing`。

**方案B：针对代码文件用不同的分词器。** Milvus支持在collection层面配置analyzer，但不同文件类型需要不同分词策略——可以为代码文件建单独的collection，配置英文分词器（如standard analyzer），不做jieba中文分词。代价是维护多collection增加了检索复杂度。

**方案C（长期）：代码专用embedding。** 用CodeBERT或UniXcoder替换通用的text-embedding-v4，这类模型在代码语义上训练，对`checkpoint`和`Checkpointing`的语义等价理解远好于通用embedding。但需要新建collection（维度变化），且代码embedding对中文自然语言query的兼容性需要评估。

**推荐路线**：先上方案A（改动最小、效果立竿见影），方案B作为特定文件类型的补充，方案C作为中长期优化方向。

---

### 答案 9：跨模态检索一致性

**问题分析**：当前 `retriever_node` 返回的 `images_retrieved` 是所有category为image的hit的图片路径的扁平列表。丢失了"哪个图片属于哪个文本chunk"的关联信息。前端只能把所有图片堆在底部，和文本的对应关系靠猜。

**根本原因**：入库时，图片和它所属的文本是作为两个独立Document存入Milvus的——文本chunk一个record，图片描述一个record。检索时各自独立命中，它们之间的关联仅靠`filename`字段间接关联（都来自同一PDF的同一章节），但返回结构中没有显式表达这个关联。

**修复方向**：

**短期方案（改返回结构）**：在每个doc中增加关联标记。如果命中了一个文本chunk，检查同一filename下是否有image类型的图片记录——有的话在doc上标记`associated_images`。这样前端渲染时，图片跟随对应的文本chunk一起显示。

**长期方案（改入库结构）**：入库时就将文本和图片作为一个整体——用一个图文对记录（text + image_path + dense_embedding），而不是拆成两个独立记录。这样检索命中时，文本和图片天然在一起。代价是embedding模式从"文本单独编码"变为"图文联合编码"，向量空间会变化，需要重新入库。

**生成阶段配合**：无论用哪种方案，在third_chatbot的system prompt中指导LLM在引用图片时用标准格式（如Markdown的`![描述](图片路径)`），这样前端渲染Markdown时图片自然出现在上下文中的正确位置，而不是堆在底部。

---
