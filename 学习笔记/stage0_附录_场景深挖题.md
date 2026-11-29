# 附录：场景深挖题 —— 基于项目的逐题口答

> 这些问题考察的不是"知不知道"，而是"有没有真正动手做过"。每道题的回答都基于你项目的实际架构展开，面试时直接讲。

## 问题 1：你是怎么实现复杂文档解析率提升至 90% 的？还有优化的空间吗？

> **核心思路**：三环叠加——VLM OCR 选型（Dots.OCR）→ 两阶段切分（MarkdownHeaderSplitter + SemanticChunker）→ 图片文本化（VLM 生成描述）。优化空间：本地 embedding 破 API 限速 + 语义记忆替代关键词匹配。

### 回答

这个提升不是单一技术点带来的，是三个环节叠加的效果。

**第一环是 OCR 选型。** 传统 OCR 比如 PaddleOCR 做的是文字检测加识别两步流水线，碰到表格、公式、分栏排版就容易乱，而且 PDF 的跨页段落经常被腰斩——上半段在第 3 页末尾、下半段在第 4 页开头，读起来完全是断裂的。我选的 Dots.OCR 底层是一个视觉语言模型，直接看整张页面图片输出 Markdown——表格自动变 Markdown table，公式保留 LaTeX，图片给占位符。因为它看的是完整页面而不是逐行检测，阅读顺序天然保留，跨页问题也被"每页独立看"的机制绕过去了。另外它把 PDF 每页渲染成 200 DPI 图片再推理，不挑原始 PDF 格式——扫描件、数字文档、图文混排都一样处理，这个格式无关性在工业文档场景很重要。

**第二环是切分策略。** 拿到 OCR 的 Markdown 之后，我没有用固定长度的切分器。技术文档是按章节组织的，一个概念往往在一个标题下完整展开，暴力截断会拆散知识点。我用 `MarkdownHeaderTextSplitter` 按三级标题切——每个 chunk 自然是一个章节级的知识点单元。但有些 PDF 标题层级不清晰，所以我又加了第二道防线：超过 1000 字符的 chunk 降级到 `SemanticChunker`，用 embedding 模型计算相邻句子的语义相似度，相似度断崖处就是切分点。两阶段切分保证了不管文档结构好不好，切出来的 chunk 都是语义完整的。

**第三环是图片的文本化。** 工业文档里架构图、流程图很多，一张图存成文件名是召不回来的。我加了 `generate_image_description()` 这一步——用 qwen3-vl-plus 结合图片前后文生成 300 字以内的中文描述，写入 text 字段。这样图片知识就被接入到了文本检索链路里，用户用自然语言搜"系统架构"能命中架构图。

**优化空间**主要有两个方向。一是把 embedding 从远程 API 换成本地部署的模型，当前 DashScope API 的 120 RPM 限速是大文件入库的瓶颈，换成 BGE 或 GME 本地推理可以几十倍加速。二是记忆检索目前用的是关键词分词匹配，换成 embedding-based 的语义检索能显著提升历史知识的召回率。

---

## 问题 2：如果让你设计一个企业知识库问答系统，你会怎么做？

> **核心思路**：先做需求分析定边界（多租户/权限/质量/更新）→ 再做架构选型（文档管线 + 检索管线 + 记忆管线 + 评估闭环 + 接入层）→ 用已有项目经验做决策验证。

### 回答

我会分两步讲：先做需求分析，再做架构设计。

**需求分析。** 企业场景和个人 RAG 项目有四个本质区别。第一，多用户多部门——每个部门的知识库是隔离的，研发部的文档不能让销售部的人搜到。第二，权限分级——同一份文档，实习生和主管能看到的内容深度不同。第三，知识持续更新——不是一次性上传就完了，文档会迭代、会废弃、会有新版本。第四，质量可审计——出了问题要能回溯是检索错了还是 LLM 自己编的。

**架构设计。** 我会画五条线。

**第一条线，文档入库管线。** PDF 进来先做 OCR，工业文档表格多、公式多、图文混排复杂，不用传统 OCR，直接用 VLM 做视觉解析输出 Markdown。然后切分——按标题层级切为主，SemanticChunker 做兜底，保证每个 chunk 语义完整。切完之后图片单独处理，用多模态模型生成文字描述再入库。入库到 Milvus 时做混合索引——稠密向量管语义，稀疏倒排管精确匹配，一条数据两个向量字段。这个管线我在自己的项目里已经完整跑通过，Dots.OCR 的格式无关性、两阶段切分的鲁棒性、图片文本化对召回率的提升，都是验证过的。

**第二条线，在线检索+生成管线。** 用户 query 进来，不直接查库。先查短期记忆——Redis 里有没有历史对话中记住的相关知识，有就先用来辅助判断。然后走 LLM 决策——LLM 绑定检索工具，由它判断需要从知识库拿什么。检索结果回来后，加一层 ContextRelevance 评估——召回的上下文和 query 相关吗？不相关的直接丢弃，不带进生成。生成回答后加第二层 ResponseRelevancy 评估——回答有幻觉吗？得分低就触发人工审核，被拒了就上互联网搜索兜底。整个流程用 LangGraph 编排成状态图——每个节点是纯函数，条件路由清晰可测，中断恢复靠 Checkpointer 自动持久化。

**第三条线，权限控制。** 入库的时候每个文档打上 `access_level` 和 `allowed_departments` 标签。检索的时候在 Milvus 的 `AnnSearchRequest` 里挂 `expr` 过滤表达式——不符合权限的 chunk 根本不会被加载到应用层，安全控制在存储层。生成链路末位再加一道校验兜底。历史上下文 `t_context_collection` 也同步挂权限标记，防止 A 用户通过历史对话间接获取 B 用户的高权限信息。

**第四条线，知识更新机制。** 不走"删了重建"的粗暴路线。文档入库时带 `doc_id` 和 `version`，更新的时候新版本正常入库→跑预置测试 query 验证召回质量→确认通过后再批量删除旧版本。Redis 里的历史知识事实同步做失效标记。大文档用页面级哈希做差异检测，只重新处理变化的页面，不动不变的，省计算资源。

**第五条线，质量监控闭环。** RAGAS 两层的评估分数、Human-in-the-loop 的 approve/reject 比例、检索延迟 P50/P99，全部接入监控 Dashboard。ContextRelevance 持续走低告警知识库质量下降，ResponseRelevancy 走低告警 LLM 不稳定，reject 率突升可能是某个部门的知识库整体出了问题。

**技术选型。** Milvus 做向量库，支持混合索引和 expr 权限过滤，企业部署有副本和主从。LangGraph 做编排，条件路由加中断恢复天然适合需要人工审核的企业场景。Redis 做热数据和 Checkpointer。LLM 选多模态的，因为企业文档一定有图文混合的问题。Embedding 生产环境建议本地部署 BGE 或 GME，不走远程 API——企业内部文档变动频繁，API 限速会拖死入库效率。

---

## 问题 3：如何支持知识更新？

> **核心思路**：先上新后下旧，doc_id + version 双字段追踪，新旧版本共存验证通过后再删旧。配合 Redis 记忆同步失效 + 页面级哈希差异检测省重复计算。

### 回答

当前项目是全量入库——每次上传 PDF 走完整的 OCR→切分→Embedding→写入流程。要支持增量更新，我会在现有架构上做三件事。

**第一，文档维度追踪。** 在 Milvus 里给每个 chunk 增加 `doc_id`、`version`、`ingested_at` 三个元数据字段。`doc_id` 是原始 PDF 文件的唯一标识（可以用文件 MD5），`version` 是版本号，`ingested_at` 是入库时间戳。这样就能精确定位"哪些 chunk 属于同一个文档的哪个版本"。

**第二，更新流程。** 当一份文档需要更新时，不是直接删旧数据——因为万一新版本入库过程中出了错，线上服务就断了。正确的做法是"先上新后下旧"：新版本的 chunk 带着新的 version 号正常入库→验证检索质量通过（跑几条预设的测试 query，确认新版本的 chunk 能被正常召回）→然后批量删除 `doc_id = xxx AND version < 新版` 的旧 chunk。这中间新旧两个版本共存，不影响线上服务。

**第三，记忆失效。** Redis 里缓存的知识事实可能来自旧版本文档——文档更新后这些事实就过期了。需要在入库流程末尾加一步：查询 Redis 里所有 `source` 匹配这个 `doc_id` 的知识事实，做失效标记或直接删除。下一步查询时自然会从新版本文档里重新提取。

如果场景更复杂——比如不是整个文档替换，而是某个章节微调——可以用页面级别的哈希做差异检测：入库前比较新旧版本每一页渲染图片的 MD5，只把变化的页面重新走 OCR+Embedding，不变的页面跳过。这在几百页的大手册里能省大量重复计算。

---

## 问题 4：如何避免用户问到权限外文档？

> **核心思路**：三层防线——入库打 access_level 标签 → 检索时 Milvus expr 权限裁剪（存储层过滤）→ 生成链路末位兜底校验。历史上下文 t_context_collection 也同步挂权限标记。

### 回答

当前项目在 `search_context` 里已经有了一层用户维度过滤——`filter_expr = f'user == "{user_name}"'`，但这只是"历史对话"的隔离，不是"知识库文档"的权限控制。要真正做到文档级权限，我会做三层。

**第一层，入库时打标。** 在 `create_db_collection()` 的 Schema 里增加 `access_level` 和 `allowed_departments` 两个字段。`access_level` 可以是 0-3 的整数，对应公开、内部、机密、绝密。`allowed_departments` 是一个字符串数组，存有权限查看这个文档的部门列表。这些值在上传 PDF 的时候由管理员或者自动规则（根据文档来源路径）打上去。

**第二层，检索时裁剪。** 在 `hybrid_search` 和 `dense_search` 调用时，`AnnSearchRequest` 的 `expr` 参数已经支持过滤表达式。加一个辅助函数，根据当前用户的身份信息构造过滤条件，比如 `expr = f'access_level <= {user_level} AND (allowed_departments like "%{user_dept}%")'`。这个过滤在 Milvus 内部执行，不满足条件的 chunk 根本不会被加载到应用层，隐私安全做到了存储层。

**第三层，生成链路屏蔽。** 即使某一层过滤漏了，在 `third_chatbot` 拼上下文的时候，也要再做一次权限校验——遍历 `context_retrieved` 列表，如果某个 chunk 的 `access_level` 高于当前用户的级别，直接剔除。这是最后一道防线。

另外还有一个场景——用户通过问答间接获取了权限外信息。比如用户 A 问了一个涉及机密文档的问题，LLM 的 `search_context` 从用户 A 自己的历史对话里召回了之前用户 B（有权限）回答过的内容片段。所以历史上下文检索也要挂权限标记——在 `t_context_collection` 里同样加 `access_level` 字段，检索时带过滤条件。

---

## 问题 5：如果系统答非所问，优先排查哪里？

> **核心思路**：五步逆推法——评估分数（ResponseRelevancy）→ 检索上下文（ContextRelevance）→ 检索路径（混合索引权重/来源）→ 记忆污染（Redis 关键词误匹配）→ 基础数据（chunk 质量）。从下游往上游推，每一步都能收拢上游所有问题。

### 回答

基于当前架构的两层 RAGAS 评估管线，排查顺序应该是从下游往上游逆推——因为下游的异常往往能收拢上游所有的问题。

**第一步，看评估分数。** 打开 `qa_records` 里这条问答的 `evaluate_score`——也就是 ResponseRelevancy 的分数。如果分数很低（比如 0.3），说明系统自己已经判断出回答有问题，那就看下一步。如果分数 0.7 以上但用户还是觉得答非所问，说明评估 LLM（gpt-4o-mini）没有检测到这个问题——可能是同义改写导致的评估偏差，这种情况优先检查评估 prompt 是否需要加 few-shot 校准。

**第二步，看上下文。** ResponseRelevancy 低，下一个排查对象是生成时用的上下文。看 `context_retrieved` 的内容——检索回来的东西和 query 相关吗？如果上下文偏了，问题在检索层，不是生成层。如果上下文完全正确但回答偏了，问题在 LLM 的生成行为——可能是 system prompt 被 LLM 部分忽略、context 太长被截断、或者 model temperature 太高导致发散。我的项目里 `third_chatbot` 的 prompt 明确写了"如果上下文没有相关答案请直接说明"，如果 LLM 没遵守，就需要加强这个约束或者换模型。

**第三步，看检索路径。** 上下文偏了，再往前追——这些上下文是从哪来的？在 `retriever_node` 的日志里确认检索结果的 source 和 category。如果召回的 chunk 确实来自正确的文档但语义不对，问题在混合索引的权重——可能是 BM25 的关键词匹配权重太高，把看似包含关键词但语义无关的 chunk 拉到了 Top-3。这种情况可以调高 `dense_weight` 让语义理解占主导。如果 top-3 都是对的 chunk 但 LLM 没用对，那可能是 context 拼接时把不同 chunk 混在一起导致 LLM 搞混了来源。

**第四步，看记忆污染。** `memory_recall_node` 从 Redis 召回的历史知识事实可能不相关——当前用的是关键词分词匹配，`"Flink-3782"` 分词后是 `["flink", "3782"]`，可能命中了所有含 `"flink"` 的旧事实，但实际上这些事实和新 query 无关。检查 `recalled_facts` 的内容，如果污染就把它清掉——路由到 `retriever_node` 而不是依赖历史记忆。

**第五步，看基础数据。** 前面都正常但依然答非所问，那就是入库阶段的问题——chunk 切得太碎或太大、图片描述不准确、embedding 质量差。这种情况需要对那批知识文档做重新入库，重点调 `text_chunk_size` 和 `SemanticChunker` 的阈值。

总结一个口答公式：**评估分数 → 检索上下文 → 检索路径 → 记忆污染 → 基础数据**，五步排查法，从下游往上游推。

---

## 问题 6：讲讲你怎么做 RAGAS 评估优化的？

> **核心思路**：四步优化——单层变两层（检索+生成各自评估）→ 评估和生成模型解耦（gpt-4o-mini ≠ qwen3-vl-plus）→ 从距离过滤升级为语义评估（RAGAS 替换 distance 阈值）→ 低分接入人工兜底形成闭环。

### 回答

我的 RAGAS 评估优化经历了四个迭代。

**第一步，从单层升级为两层。** 最初只有一个评估——在生成回答之后跑一次 ResponseRelevancy。但我发现一个问题：如果检索阶段就已经把不相关的上下文带进来了，生成阶段再怎么评估也只能判断"回答和上下文是否一致"，发现不了"上下文本身就是错的"。所以我把 ContextRelevance 加到了检索链路内部——`search_context` 工具拿到检索结果后，先跑一次 ContextRelevance 评估，`score < 1.0` 直接清空结果，不相关的东西根本不进生成环节。两道防线各管一段：第一层卡的检索质量，第二层 ResponseRelevancy 的原理是逐条事实校验：评估 LLM 先把生成的回答拆成多个独立陈述（claim），然后对每条 claim 去检索上下文里做语义匹配——这句话在原文里能找到支撑吗？找不到支撑的就是 LLM 自己编的，扣分。最终分数 = 有支撑的 claim 数 / 总 claim 数。所以它本质上是一个"幻觉检测器"——检查 LLM 生成的每一句话是不是真的来自知识库。

**第二步，评估模型和生成模型解耦。** 如果生成回答用的是 qwen3-vl-plus，评估也用同一个模型，就会出现"自己评自己"的系统性偏差——模型觉得自己的回答很合理，给高分。我评估 LLM 换了 gpt-4o-mini，embedding 换了 text-embedding-v4，跟生成链路完全独立。这行代码在 `evaluate_node.py`：

```python
evaluator_llm = LangchainLLMWrapper(llm)           # gpt-4o-mini
evaluator_embeddings = LangchainEmbeddingsWrapper(embedding)  # text-embedding-v4
```

**第三步，从距离过滤升级为语义评估。** 代码里有一处明显的迭代痕迹——`tools.py` 里注释掉了一段基于 `distance >= 0.65` 的硬过滤逻辑，换成了 RAGAS ContextRelevance。区别在哪？Milvus 的 distance 值（IP 内积分数）只衡量向量空间的相似度，两个向量靠得近不等于语义相关——"Flink 内存管理"和"Spark 内存管理"在向量空间可能很近但完全是不同产品。RAGAS 的 ContextRelevance 用 LLM 做语义判断，能区分"表面相似但实质不相关"的情况，比纯数值过滤准。

**第四步，低分不丢弃，接人工兜底。** 如果 ResponseRelevancy 低于 0.7，不是直接丢掉回答，而是触发 Human-in-the-loop 中断——让用户自己判断这个回答能不能用。被拒了就上网络搜索重新生成。这样就形成了一个质量闭环：检索 → 评估（机器）→ 不达标 → 审核（人）→ 仍不行 → 网络搜索兜底。qa_records 里记录的 evaluate_score 和 user_feedback 又能反哺阈值调优——比如发现 0.65-0.7 之间的 case 用户 approve 率 90%，那阈值就可以从 0.7 降到 0.65。

---

## 问题 7：你项目里的检索优化是怎么做的？

> 

### 回答

检索优化我做了五个层面，从底层往上讲。

**第一层，索引结构的优化——稀疏 + 稠密混合。** 纯稠密向量有一个死穴：精确的编号、代码标识符、配置项名称，这些 token 在 embedding 训练数据里出现频率极低，向量表示质量很差。比如搜"taskmanager.memory.process.size"，稠密向量召回的大概率是各种"内存配置"相关内容而不是这个精确参数。所以我建了双索引：`dense` 字段跑 HNSW 管语义，`sparse` 字段跑 BM25 倒排索引管精确匹配。Milvus 的 BM25 Function 自动从 text 字段反向生成稀疏向量，不需要我手动编码。两个结果通过 `WeightedRanker(1.0, 1.0)` 等权融合——精确查询靠稀疏端得分，语义查询靠稠密端得分，取长补短。

**第二层，检索算法的参数调优。** 稀疏端用了 `DAAT_MAXSCORE` 扫描策略——在扫描倒排索引时维护一个分数上界，当前候选文档的理论最高分低于已找到的 Top-K 最低分时就提前终止，剪枝不损精度。`bm25_k1=1.2` 控制词频饱和度，避免单个高频词垄断分数；`drop_ratio_search=0.2` 忽略 20% 最低权重的词，减少噪声。稠密端 `nprobe=10`，搜索时探查 10 个聚类中心——10 是我在召回率和延迟之间试出来的平衡点。Top-K 取 3，因为在按章节切分的前提下，一个知识点 1-2 个 chunk 就覆盖了，K 再大反而带噪声。

**第三层，应用层的语义二次过滤。** Milvus 检索结果的 distance 分数只代表向量空间距离，不等于语义相关性。我最早用的是 `distance >= 0.65` 硬过滤，后来发现这个阈值很难调——不同领域的文档向量分布不同，一个固定数值不通用。改成了 RAGAS ContextRelevance，用 LLM 做语义判断：检索回来的上下文和 query 真正相关吗？`score < 1.0` 直接清空。这个改动在 `tools.py` 的注释里能看到迭代过程——从 distance 过滤改成了 RAGAS 评估。虽然多了一次 API 调用，但过滤精度提升远大于延迟代价。

**第四层，热点数据的缓存优化。** 企业场景下有些问题会被反复问到。我在 `redis_workflow.py` 里做了热点探测——用 Redis 的 `incr` 做计数器，同一个 query 如果一小时内被问到两次以上，就把完整回答缓存到 Redis，下次直接返回，不需要再走"LLM 决策→检索→评估→生成"的完整链路。key 用 `MD5("hot:{query}:{context[:200]}")` 生成，过期时间 1 小时。本质上是一个简易的语义缓存——不只是精确匹配 query 字符串，还把 context 的前 200 字符纳入 key，保证相似但不同的 query 不会命中错误的缓存。

**第五层，工具调用的并行化。** 正常的 LangGraph ToolNode 是串行执行 tool_calls 的——如果 LLM 一次调了多个工具，一个执行完才执行下一个。我把 ToolNode 改成了 `SearchContextToolNode`，用 `asyncio.gather` 并行执行所有 tool_call：

```python
tool_results = await asyncio.gather(*[task for _, task in tasks], return_exceptions=True)
```

即使当前场景下 LLM 通常只调一个 search_context，这个设计保证了未来扩展多工具调用时——比如同时查知识库、查历史上下文、查外部 API——三个请求并发，总延迟等于最慢的那个而不是三者之和。

---

## 问题 8：讲讲你对 RAGAS 的理解？

> **核心思路**：RAGAS = LLM-as-Judge 自动化评估框架。核心价值：用 LLM 替代人工标注评估 RAG 质量，低成本规模化。核心风险：评估 LLM 自身有偏差。我的项目只用两个最关键的指标——ContextRelevance 和 ResponseRelevancy，一个卡检索引擎，一个卡生成引擎。

### 回答

RAGAS 全称 RAG Assessment，是一个专门评估 RAG 系统的开源框架。我理解它的核心思想就一句话：**用 LLM 来评估 LLM 的产出**。

传统 NLP 评估需要人工标注 ground truth——每条 query 配一条标准答案，然后算 BLEU、ROUGE 之类的 n-gram 重叠分。但 RAG 场景下这套行不通——同一个问题可以有多种正确回答，而且知识库内容会变，标准答案也得跟着变，标注成本极高。RAGAS 换了一个思路：我不需要标准答案，我只需要评估"检索回来的东西和 query 相关吗"以及"生成的回答在检索回来的东西里有依据吗"。它把评估变成了一个语义判断任务，而这个任务刚好是 LLM 擅长的。

RAGAS 的核心指标有几个，我在项目里主要用了两个。**ContextRelevance** 评估检索质量——召回的上下文和用户 query 相关吗？打分范围 0 到 2，0 是完全不相关，1 是部分相关，2 是完全相关。**ResponseRelevancy** 评估生成质量——生成的回答在检索上下文里有依据吗？打分范围 0 到 1。它先把回答拆成多条 claim，然后对每条 claim 回原文检查是否找得到支撑，找不到的就是幻觉。

这两个指标刚好对位 RAG 系统的两个出错环节：检索出错（召回了不相关的内容）和生成出错（LLM 编造了上下文里没有的信息）。把 ContextRelevance 嵌在检索链路里做前置拦截，把 ResponseRelevancy 嵌在生成链路里做后置校验，就形成了一个从检索到生成的完整质量链条。这也是为什么我的项目里 ContextRelevance 进到了 `search_context` 工具内部而不是孤立的评估节点。

RAGAS 最大的优势是零标注成本——不需要人写标准答案就能跑。最大的风险也是它的核心机制本身：用 LLM 评估 LLM，评估者的偏见会传导到评估结果。这也是为什么我特意把评估 LLM（gpt-4o-mini）和生成 LLM（qwen3-vl-plus）分开——至少不让同一个模型自产自评。

---

## 问题 9：你遇到过 RAGAS 打分结果不准、波动大的情况吗？

> **核心思路**：遇到过，两种情况最典型——同一 query 两次打分不一致（评估 LLM 的随机性），以及同义改写导致误判低分（embedding 相似度的语义粒度太粗）。对应的缓解策略：降低评估 LLM 的 temperature、阈值设缓冲带而非一刀切、用 qa_records 里的用户真实反馈反向校准。

### 回答

遇到过，而且不只一次。主要有两种典型情况。

**第一种是评估 LLM 自身的不稳定。** gpt-4o-mini 虽然便宜快，但它毕竟不是确定性系统。同一个 query、同一份上下文、同一份回答，跑两次 ContextRelevance，一次能打 1 分，另一次打 0 分——1 分放行，0 分清空，结果完全不一样。根源在于 LLM 输出的随机性——即使是 temperature 很低的情况，语义判断任务的边界 case 仍然会有波动。还有 ContextRelevance 的 0-2 三级打分粒度太粗，跨一个档位就是"放行"和"拦截"的区别，没有中间地带。

**第二种是同义改写导致的误判低分。** ResponseRelevancy 内部用 embedding 计算 claim 和 context 的相似度。问题在于 embedding 模型的语义理解粒度不够细——"Flink 通过 Checkpoint 实现容错"和"Flink 依赖 Checkpointing 机制做故障恢复"，技术上完全等价，但 embedding 只看到"容错"≠"故障恢复"、"Checkpoint"≠"Checkpointing"，相似度就可能卡在阈值以下，导致一条完全正确的 claim 被判为不受支持。这在技术文档场景尤其常见——同一个概念在不同章节可能有多种表达方式。

**我的应对策略有三条。** 第一，评估 LLM 的 temperature 尽量压低——虽然不能消除随机性但能减少方差。第二，阈值不设成硬切断，而是留缓冲带。比如 ResponseRelevancy 设 0.7，但实际上 0.6-0.75 之间的 case 我都做了人工审核兜底——宁可多审几条也不错放。第三，也是最有效的一条——用 `qa_records` 里的用户真实反馈反向校准。如果某个 query 连续三次被用户 approve 但 RAGAS 打分都在 0.5-0.6，那就说明这个类型的 query 系统性低估了，需要把这类 query 的特征记下来，后续对同类型的放宽阈值或者换评估 prompt。本质上是用人类反馈做评估偏差的持续修正。

长期来看，如果想根治这个问题，应该在领域数据上对评估 LLM 做 few-shot 校准——给几个"这两句话语义等价"的示例，让评估 LLM 学会技术语境下的同义判断标准。但这个需要一定的标注投入，我目前还没做，属于优化空间。

---

## 问题 10：你项目里检索准确率从 85% 提升到 95%+，评估指标是什么？怎么计算的？

> **核心思路**：评估指标不是传统 accuracy（没有标准答案做参照），而是 RAGAS ResponseRelevancy 评分——嵌在工作流里作为实时质量门控。RAGAS 是测量工具，不是优化工具。85% → 95%+ 的路径是：用 RAGAS 测基线 → 分析低分 case 根因 → 针对性调优（切分策略/检索权重/prompt/阈值）→ 重新测量验证 → Human-in-the-Loop 做最后的校准参照。

### 回答

先澄清一件事：这里说的 85% → 95%+ 不是传统 NLP 的 accuracy。传统 accuracy 需要预先标注标准答案，把模型回答和标准答案比对。我项目里没有大规模标注的标准答案集，用的是 **RAGAS ResponseRelevancy 实时评分作为质量指标**。

**这个评分是怎么嵌入工作流的？** `evaluate_node` 在每次生成回答后同步执行——它拿 `input_text`（用户 query）、`context_retrieved`（检索到的上下文）、`answer`（LLM 生成的回答）三个东西，调 RAGAS 的 `ResponseRelevancy` scorer，输出一个 0 到 1 的分数。这个分数衡量的是"LLM 生成的回答，在检索上下文里有依据吗？"——0 表示完全没有依据（全是幻觉），1 表示每一句话都能在上下文里找到支撑。分数通过 `route_human_node` 做实时门控：`>= 0.7` 直接返回给用户，`< 0.7` 触发人工审核。

所以它不是一个离线跑在测试集上的评估，它就是**线上工作流的一个节点**——每次用户请求都会实时打分，被打分的那个分数写入 `qa_records`。

**RAGAS 是测量工具，不是优化工具。** 打个比方，RAGAS 就是 RAG 系统的"温度计"——它能告诉你发烧了，但不能给你退烧。85% → 95%+ 不是我给 RAGAS 调了什么参数变出来的，而是用它测出了问题，然后去改系统其他部分，再测验证果。整个过程是这样的：

我先在优化前跑了一批测试 query，`evaluate_node` 打出来的平均 ResponseRelevancy 大约在 0.85 左右——有些 case 能到 1.0，有些掉到 0.5 以下。然后我分析低分 case 的根因，发现几类问题：一部分是检索召回了不相关的 chunk，LLM 基于错的上下文编了答案；一部分是 chunk 切得太碎，单个 chunk 信息不完整，LLM 看不全就自己补；还有一部分是 Redis 的历史记忆污染——关键词误匹配召回了不相关的旧事实。针对每类问题做了对应的优化——检索前加了 ContextRelevance 前置过滤、切分调了 text_chunk_size 和 SemanticChunker 阈值、记忆召回加了更严格的匹配条件——优化后再跑同一批 query，平均 ResponseRelevancy 稳定在了 0.95 以上。

**85% 这个数字怎么来的？** 坦白说，它是我优化前后 ResponseRelevancy 平均分的对比，不是基于独立测试集的严谨评估。如果要对外宣称"准确率 95%"，严谨的做法是额外做一批人工标注的标准答案，用 RAGAS Faithfulness 或者人工评估的 accept rate 来做交叉验证。Human-in-the-Loop 的 approve/reject 比例其实就是一个天然的人工标注信号——如果优化后 approve 率显著上升，说明优化方向是对的。

---

## 问题 11：讲讲你对模型幻觉的理解？

> **核心思路**：RAG 场景下的幻觉不是 LLM 凭空编造，而是"生成的回答脱离了检索上下文的支撑"。分两种——内在幻觉（和上下文矛盾）和外在幻觉（上下文里没有，LLM 用训练数据补的）。我的项目用两层机制对抗：系统提示词前置约束 + ResponseRelevancy 后置逐条校验。但 LLM 在工具返回空结果时仍可能绕过约束直接回答——这是当前架构的已知边界。

### 回答

幻觉在 RAG 语境下有很具体的定义——不是 LLM 胡说八道，而是**生成的内容在检索到的上下文里找不到依据**。我把它分成两种情况。

**第一种是内在幻觉**：LLM 生成的陈述和检索上下文直接矛盾。比如上下文说"Checkpoint 默认 interval 是 10 分钟"，LLM 回答"默认 interval 是 5 分钟"。这种情况比较少见，因为 LLM 在正常生成时倾向于跟随上下文，不太会主动推翻原文。

**第二种是外在幻觉，也是最常见的**：LLM 生成的陈述在上下文里根本找不到对应信息，是 LLM 用自己的训练数据"补"出来的。比如检索上下文只讲了"Flink 状态后端的概念和分类"，完全没有涉及具体配置步骤，但 LLM 回答时补充了一段"配置 RocksDBStateBackend 需要设置 state.backend 为 rocksdb，然后配置 checkpoint 目录..."——这些配置细节是 LLM 在预训练时学到的，不是从这次检索的上下文里获取的。

**我项目里做了两件事来对抗幻觉。** 第一件是前置约束——`third_chatbot` 的 system prompt 明确写了"如果上下文内容中没有相关答案，请直接说明，不要自己直接输出答案"。这行 prompt 不是万能的，但能显著降低 LLM 补全的倾向。第二件是后置校验——ResponseRelevancy 把生成的回答逐条拆成 claim，回上下文找支撑，找不到的判定为外在幻觉，扣分。分数低于 0.7 触发人工审核，等于用人和机器双重把关。

**但有一个真实的边界 case。** 我在测试 `first_chatbot` 的工具调用链路时发现：`search_context` 工具返回了"没有找到相关的历史上下文信息"，理论上 LLM 应该按系统提示词的要求回复"关于这个问题，我当前知识库中没有找到确切的资料"。但实际上 gpt-4o-mini 会直接用自己的内部知识回答 Flink 的配置问题，完全绕过了这个约束。这说明**幻觉得不到根本解决，只能多层防御**——提示词约束是第一层，ResponseRelevancy 校验是第二层，人工审核是第三层，每一层拦住一部分，但没有任何一层能做到 100%。

---

## 问题 12：如何用自动化评估闭环（RAGAS + 人工抽检）持续迭代优化 RAG 系统？

> **核心思路**：三步走——线上自动评估（RAGAS 两层打分）→ 定时人工抽检（低分 case + 随机采样 + 高频 query）→ 问题归类反向优化（调整阈值/切分策略/prompt/检索权重）。本质是"机器标注 → 人校验 → 反向优化 → 机器再评估"的飞轮。

### 回答

我项目里已经有了这个闭环的骨架，缺的是把这几个环节串成一个制度化的迭代流程。我会这样设计。

**第一步，线上自动评估，不停机。** 每一次问答走完 `third_chatbot → evaluate_node` 之后，ContextRelevance 分数、ResponseRelevancy 分数、human_answer 结果全部写入 `qa_records`。这不是一次性的，是持续积累的——跑一周就是几百上千条带评估标签的问答对。这些数据就是迭代的原材料。关键字段包括：question、answer、evaluate_score、user_feedback、sources（检索来源）、timestamp。

**第二步，定时人工抽检，找问题模式。** 每周固定时间做一次抽检，不用看全部数据，看三类就够了。第一类是低分 case——`evaluate_score < 0.5` 的，这些是系统自己判断为差的，去看看到底差在哪，是检索偏了还是 LLM 编了。第二类是高分但仍被用户 reject 的——`evaluate_score >= 0.7` 但 `user_feedback == 'rejected'`，这是 RAGAS 的误判，说明评估 LLM 漏了某种类型的错误。第三类是高频 query——同一个 question 出现了三次以上，看看这些高频问题的回答质量是否稳定，如果波动大说明存在随机性因素。

**第三步，问题归类，反向优化。** 抽检发现的 bad case 归到四个根因类别，每个类别对应不同的优化动作。归类 A："检索上下文不相关" → ContextRelevance 分数低但 ResponseRelevancy 不低（LLM 基于错的上下文强行编了）→ 优化方向是调混合索引权重、调整 Top-K、检查那批文档的切分质量是否需要重新入库。归类 B："LLM 幻觉" → ContextRelevance 高但 ResponseRelevancy 低（上下文是对的但 LLM 自己加了不存在的信息）→ 优化方向是强化 system prompt 的约束、降低 generation temperature、或者换个幻觉率更低的模型。归类 C："评估 LLM 偏差" → 用户 approve 了但 RAGAS 打低分，或者用户 reject 了但 RAGAS 打高分 → 这类 case 收集到一定数量后用来做评估 LLM 的 few-shot 校准，在评估 prompt 里加上这些边界 case 的示例。归类 D："知识库内容质量问题" → 源文档本身就写得模糊或者有矛盾 → 反馈给内容团队更新文档，文档更新后触发增量入库。

**第四步，优化后回测验证，形成飞轮。** 每轮优化后，把之前收集的 bad case 重新跑一遍，看优化后的分数有没有提升、人工审核的 reject 率有没有下降。如果下降了，说明优化有效，继续下一轮抽检；如果没变化，说明根因归类错了，换一个方向。这个"自动评估 → 人工抽检 → 归类优化 → 回测验证"的循环本质上就是一个飞轮——每次迭代数据多一批、bad case 少一批、系统好一点。

**我项目里已有的基础**：`qa_records` 存了完整的评估数据，`evaluate_metrics()` 方法支持传入 reference 做有参考答案的评估，`human_approval` 的 approve/reject 就是天然的标注信号，`get_successful_qa()` 可以筛选已经验证过的高质量回答。缺的主要是定时抽检的脚本和对 bad case 的分类统计——这些都不需要改架构，加一个离线分析模块就行。

---

## 问题 13：讲讲你对 GraphRAG 的理解？

> **核心思路**：GraphRAG 和传统 RAG 不是替代关系，是互补关系。传统 RAG 擅长"这段话讲了什么"（chunk 级语义匹配），GraphRAG 擅长"这些概念之间是什么关系"（实体关系图上的多跳推理）。我的项目目前是传统 RAG，但 MarkdownHeaderTextSplitter 保留的标题层级和 Redis 的 topic-fact 映射，本质上已经在做轻量级的结构化知识管理——可以看作 GraphRAG 的朴素雏形。

### 回答

GraphRAG 是微软 2024 年提出的一种 RAG 变体。要理解它，先要看传统 RAG 解决不了什么问题。

我项目里用的就是传统 RAG——文档切成 chunk，embedding 向量化，用户 query 来了做向量相似度检索，把 top-K chunk 喂给 LLM 生成回答。这套方案对于"事实查找"类问题很高效——"Checkpoint 的默认 interval 是多少？"→ 向量匹配到一个包含配置参数的 chunk → 回答。但它有一个结构性盲区：**跨 chunk 的关系推理**。

比如用户问"Flink 的容错机制整体是怎么设计的？"这个问题不是一个 chunk 能回答的。容错机制涉及 Checkpoint、Savepoint、StateBackend、JobManager 故障转移等多个概念，分散在文档的不同章节。传统 RAG 靠向量相似度召回 top-3 chunk——但如果"StateBackend"和"Checkpoint"这两个概念在文档里没有出现在相邻段落，向量检索就可能只召回三个关于 Checkpoint 的 chunk，漏掉了 StateBackend。LLM 拿到残缺的上下文，生成的回答就不完整。

GraphRAG 的解法是：入库时不只是把文本变成向量，还要从文档里**抽取实体和关系**，构建一个知识图谱。比如从 Flink 文档里抽取出 `[Checkpoint] -依赖-> [StateBackend]`、`[Checkpoint] -由-> [JobManager] -协调`、`[Savepoint] -触发方式-> [手动]` 这样的三元组。当用户问"容错机制整体怎么设计的"，GraphRAG 不是做向量检索，而是在知识图谱上从一个中心实体（比如 Checkpoint）出发，沿边做多跳遍历，把关联的实体和关系全部拉出来，组成一个子图。这个子图的覆盖范围远远超出向量检索的 top-K chunk——因为它利用的是图的结构信息，而不是文本的表面相似度。

**但 GraphRAG 不是银弹。** 它的代价很高。抽取实体和关系需要额外的 LLM 调用，构建和存储知识图谱的成本远高于向量索引。而且它对事实查找类问题反而是负优化——"Checkpoint interval 默认值是多少？"这种问题，向量检索一个 chunk 就精准命中，走图遍历反而引入了一堆无关实体和关系，增加了噪声和延迟。微软的论文里也承认，GraphRAG 的 token 消耗是传统 RAG 的 10 倍以上。

**回到我的项目。** 虽然我没有用到完整的 GraphRAG，但 MarkdownHeaderTextSplitter 按标题层级切分 + `add_title_hierarchy()` 做标题传播，本质上是在 chunk 之间建立了一种层级结构关系——每个 chunk 知道自己属于哪个一级标题（大概念）、哪个二级标题（子概念）。这种结构信息虽然达不到知识图谱的精度，但对于跨 chunk 聚合已经有一定帮助——比如检索时可以通过标题过滤把同一个一级主题下的 chunk 聚合起来。Redis 里的 `knowledge_facts` Hash 用 topic 做 key、fact 做 value，本质上也是一个简化版的实体-关系存储：topic = 实体，fact = 实体的属性描述。

**如果让我在现有项目上引入 GraphRAG，我不会全量替换，而是做"混合路由"。** 在 `first_chatbot` 之前加一个 query 分类——短 query、精确查找类走现有的向量检索通路（低成本高精度）；长 query、需要综合多个概念的概述类问题走 GraphRAG 通路（高成本但覆盖全）。两套索引共存，按 query 类型动态调度。

---

## 问题 14：RAG 的核心优势和局限性分别是什么？

> **核心思路**：优势 = 知识外挂（不训练模型就能更新知识）+ 可溯源（每句回答都知道出自哪份文档）+ 幻觉可控（回答被限定在检索上下文中）。局限 = 检索是单点瓶颈（召不回就答不对）+ 切分质量决定回答质量（长链条传导）+ LLM 边界模糊（分不清"来自上下文"还是"来自训练数据"）+ 评估偏差（LLM 评 LLM 不自洽）。

### 回答

我从自己项目的实际体验出发，讲四个优势和四个局限。

 
**优势二：可溯源。** 我项目里每个检索到的 chunk 都带着 `filename` 元数据，`third_chatbot` 生成回答时必须附上引用来源。用户看到的不是"LLM 说"而是"这份文档的第 X 章说的"。这在企业场景是刚需——合规审计、故障追溯、知识确权都需要知道"这句话从哪来的"。

**优势三：幻觉被限定在上下文范围内。** 纯 LLM 回答时幻觉来源是整个训练数据——GPT-4 的训练数据里可能有旧版本的 Flink 配置、不准确的技术博客、甚至相互矛盾的资料，LLM 随机抽取。RAG 把 LLM 的生成限定在检索回来的 top-3 chunk 里——幻觉的原料从"整个互联网"缩小到了"3 段文本"。ResponseRelevancy 还能在这 3 段文本里逐条校验——超出范围的直接扣分拦截。幻觉没有被消灭，但战场被大幅缩小了。

**优势四：多模态统一检索。** 这是我项目特有的优势——把图片变文本描述后统一入库，实现了"文搜图、图搜文"的 Any2Any 检索。这在传统纯文本 RAG 里做不到——一张架构图存成文件名是搜不到的。这套机制让非结构化数据（PDF 里的图表、示意图）进入了可检索范围。

**局限一：检索是单点瓶颈，而且是链式放大。** RAG 的质量上限不是 LLM 的生成能力，是检索的召回能力。如果正确答案所在的 chunk 没有进入 top-3，LLM 再强也是基于错的上下文在编——这在我项目里每天都会发生。而且错误会沿着链路放大：OCR 丢了一句话 → 那个 chunk 缺了关键信息 → embedding 向量偏差 → 检索排不到 top-3 → LLM 用残缺上下文强行回答 → 回答有误。五个环节，只要一个出问题，最终结果就错。这跟纯 LLM 的"一步错"不一样——RAG 是多步串行，每一步都有可能引入偏差。

**局限二：切分质量决定一切。** 同一个 PDF，按 500 字符切和按 1000 字符切，检索效果天差地别。切太碎 → 单个 chunk 信息不完整 → LLM 看不全 → 自己补 → 幻觉。切太大 → chunk 里信息杂 → embedding 表示模糊 → 召不准。更麻烦的是，不同文档的最优切分策略不一样——结构化文档适合按标题切，纯叙事文本适合按语义切，代码文件需要按函数切。没有一刀切的方案，只能为每类文档单独调参。

**局限三：LLM 分不清"来自上下文"和"来自训练数据"。** 这是我实测验证过的——`search_context` 返回空结果时，gpt-4o-mini 直接用自己的内部知识回答了 Flink 配置问题，完全绕过了"上下文为空就答不知道"的系统提示词约束。LLM 在生成时不会显式标注"这一句来自上下文"和"这一句来自我的训练数据"——它自己都分不清。ResponseRelevancy 能事后检测一部分，但检测本身就依赖另一个 LLM 的判断，有偏差。

**局限四：评估自指性——用 LLM 评估 LLM 的逻辑循环。** RAGAS 用 gpt-4o-mini 评估 qwen3-vl-plus 的回答——gpt-4o-mini 自己也有幻觉、也有语义理解的粒度问题（之前讲过"容错"和"故障恢复"的 case）。你对评估结果的信任度，最终建立在对评估 LLM 能力的主观判断上，而不是一个客观的数学保证。这件事目前行业里没有根本解法——要么接受评估 LLM 的偏差，要么投入人力做标注，后者又回到了传统 NLP 的成本问题。

---

## 问题 15：RAG 中 chunk 应该怎么切？

> **核心思路**：没有一刀切方案。结构化文档按标题切（MarkdownHeaderTextSplitter），切不细的降级到语义切（SemanticChunker）。核心原则三条：语义完整（一个 chunk = 一个知识点）、大小适中（太长 embedding 模糊，太短信息残缺）、小块优先但别太碎（1000 字符左右，不够用靠多召回补偿）。

### 回答

我项目里用的是两阶段切分，这个设计本身就是对"怎么切"的回答。

**第一阶段，按文档结构切。** 技术文档天然有标题层级——`#` 是大章、`##` 是节、`###` 是小节，每个小节通常是一个完整的知识点。我配置了 `MarkdownHeaderTextSplitter`，按三级标题切分，每个 chunk 就是一个知识点的完整叙述。这比固定长度切的好处是——"Checkpoint 的三种配置方式"不会被切成上下两半，检索时不管命中上半段还是下半段，拿到的都是完整的知识点。

**第二阶段，语义兜底。** 不是所有文档都有清晰的标题层级。有些 PDF 通篇是正文，没有 `#` 标记。这时候 MarkdownHeaderTextSplitter 什么也切不动，一整页变成一个巨型 chunk。所以我设了一个 1000 字符的阈值——超过的降级到 `SemanticChunker`，用 embedding 计算相邻句子的语义相似度，相似度断崖处就是切分点。`breakpoint_threshold_type="percentile"` 的意思是：不是设固定相似度阈值，而是找那些相似度显著低于周围句子的位置切开——这样不同风格的文档能自适应，不用每类文档单独调参。

**三条经验原则。** 一是语义完整优先于长度均匀——宁可有一个 1500 字符的完整知识点，不要三个 500 字符的碎片。二是 1000 字符左右是技术文档的甜点——太小了单个 chunk 信息不完整，LLM 看不全就自己编；太大了 embedding 向量被过多信息稀释，语义表示变模糊，召不准。三是对无结构文档，语义切分优于暴力截断——RecursiveCharacterTextSplitter 的 `chunk_overlap` 是治标不治本，语义切分直接找知识边界。

**我的项目里不同的 chunk 策略带来的实际差异。** 最开始我用的是固定长度切分，结果"Checkpoint 机制"被切成了两半——上半段在一个 chunk 里讲概念，下半段在另一个 chunk 里讲配置参数。用户搜"Checkpoint 机制"，向量检索可能只命中上半段，LLM 看到的只是讲概念的段落，完全不知道还需要讲配置参数。改成 MarkdownHeaderTextSplitter + SemanticChunker 之后，每个 chunk 语义完整了，检索命中率就上去了。这个改动对 ResponseRelevancy 评分的提升，可能比调检索权重和 prompt 都大。

---

## 问题 16：RAG 的 metadata 应该存哪些字段？

> **核心思路**：metadata 分三组——溯源组（source/file/version，用来追溯回答来源）、检索组（headers/category，用来做结构化过滤和标题补全）、治理组（access_level/ingested_at，用来做权限控制和生命周期管理）。核心原则：检索时能过滤、生成时能引用、更新时能定位、排查时能追溯。

### 回答

我项目里实际的 metadata 字段是从 `doc_to_dict()` 转换和 `add_title_hierarchy()` 传播拼出来的，分三组看。

**第一组，溯源信息——"这个 chunk 从哪来的"。**

在 `milvus_db/db_operator.py` 的 `doc_to_dict()` 里，每个 chunk 入库时带了：
- `filename`：来自 `metadata['source']`，记录原始 PDF 的文件路径。生成回答时在 system prompt 里要求 LLM 引用来源，用户看到的"本文档第 X 章说的"就是靠它。
- `filetype`：文件扩展名（`.pdf`、`.md`），用于区分文档类型。
- `category`：`text` 或 `image`，入库时打在 metadata 里。检索时命中 image 类型的 chunk，`retriever_node` 会把它的 `image_path` 提取出来返回——这是多模态检索的基础。
- `title`：把所有 Header 层级（Header 1 / 2 / 3）用箭头拼接，比如"Apache Flink 概述 → Checkpoint 机制 → 配置参数"。即使 chunk 本身没有标题行，`add_title_hierarchy()` 也会从上一个 chunk 传播下来，保证每个 chunk 都知道自己属于哪个章节。

**第二组，层级结构——"这个 chunk 在整个文档的哪个位置"。**

`MarkdownHeaderTextSplitter` 切分时自动在每个 chunk 的 metadata 里注入三个字段：
- `Header 1`：一级标题（对应 `#`），如"第二章 Apache Flink 快速入门"
- `Header 2`：二级标题（对应 `##`），如"Checkpoint 机制"
- `Header 3`：三级标题（对应 `###`），如"配置参数"

这三个字段的用途不只是引用。在 `add_title_hierarchy()` 里有一个传播逻辑——如果当前 chunk 没有 Header 3，就从上一个 chunk 继承。这意味着即使某段文字本身不在任何标题下，它也能通过传播拿到完整的层级信息。检索时如果要按主题聚合——比如把"Checkpoint 机制"这个二级标题下的所有 chunk 一起返回——靠 Header 2 字段就能过滤。

**第三组，治理信息——"这个 chunk 能不能给这个用户看"。**

当前项目还没加，但企业场景必须扩展的字段：
- `doc_id`：源文档的唯一标识（文件 MD5），用来在文档更新时精确定位需要删除的旧 chunk。
- `version`：版本号，更新时新旧版本共存，验证通过后批量删旧版本。
- `access_level`：密级（0-3），检索时挂 Milvus expr 过滤——不符合权限的 chunk 根本不会被加载到应用层。
- `ingested_at`：入库时间戳，排查问题时可以追溯"这个 chunk 是哪天入库的，当天之前之后有没有变化"。

**选 metadata 的核心原则就四句话**：检索时能过滤（category、access_level）、生成时能引用（filename、title、headers）、更新时能定位（doc_id、version）、排查时能追溯（source、ingested_at）。其他的字段能省则省——Milvus 的 metadata 字段不是免费的，多了影响检索性能。

---

## 问题 17：RAG 为什么要加 rerank？

> **核心思路**：检索是粗筛，rerank 是精排。第一阶段用向量/倒排索引快速从百万级 chunk 里捞 top-K 候选（追求召回高、速度快），第二阶段用更精准的模型对 top-K 做精细化重排（追求精度高）。我项目里做了两级 rerank——Milvus 内置的 WeightedRanker（稀疏稠密融合重排）+ RAGAS ContextRelevance（应用层语义重排，不相关的直接丢弃）。

### 回答

Rerank 解决的核心问题是：**初检的排序模型不够精准，但初检又不能不用**。

初检——就是 Milvus 里的 HNSW 稠密检索和 BM25 稀疏检索——面对的是整个知识库的几十万条 chunk。它必须快，所以用的是向量内积和 BM25 分数这种计算成本低的相似度度量。但这些度量和"真也正的语义相关性"之间是有差距的。最典型的 case：用户问"Flink 的状态后端怎么配置"，向量内积分数最高的三个 chunk 可能分别是"Flink 状态后端概念介绍"、"Spark 状态后端配置指南"、"Flink Checkpoint 配置参数"。第一个高度相关，第二个是不同产品（但向量空间很近），第三个部分相关但主题偏了。初检的 IP 分数没法区分第二个和第三个的差异——它只看向量夹角。

**我项目里第一级 rerank 是 WeightedRanker。** Milvus 的 `hybrid_search` 同时跑稀疏检索和稠密检索，各自返回 top-K 候选，然后用 `WeightedRanker(1.0, 1.0)` 加权融合。这是一个向量级的重排：两条检索通路的分数做了归一化后再加权求和，目的是让稀疏和稠密互补盲区——精确匹配（BM25 高分的）和语义匹配（IP 高分的）都能排到前面。但这还是数值层面的重排，不是语义层面的。

**第二级 rerank 是 RAGAS ContextRelevance。** 这是 `search_context` 工具里做的——混合检索结果拿回来之后，把候选 chunk 的文本拼在一起，调 RAGAS 的 `evaluate_context` 方法，让 LLM 做语义判断：这些文本和 query 真的相关吗？`score < 1.0` 直接清空，等于把不相关的候选从结果集里踢掉。这一步是真正的语义重排——不再依赖向量距离，而是让另一个 LLM 阅读文本后做相关性判断。代码里有一段注释掉的 `distance >= 0.65` 过滤逻辑，被我改成了 RAGAS 评估——就是从数值重排升级到语义重排。

**所以整个链路是：粗检（数百万→数十） → 融合重排（稀疏+稠密加权） → 语义重排（RAGAS 过滤） → Top-3 进生成。** 其实还缺一步——如果模型成本允许，可以在生成前再加一个 Cross-Encoder Reranker（比如 bge-reranker），对 Top-3 做精确排序。Cross-Encoder 的精度比 embedding cosine 高得多，但需要逐对计算，不能用于粗检。这个我项目里还没做，是一个待加的优化点。

---

## 问题 18：LangGraph 里的 Checkpointer 和长期记忆有什么区别？

> **核心思路**：Checkpointer 是"断点续传"——存的是当前这轮对话的工作流执行状态（State 快照），用于中断恢复，生命周期和会话绑定。长期记忆是"跨轮知识沉淀"——存的是多轮对话中提炼的知识事实和对话历史，用于未来查询的知识复用，生命周期和用户绑定且跨会话持久。

### 回答

这两个东西容易混淆，因为它们都"存东西"，但存的内容、目的、生命周期完全不同。

**Checkpointer 存的是 State 快照。** LangGraph 的工作流每执行一个节点，State 就更新一次。Checkpointer 在关键节点把整个 State 序列化存下来——你的项目里是 `InMemorySaver`，redis_workflow 里是 `RedisSaver`。它的唯一目的就是**中断恢复**：用户问了一个问题，工作流走到 `human_approval` 被 `interrupt_before` 停住了，此时 State 里有什么？有 `messages`（整段对话）、`context_retrieved`（检索结果）、`evaluate_score`（评估分数）、`human_answer`（当前是空的，等待注入）。Checkpointer 把这个状态快照存在 Redis 里，key 是 `thread_id`。一小时后用户回来点"approve"，系统从 Checkpointer 取出 State，注入 `human_answer='approve'`，然后从中断点继续往下执行——不需要重新跑前面十几个节点。

**长期记忆存的是提炼后的知识。** 我项目里分两层：Redis 短期记忆存的是 `conversation`（对话历史摘要）、`knowledge_facts`（topic-fact 键值对）、`qa_records`（问答记录+评分+反馈），Milvus 长期记忆存的是完整对话文本的 embedding。它们的目的不是恢复工作流，而是**下一次用户提问时，提供额外的上下文**——`memory_recall_node` 从 Redis 召回历史知识事实，`search_context` 从 Milvus 检索历史对话。Checkpointer 的数据不会帮你回答下一个问题，记忆的数据会。

**关键区别就三个维度。** 第一，存什么——Checkpointer 存 State 序列化后的完整快照（几十个字段），记忆存的是提炼后的知识片段（topic-fact、对话摘要）。第二，生命周期——Checkpointer 和会话绑定（`thread_id`），会话结束就没用了（或者保留一段时间自动清理）；记忆和用户绑定（`user_id`），跨会话持久，存到主动删除为止。第三，使用方式——Checkpointer 是 LangGraph 框架自动读写的（`graph.astream(None, config)` 的时候框架自己从 Checkpointer 取 State），记忆是你的代码显式调用的（`memory.recall_relevant_facts()` 和 `search_context` 工具）。

**还有一个容易漏的点。** 在 `redis_workflow.py` 里 Checkpointer 和 Memory 都用了 Redis，但它们用了不同的 db 号和不同的 key 命名空间——Checkpointer 的 key 由 LangGraph 框架管理（跟 `thread_id` 挂钩），记忆的 key 是你的 `RAGMemory` 类管理的（跟 `user_id` 挂钩），两者不会冲突。

---

## 问题 19：embedding 相似度——余弦相似度、L2、IP 内积有什么区别？你项目里为什么用 IP？

> **核心思路**：对归一化向量来说，三者数学上等价，只是计算开销不同。IP 内积最快（纯点积），余弦多一步归一化，L2 对向量长度敏感不适合语义相似度。我项目用 IP 是因为 text-embedding-v4 输出就是归一化向量，IP = 余弦，且 Milvus 对 IP 有原生优化。

### 回答

先把三个东西的数学定义讲清楚，然后说它们之间的关系，最后说为什么我选了 IP。

**IP 内积**就是两个向量逐维相乘再求和：A·B = a1×b1 + a2×b2 + ... + an×bn。计算量是 n 次乘法和 n-1 次加法，纯线性运算，最便宜。

**余弦相似度**是内积除以两个向量长度的乘积：cos(A,B) = (A·B) / (|A| × |B|)。它衡量的不是两个向量"有多近"，而是它们"指向同一个方向的程度"——两个向量夹角为 0 时余弦等于 1（完全同向），夹角 90 度时等于 0（正交无关），夹角 180 度时等于 -1（完全反向）。比内积多了两次模长计算和一次除法。

**L2 欧氏距离**是两个向量在空间中连线的长度：L2(A,B) = sqrt((a1-b1)² + (a2-b2)² + ... + (an-bn)²)。它衡量的是"两点之间的直线距离"。比内积多了 n 次减法、n 次平方、一次开方。

**关键关系——为什么归一化之后三者就等价了。**

先讲什么是归一化。一个向量的归一化就是把它的每个维度除以这个向量的 L2 模长：

```
归一化: A_norm = A / |A|，其中 |A| = sqrt(a1² + a2² + ... + an²)
```

归一化之后的向量，模长严格等于 1，即 |A_norm| = 1。这时候它只保留了"方向"信息，丢掉了"长度"信息。把它想象成把一个三维空间里的任意点投影到单位球面上——所有向量变成了球面上的点，比较两个点靠不靠得近，就等于比较它们的方向一不一致。

对归一化向量，三条公式互相转化：

```
cos(A,B) = A·B / (1×1) = A·B = IP(A,B)
L2²(A,B) = 2 - 2×cos(A,B) = 2 - 2×IP(A,B)
```

排序完全等价——IP 最高的 pair，余弦一定最高，L2 一定最小。

**我项目里的 embedding 是怎么归一化的。** 我用的是 DashScope 的 `text-embedding-v4`，API 返回的向量本身就是 L2 归一化后的——这是 embedding 模型训练时的标准做法，模型最后一层就是 L2 Normalize 层，输出直接落在单位超球面上。所以我不需要在代码里再做一次归一化，API 返回什么就直接写进 Milvus。如果你不确定一个向量是不是归一化的，用一行代码验证：`sqrt(sum(v_i²))`，结果接近 1.0 就是归一化的。

**为什么大部分 embedding 模型都默认输出归一化向量。** 因为如果不归一化，向量的模长往往和输入文本的长度正相关——一篇 2000 字的 chunk 的向量模长通常比一个 10 字的 query 大好几倍。直接用 IP 的话，长文档单靠模长就能拿高分，短 query 语义再相关也排不上去。归一化一刀切掉模长差异，剩下的纯是语义方向信息，检索质量才会稳定。

**我项目里为什么用 IP。** 三个原因。第一，API 返回的向量已经归一化了，IP 等于余弦，没有精度损失。第二，Milvus 的 `metric_type="IP"` 对 IP 有原生优化——HNSW 图搜索时直接用内积做剪枝，省去了每次距离计算时要读模长做除法的开销。第三，检索量大时，省掉的除法累积起来是明显的延迟缩减。代码里就是这一行：

```python
index_params.add_index(field_name="dense", index_type="AUTOINDEX", metric_type="IP")
```

**什么时候不该用 IP。** 如果自己训练 embedding 时忘了加归一化层，或者用的是不支持归一化的旧模型，向量的模长差异会很大。这时直接用 IP，长文档靠模长抢高分，短 query 相关性再强也排不上去。解决方式有两种：要么在入库前手动做 L2 归一化（`v = v / sqrt(sum(v²))`），要么把 Milvus 的 metric_type 改成 `COSINE`——Milvus 内部会帮你做归一化再算 IP，等价于余弦。

---

## 问题 20：说一下 RAG 的基本流程吧，哪个步骤你觉得最重要？

> **核心思路**：RAG = 入库 + 检索 + 增强 + 生成四个阶段。最重要的环节是**检索**——它是整个系统的单点瓶颈，检索错了后面全错；但最容易被低估的是**切分**——它决定了检索的天花板。

### 回答

RAG 的基本流程分两大阶段：离线入库和在线问答。

**离线入库（Indexing）**，把知识文档变成可检索的向量。分三步：第一步**解析**，PDF 等原始格式通过 OCR 转成可处理的文本（我项目里用 Dots.OCR）。第二步**切分**，把长文档切成语义完整的 chunk——按标题结构切为主，语义切分兜底。第三步**向量化+写入**，每个 chunk 调 embedding 模型生成向量，和原始文本、元数据一起写进向量数据库（我项目里是 Milvus），同时建好索引（HNSW 稠密 + BM25 稀疏）。

**在线问答（Retrieval + Generation）**，用户提问后走四步：第一步**Query 向量化**，用户的自然语言问题用同一个 embedding 模型转成向量。第二步**检索**，用 query 向量去向量库做相似度搜索，召回 Top-K 个最相关的 chunk（我项目 K=3），这一步还可能包括稀疏检索的关键词精确匹配、混合融合、以及语义重排。第三步**增强**，把召回的 chunk 文本和用户原始 query 拼成一个 prompt——"请根据以下上下文回答问题：{chunk1, chunk2, chunk3}，问题是：{query}，如果上下文没有答案请直接说明"。第四步**生成**，LLM 读这个增强后的 prompt，生成最终回答。

用我项目的代码路径来讲就是：`input_text` → `preprocess_node`（提取文本和图片）→ `retriever_node`（Milvus 混合检索 + RAGAS ContextRelevance 过滤）→ `third_chatbot`（拼接 context + system prompt，调 qwen3-vl-plus 生成）→ `evaluate_node`（ResponseRelevancy 打分）→ 达标直接返回，不达标走 HITL 人工审核。

**哪个步骤最重要？检索。** 三个原因。

第一，检索是单点瓶颈。RAG 的质量上限不是 LLM 的生成能力，是检索的召回能力。如果正确答案所在的 chunk 没有进入 Top-K，LLM 再强也是基于错的上下文在编——"垃圾进，垃圾出"。我项目里 ResponseRelevancy 低分的 case，追溯回去 70% 以上根因在检索阶段——要么召回了不相关的 chunk，要么漏掉了关键 chunk。

第二，检索是链式放大的起点。RAG 是一条串联链路：切分质量 → embedding 质量 → 检索召回 → 上下文拼装 → LLM 生成。前面每一个环节的误差都会在检索这一步汇合——切分太碎、embedding 不准、索引参数不对，最终全部体现为"召回了不该召回的，漏掉了该召回的"。检索结果一旦偏了，后面的 prompt 拼装和 LLM 生成只是在放大这个偏差。

第三，检索决定了系统能做什么、不能做什么。能搜精确编号吗？（靠稀疏索引）能跨 chunk 推理吗？（靠图结构）能搜图片吗？（靠多模态 embedding）——这些问题的答案全部取决于检索层的设计。生成层的 LLM 可以换，但检索架构一旦定下来，改的成本远高于换模型。

**但我补充一句：检索重要，不代表其他步骤不重要。** 切分是检索的天花板——切错了，embedding 再准也召不对。Embedding 模型的选择决定了检索的语义粒度——用通用模型还是领域模型，差 10 个点的召回率。所以准确的说法是：**检索是 RAG 系统里"出错后果最严重"的环节，但检索的质量被切分和 embedding 共同决定。** 如果面试官追问"那你怎么保证检索质量"，回答就回到 Q7 的五层检索优化和 Q15 的两阶段切分。

---

> 以下问题从 RAG 项目切换到主项目 **OpenHarness BugFix Agent**（多智能体代码自动修复系统）。对应字节面经里的「多 Agent 架构/路由/上下文隔离/Skill 进化」系列。

## 问题 21：这个 Multi-Agent BugFix 系统整体架构怎么设计？解决什么核心问题？

> **核心思路**：一句话公式 **Agent = Model + Harness**。五层架构（接入 / 核心引擎 / 协同编排 / Agent 运行时 / 基础设施），核心是解决四个痛点——固定管道浪费算力、Agent 定义硬编码、上下文失控、无安全边界。

### 回答

先给一句话定位：**市面上大多数 AI BugFix 项目，本质是把代码丢给 LLM 让它直接修——没有规划、没有验证、没有安全边界。我这个项目解决的核心问题是：怎么把一次 LLM 调用，升级成一个能自主规划、按需委派、上下文可控、安全审批、自我进化的 Agent 系统。**

具体是四个痛点，每个痛点对应架构里的一块设计。

**痛点一：固定管道浪费算力。** 大多数 multi-agent 项目是硬编码的串行管道——用户说"帮我看下这段代码有没有空指针"，它也跑 Reviewer→Analyzer→Fixer→Validator 全流程、8 次 LLM 调用一次不少。我做了动态规划（Q23 详讲），按需激活 1-4 个 Agent，实测节省 43.8% LLM 调用。

**痛点二：Agent 定义写死在代码里。** 想加一个安全扫描 Agent？得改 Python 类、改 Graph 节点、改 State Schema。我改成 YAML 配置文件驱动——`config/agents/*.yaml` 里每个 Agent 就是一个文件，声明 `name / system_prompt / capabilities / tools / skills / output_schema`。新增 Agent = 复制一个 YAML 改字段，零代码。

**痛点三：上下文没管好。** 要么不处理窗口溢出导致 LLM 丢早期信息，要么子 Agent 共享上下文互相污染。我做了双层管理：ContextCompressor 防溢出（深度），ContextIsolation 防污染（宽度），API Key 对子 Agent 物理不可见（Q27 详讲）。

**痛点四：没有安全边界。** AI 直接改代码直接提交，出了事追不回来。我加了双层 HITL——缺信息暂停问人，写文件/提交前人审批，超时默认拒绝。

**架构分五层**（对应 README 的分层图）：接入层（Nginx + FastAPI + JWT）→ 核心引擎（`_run_full_pipeline`，编排 15+ 组件）→ 协同编排层（HITL / TaskPersistence / CommunicationBus）→ Agent 运行时（Registry / SubAgent / HierarchicalMemory / TrajectoryStore / Skills）→ 基础设施层（CompositeBackend 虚拟文件系统 / SecuritySandbox / SkillPersistence）。每一层都能独立降级，不互相拖累。

一句话收尾：**同样的模型，加上这套 Harness，从"调 API 脚本"变成能自己规划、自己学习、安全可控的 Agent 系统。** 核心信念是 Agent 的竞争力不在模型，在模型外面那层工程骨架。

---

## 问题 22：用户提交一个 Bug 后，系统的完整执行链路是什么？

> **核心思路**：8 步流水线——写代码入虚拟文件系统 → 建隔离根边界 → 动态规划选 Agent → 持久化计划 → 初始化压缩器 → 串行执行子 Agent（fork→ReAct→merge→cleanup）→ 快照+轨迹落盘 → 关键事实入长期记忆。每一步都可崩溃恢复。

### 回答

一条请求的完整生命周期分八步，我按代码里 `_run_full_pipeline()` 的实际顺序讲。

**Step 1：代码写入虚拟文件系统。** `vfs.write(code_path, code)`——CompositeBackend 按最长前缀路由，`/workspace/**` 落到本地文件系统，`/memories/**` 落到 Redis+ChromaDB，`/persisted-skills/**` 落到技能存储。上层代码不关心物理落在哪。

**Step 2：创建上下文隔离根边界。** `iso.create_root_boundary(user_id=session_id)`——这是整个隔离域的起点，后面每个子 Agent 都从这里 fork。

**Step 3：动态规划选 Agent。** `_plan_agents(description, code, language)`——关键词匹配 + 规则依赖补全 + LLM 分类兜底，输出一个有序的 agent 计划列表（Q23 详讲）。

**Step 4：持久化执行计划。** `tp.write_todos(plan)`——把计划写到 Redis（降级到文件），进程崩溃后能恢复执行进度。

**Step 5：初始化上下文压缩器。** `compressor.add_message()`——每个会话独立实例，防止并发干扰。

**Step 6：按计划串行执行子 Agent。** 对计划里每个 agent：先检查 HITL 是否需要人工中断 → `iso.fork(parent=root)` 创建隔离子上下文 → `SubAgent.run()` 跑 ReAct 循环 → `iso.merge(strategy="structured_only")` 只合并结构化结果 → `iso.cleanup()` 销毁子上下文。执行完的 report 写进 `pipeline_ctx[f"{agent}_report"]`，作为上下文传给下一个 Agent。

**Step 7：快照 + 轨迹落盘。** `tp.save_agent_state()` 存最终状态快照，`traj_store.save_task_trajectory()` 把完整 Think→Act→Observe 轨迹落盘，之后能语义检索"类似的 bug 上次怎么修的"。

**Step 8：关键事实入长期记忆。** `memory.remember_fact()`——把这次修复的关键结论写入 Redis + ChromaDB，下次会话可召回。

这里有个关键设计：**串行而非并行**。四个 Agent 有明确的依赖拓扑——reviewer 的输出是 analyzer 的输入，analyzer 的输出是 fixer 的输入，fixer 的输出是 validator 的输入。修 bug 是"后一步依赖前一步结论"的链式任务，所以串行。Q8 里 RAG 检索那个场景才适合 `asyncio.gather` 并行，两个场景的并行性判断标准不一样。

---

## 问题 23：怎么决定路由到哪个 Agent？是规则还是大模型判断？

> **核心思路**：三层递进，不是"规则 or LLM"二选一——关键词启发式（零成本零延迟）打底，规则依赖补全保证链路完整，LLM 分类只在关键词无命中时兜底。目的是让 90% 的常规任务不花一分钱 LLM 调用。

### 回答

我明确不把路由全交给大模型，而是**规则优先、LLM 兜底**的三层设计，代码在 `server.py` 的 `_plan_agents()`。

**第一层：关键词启发式匹配。** `_AVAILABLE_AGENTS` 里每个 Agent 声明一组 `triggers`——reviewer 的 trigger 是"审查/review/检查"，fixer 的是"修复/fix/补丁/patch"，validator 的是"验证/test/确认"。用户描述 `description.lower()` 之后逐个关键词 substring 匹配，命中就加入触发集合。这一步是纯字符串匹配，**零 LLM 调用、不到 1 毫秒**。还有一个快捷通道："全面/完整/全部/all/full/complete" 这类词直接触发全部 4 个 Agent。

**第二层：规则依赖补全。** 关键词匹配只解决"谁被点名了"，不解决"链路是否完整"。补全规则三条：选了 fixer 自动补 validator（修了不验等于白修）；选了 fixer/analyzer/validator 任意一个自动补 reviewer（没审查就没有输入）；选了 validator 自动补 fixer（没修验什么）。补全完按固定拓扑序 `reviewer → analyzer → fixer → validator` 排序，输出带 `depends_on_agents` 的计划。

**第三层：LLM 分类兜底。** 只有当前面两层一个 Agent 都没触发时（描述太模糊，比如就一句"这段代码有问题"），才调 `_llm_classify_task()`——把用户描述 + 代码前 500 字符 + 四个 Agent 的职责喂给 LLM，让它输出一个 JSON 数组。LLM 也失败或没配 key 时，回退到默认 3-agent 修复流水线 `{reviewer, fixer, validator}`。

**为什么这样设计，而不是直接让 LLM 判？** 三个原因。一是成本——路由是个高频、低难度动作，用 LLM 是拿大炮打蚊子；二是延迟——关键词匹配 <1ms，LLM 往返几百 ms；三是确定性——规则可解释可调试，LLM 分类有随机性，同样的输入可能给出不同的 Agent 组合，这对一个要可审计的生产系统是减分项。

**这也回答"路由是规则做的还是让大模型自己判断"**：主路由是规则（关键词 + 依赖补全），大模型只做"规则够不着时的回退分类器"。这和 SkillRouter 里"分级关键词 → LLM → 多信号兜底"的思路是同一套哲学（Q32）。

---

## 问题 24：简单任务也要重新生成完整 Plan 吗？为什么不直接用 ReAct 单 Agent 完成？

> **核心思路**：这是对"Plan-and-Solve vs ReAct"适用边界的回答。主控层用 Plan-and-Solve（有依赖的多步编排），子 Agent 内部用 ReAct（单角色的探索性推理）。简单任务不会"重新生成完整 Plan"——关键词匹配零成本，且只激活 2-3 个 Agent，不是固定 4 个。

### 回答

这个问题其实有两个层次，我分开答。

**第一，简单任务会不会"重新生成完整 Plan"从而降效？** 不会，因为我的规划不是"LLM 生成 Plan"——是关键词匹配。用户说"帮我修下这个空指针"，`_plan_agents` 里 "修复" 命中 fixer，规则补全自动带上 reviewer 和 validator，整个过程零 LLM 调用、<1ms，根本不存在"为了规划一个简单任务还调一次大模型"的开销。对比的是固定管道：不管简单复杂都跑 4 个 Agent、8 次 LLM 调用。我的方案里简单 Bug 只激活 2-3 个 Agent（"只看不修"甚至只激活 reviewer 1 个），平均省 43.8% LLM 调用。

**第二，为什么主控要 Plan-and-Solve，而不整个系统都用 ReAct？** 因为两种范式的适用边界不同。

ReAct（Thought→Act→Observation）擅长**单角色内部的探索性推理**——"我下一步该看哪个文件、该调哪个工具"，因为它能边想边做、发现走错能及时改。但它不适合**有依赖的多步骤编排**：四个角色（审查→分析→修复→验证）之间有强依赖关系，让一个 Agent 用 ReAct 串起所有角色，它会中途跑偏、上下文被自己的中间思考塞满，而且没法对"审查这一步的质量"单独把关。

Plan-and-Solve 擅长的是**先出计划再执行**——"这单活需要 reviewer→analyzer→fixer→validator，各自任务是什么、依赖谁"，计划定下来后每个角色独立、可校验、可降级。

所以我用的是**分层混合**：主控层 `_plan_agents` 是 Plan-and-Solve（决定有哪些 Agent、依赖是什么、按拓扑序执行）；每个 SubAgent 内部是 ReAct 循环（决定自己这一步调哪个工具、什么时候 finalize）。这跟 INTERVIEW 里我总结的一句话一致：**ReAct 适合单角色内部的探索，Plan-and-Solve 适合有依赖的多步骤编排。** 面试官如果追问"那 ReAct 的缺点你怎么解决的"，就答：ReAct 每步都调 LLM 效率低、上下文会膨胀、工具多了会选错——我用 `max_iterations` 硬上限 + 工具结果只保留最近 6 条 + 每个 Agent 只暴露 2-4 个对口工具来压住这三个缺点。

---

## 问题 25：Multi-Agent 和 Single-Agent 最大的区别是什么？多 Agent 的优势和代价？

> **核心思路**：最大区别不是"多几个模型"，而是**上下文隔离 + 角色分工 + 结构化通信**。优势是职责单一、上下文干净、可独立评测/降级；代价是通信开销、编排复杂度、错误级联、延迟叠加。

### 回答

**最大的区别，我认为是上下文隔离带来的"职责单一性"。** Single-Agent 是把所有职责压进一个上下文：既审查又分析又修 bug 又验证，system prompt 得同时塞四个角色的指令，工具得全平铺给它，上下文里混着四个阶段的中间产物。Multi-Agent 是每个角色一个独立的上下文边界——reviewer 只看到代码和自己的审查任务，看不到 analyzer 的推理过程，也不持有 fixer 的写文件权限。这不是"多用几个模型"的问题，是**信息和权限的物理隔离**。

**多 Agent 的优势三条。** 第一，**职责单一 → 每个 Agent 更好调**。reviewer 的 prompt 只写审查维度，不用迁就修复、验证的需求，输出 schema 也清晰。第二，**上下文干净 → 不互相污染**。子 Agent 的中间推理不带进下一个 Agent，只传结构化结论（Q27）。第三，**可独立评测和降级**。可以单独评"reviewer 召回率"、"fixer 补丁正确率"，单个 Agent 挂了可以 Replanner 重规划，不用整体重跑。

**多 Agent 的代价四条。** 第一，**通信开销**——Agent 之间要传结构化结果，多了 merge/cleanup 的框架成本，单任务 token 从 ~60,000 降到 ~18,000 是靠设计压出来的，不是白来的。第二，**编排复杂度**——要处理依赖拓扑、串行调度、失败重试，比单 Agent 的 while 循环复杂一个量级。第三，**错误级联**——上游 reviewer 漏报了一个 bug，下游 fixer/validator 大概率也不会补上，链路是串联的，误差会往下传。第四，**延迟叠加**——串行 4 个 Agent，总时延是 4 段之和，比单 Agent 一次回答慢。

**一句话总结**：Multi-Agent 不是"更强"，是"更可控"。它把"一个 LLM 黑盒"拆成"几个可观测、可校验、可降级的白盒步骤"。代价就是工程复杂度上升——所以判断标准是：任务有没有清晰的职责边界和依赖关系。修 bug 有（审查→分析→修复→验证是天然的分工链），所以用 Multi-Agent 划算；如果就是一个事实问答，那单 Agent 足够。

---

## 问题 26：为什么不能用「一个 Agent + 多个 Skill」来替代 Multi-Agent？Skill 和 Agent 分别承担什么职责？

> **核心思路**：Agent = 角色（独立 system_prompt + 独立工具集 + 独立上下文边界 + 独立 output_schema），Skill = 知识（注入 prompt 的方法论/模式库，没有状态、没有工具、没有隔离）。区别的本质是"状态和工具是否隔离"。

### 回答

这两个东西在我的系统里是正交的，各管一件事。

**Skill 是知识，Agent 是角色。** Skill 本质是一份 SKILL.md——YAML frontmatter（name/description/tags/dependencies）+ 正文（方法论、代码模式、检查清单）。它被加载后就是**塞进 system prompt 的一段文本**，告诉 LLM"遇到这类问题该怎么做"。它自己没有状态、没有独立的工具权限、没有上下文隔离。比如 `fix-patterns.md` 讲的是"空指针怎么加防御、资源怎么用 try-with-resources"，它是一份"知识"，不是一个"干活的人"。

**Agent 是干活的角色**，它有三个 Skill 没有的东西。第一，**独立的 system_prompt**——reviewer 的 prompt 是"你是资深代码审查专家"，这是它的角色人格。第二，**独立的工具集**——reviewer 只有 `read_file/grep/glob`（只读），fixer 才有 `write_file/edit_file`（写权限），validator 才有 `exec_python/exec_shell`（执行权限）。这个工具隔离是 Skill 给不了的——你把 fix 的知识塞给 reviewer，它还是没有写文件的权限。第三，**独立的上下文边界**——每个 Agent 在 fork 出的隔离域里跑 ReAct，互不污染。

**所以为什么不能"一个 Agent + N 个 Skill"替代？** 因为 Skill 只能解决"知识"这一维，解决不了"权限隔离、上下文隔离、职责单一、独立评测"这四维。一个万能 Agent 挂 20 个 Skill，等于让一个没有分工的人同时持有所有工具的权限、背着所有角色的职责，退化回了 Single-Agent 的问题——上下文会膨胀、工具会选错、出了错没法定位是哪个环节、没法单独对"修复"这个环节做人工审批。

**反过来，Agent 和 Skill 是配合关系，不是替代关系。** 在我的 YAML 里，每个 Agent 声明自己的 `skills` 字段——reviewer 绑 `code-review`，fixer 绑 `fix-patterns`。Skill 让 Agent 的"知识"可插拔可进化，Agent 让 Skill 的"知识"有一个明确的执行者和权限边界。一句话：**Skill 是"知道怎么做"，Agent 是"有权限、有状态、有边界地去做"。**

---

## 问题 27：Fork-Merge-Clean 上下文隔离怎么做的？Agent 之间怎么通信？

> **核心思路**：fork 时三态继承（read_only / writable / hidden，默认 hidden）→ 子 Agent 在自己的边界里跑 ReAct → merge 只回传 structured_output（`structured_only` 策略）→ cleanup 递归销毁。通信不靠共享上下文，靠 pipeline_ctx 里的结构化报告。

### 回答

这是借鉴操作系统进程 fork 模型做的上下文隔离，核心在 `agent/context_isolation.py`，四步生命周期。

**第一步 fork：三态继承，默认 hidden。** 父边界（root，session 级）持有一组 facts，比如 `code_path`、`language`、`description`、`api_key`。fork 子 Agent 时，`inherit_rules` 给每个 fact key 指定三种态：`read_only`（只读可见）、`writable`（可读写）、`hidden`（完全不可见）。关键设计是**默认 hidden**——代码里 `inherit.get(key, "hidden")`，任何 fact 只要没显式声明可见，对子 Agent 就是物理不可见的。`api_key` 就是这样被挡在子 Agent 的 LLM 调用之外的——不是靠 prompt 里"别泄露"，而是压根没传进去，Prompt 注入也偷不走一个不存在的东西。这是最小权限原则：白名单比黑名单安全。

**第二步 Isolate：子 Agent 在自己的边界里跑。** 子边界的 `messages` 里只有一条 system 消息（"你是一个 code-reviewer 子 Agent，你的任务是…"）+ 过滤后的 facts。它跑 ReAct 循环时产生的思考、工具结果都堆在自己的边界里，不污染父边界，也看不到兄弟 Agent 的边界。

**第三步 merge：只回传结构化结果。** 子 Agent 完成后，`iso.merge(strategy="structured_only")`——**只把 `structured_output`（JSON）合并回父上下文**，report 只取前 200 字作为一条 system 摘要消息。子 Agent 的完整 messages、完整中间思考，一律不回流。这就是 token 从 ~60,000 降到 ~18,000 的关键——合回的是一份结论，不是一份聊天记录。另有 `summary`（合并 report+structured）和 `full`（全合并）两种策略，生产默认用最干净的 `structured_only`。

**第四步 cleanup：递归销毁。** 子边界从父边界的 children 列表摘除，再递归清理它自己的子边界，最后从注册表删除，释放内存。子 Agent 用完即焚。

**Agent 之间怎么通信？** 不是共享上下文，是**通过主控层的结构化报告传递**。`_run_full_pipeline` 维护一个 `pipeline_ctx`，每个 Agent 跑完，把 `report[:500]` 写进 `pipeline_ctx["code-reviewer_report"]`，下一个 Agent 构建上下文时读 `previous_reports`。所以 **Agent A 看不到 Agent B 的完整历史上下文，只能看到 B 产出的结构化结论**。传的是"结论"，不是"对话"。

**为什么不把所有上下文塞给每个 Agent？** 三个原因：一是污染——fixer 不需要知道 reviewer 走了哪些弯路，只关心"到底有几个 bug、根因是什么"；二是膨胀——全量传递 4 个 Agent 的上下文是线性累积的，结构化传递是常量级的；三是安全——中间过程里可能有敏感推理，不该让下游全看到。

---

## 问题 28：多 Agent 协作的时候，怎么避免上下文越来越长？

> **核心思路**：两条腿——ContextCompressor 管"深度"（token 计数 + 滑动窗口 + LLM 摘要卸载到长期记忆），ContextIsolation 管"宽度"（子 Agent 用完即焚 + 只合并结构化结果）。一收一放，从两个维度压 token。

### 回答

上下文膨胀有两个来源：**单条链路越跑越长（深度）**，和 **多 Agent 的结果越堆越多（宽度）**。我对症下了两味药。

**第一味药：ContextCompressor 管深度。** 代码在 `agent/context_compressor.py`，三层压缩策略。第一层 **token 精确计数**——优先用 tiktoken 的 `cl100k_base`（DeepSeek 兼容 OpenAI tokenizer），不可用时回退到字符估算（中文 ~1.5 chars/token，英文 ~4 chars/token）。第二层 **滑动窗口**——配置 `max_context_tokens=6000`、`reserved_output_tokens=2000`、`compression_threshold=0.8`、`min_messages_keep=4`，也就是可用窗口 4000 token，用到 80% 就触发。第三层 **LLM 摘要 + 卸载**——触发后把最老的 `messages[:-4]` 移出，调 LLM 生成一段 ≤200 字的中文摘要（保留"讨论话题、达成的结论、重要发现、待解决问题"），摘要存进长期记忆（`remember_fact`），上下文里只留一条 `[历史摘要]` system 行 + 最近 4 条消息。关键点：**不是简单截断，截断丢语义**——最老的消息被摘要了，不是被删了，未来还能从长期记忆检索回来。

为什么阈值是 80% 不是 100%？留 20% 缓冲给 LLM 下一轮输出，到 100% 才压可能来不及——这是为 LLM 的输出 token 预留空间。

**第二味药：ContextIsolation 管宽度。** 多 Agent 场景下，即便每个 Agent 自己压得再好，4 个 Agent 的完整上下文全堆进主控，宽度也会爆。所以 Q27 的两条设计在这里起作用：子 Agent 完成后 **cleanup 销毁**，中间上下文直接消失；merge 时**只回传 structured_output**，主控侧每个 Agent 只沉淀一条 report 摘要。这样主控的上下文增长是 O(Agent 数)，不是 O(每个 Agent 的全部思考 token)。

**两者协同**：Compressor 解决"一个 Agent 内部跑久了怎么办"，Isolation 解决"很多 Agent 的结果堆一起怎么办"。一个管单链路的纵深，一个管多链路的横向。面试官若问"摘要会不会丢关键信息"，答：摘要 prompt 显式要求保留"结论、决策、发现、待解决问题"四要素，且原始消息在卸载前会先写长期记忆，不是丢了是可检索了。

---

## 问题 29：子 Agent 执行失败 / 死循环 / 选错工具 / 工具超时，系统怎么兜底？

> **核心思路**：四层防线——`max_iterations` 硬上限防死循环；工具调用全程 try/except 捕获异常、未知 action 只记录不终止；失败返回 `success=False + error` 交给 Replanner 重规划（最多 3 次）；最外层 5 条优雅降级链兜住基础设施故障。

### 回答

分四类情况讲，每一类在代码里都有明确的兜底。

**第一，死循环——用 `max_iterations` 硬上限。** SubAgent 的 ReAct 循环是 `for iteration in range(self.max_iterations)`（默认 3 轮），不是 while True。模型即使一直不 finalize、反复调同一个工具，最多跑 3 轮就强制退出，然后走 synthesize 汇总。这就是"Agent Loop 什么时候结束"的答案之一：**要么模型主动 finalize，要么迭代次数触顶，要么 Think 调用失败返回 None 提前 break**。死循环不是靠"检测到重复就停"的启发式，是靠循环次数上限从机制上保证必然终止。

**第二，选错工具 / 工具异常——不崩溃、返回错误对象。** `_call_tool()` 里整个调用包在 try/except 里：工具不存在返回 `{"error": "Tool not found"}`，工具抛异常返回 `{"error": "Tool failed: ..."}`。关键设计是**异常作为 tool result 返回给 LLM，而不是向上抛**——这样下一轮 LLM 能看到"我上一步工具报错了"，有机会换一个工具或换个参数。这和"工具超时/异常后直接终止"的粗暴做法相反：**默认继续让 Agent 重试，让 LLM 基于错误信息自我修正**，只有循环触顶才强制收场。

**第三，Agent 整体失败——返回结构化失败结果，交给 Replanner。** `SubAgent.run()` 的 try/except 捕获所有异常，返回 `SubAgentResult(success=False, error=str(e))`，并清理已 fork 的子边界。主控层拿到 success=False 后，走 Replanner 重规划（最多 3 次）——重新决定 Agent 组合或重试该步骤。这层对应 README 容错降级表里"单 Agent 失败 → Replanner 重规划（最多 3 次）"。

**第四，基础设施故障——5 条优雅降级链。** 这层不是 Agent 层的问题，但保障整个系统在最坏情况下还能跑：Redis 不可用 → 内存 dict；ChromaDB HTTP Server 不可用 → PersistentClient 嵌入模式；Docker 不可用 → 本地进程隔离 + 路径穿越防护；LLM API 调用失败 → 规则拼接的 fallback 摘要 + 降级标记；JWT 无效/过期 → 降级 anonymous 不拒绝服务。原则是**每个外部依赖都有降级路径，认证失败不拒绝服务，但写文件这类高危操作超时默认拒绝**——降级可以，安全底线不让。

---

## 问题 30：模型说自己"任务完成了"，系统就直接相信吗？还是会做结果校验？

> **核心思路**：不完全信。finalize 只是 ReAct 循环的结束信号，之后还有三道关卡——synthesize 强制结构化输出、output_schema 校验、HITL 人工审批（写文件/提交前）。"模型说完成"和"系统验收通过"是两回事。

### 回答

不会直接信。我的系统里"模型说完成"只是第一步，后面还有多层校验。

**第一层，finalize 不是终点，是进入 synthesize 的入口。** ReAct 循环里模型输出 `action="finalize"` 只是让循环 break，`_synthesize()` 随后会把所有执行步骤（thought + action + result）重新喂给 LLM，让它基于**实际执行过程**生成结构化报告——而不是直接采用它 finalize 时自述的那段话。这一步的意义是：逼模型"用证据说话"，把"我觉得完成了"转成"基于这些步骤，结论是 X"。

**第二层，output_schema 约束结构。** 每个 Agent 的 YAML 里声明了 `output_schema`——reviewer 必须输出 `bug_candidates/severity/summary/recommendation`，analyzer 必须输出 `confirmed_bugs/false_positives/root_cause_summary/fix_strategy`，fixer 必须输出 `patch/fixed_code/changes/risk_assessment`，validator 必须输出 `test_passed/bug_results/new_issues/recommendation`。synthesize 的 prompt 明确要求"输出必须符合以下 JSON 结构"，schema 校验不过就回退到"基于步骤生成简单报告"，而不是拿一个空结果糊弄。

**第三层，也是最硬的——HITL 人工审批。** 真正的高危动作（fixer 写文件、提交补丁）在真正执行前会触发 `interrupt_before`，由 HITLManager 拦一道：Layer 1 缺信息找人补（可超时跳过），Layer 2 写文件/提交前等人工 approve（**超时默认拒绝**）。这层的哲学是：机器评估（schema 校验）是第一道，人工审批是最后一道，而且"写文件"这种不可逆操作必须人点头。

**还有一个诚实的边界要承认**：schema 校验是"格式校验"，不是"语义校验"。模型可以输出一个字段齐全但内容胡编的 JSON，这一层拦不住。真正能拦语义错误的，是最后 validator Agent 的验证（它跑测试、查副作用）和人的审批。所以准确说法是：**finalize 信号 + 结构化强制 + schema 校验 + validator 验证 + 人工审批，五道关卡各拦一层，但没有哪一层能 100% 保证正确**——这跟 RAG 里"幻觉只能多层防御，不能根治"是同一个道理。

---

## 问题 31：如果换一个底层大模型，整个 Agent 架构需要改多少？

> **核心思路**：几乎零改动。模型只出现在 llm_config 里，走 OpenAI 兼容格式，切换厂商只改 base_url/model。架构与模型解耦——YAML 定义角色、ReAct 循环、隔离、记忆、Skill 都不依赖具体模型。

### 回答

**架构层零改动，配置层改三个字段。** 这是我在设计时刻意做的一个解耦。

模型在整个系统里只出现在一个地方——`llm_config = {"api_key", "base_url", "model"}`。所有 LLM 调用（SubAgent 的 think/synthesize、ContextCompressor 的摘要、SkillRouter 的语义匹配、`_llm_classify_task` 的分类）都走统一的 OpenAI 兼容 `/chat/completions` 格式。所以从 DeepSeek 换到 GPT、Claude、Qwen，只要改 `base_url` 和 `model`，代码一行不动。

**为什么能做到？因为架构的每一层都不依赖具体模型。** 逐层看：Agent 角色定义在 YAML 里，是纯文本 prompt，和模型无关；ReAct 循环是一个框架循环，解析的 JSON 决策格式是通用约定，任何支持 function-calling 的模型都输出得了；上下文隔离和压缩是纯 Python 状态管理，`estimate_tokens` 用 tiktoken 的 `cl100k_base`（OpenAI 生态的通用 tokenizer）；记忆、Skill、轨迹存储操作的是 Redis/ChromaDB，和模型无关；关键词路由那层更是连 LLM 都不碰。**模型是插在 Harness 上的一个可替换组件，不是 Harness 本身。**

**但要诚实说三个"不是零成本"的地方。** 第一，**工具调用能力**——如果换成一个不支持 function-calling 或 JSON 输出不稳定的模型，ReAct 的 `_parse_thinking_response` 会频繁回退到"文本当 finalize"，效果会掉。所以我在选型时就把"OpenAI 兼容 + function calling"作为硬约束。第二，**prompt 调优**——不同模型对同一份 system_prompt 的遵循度不同，换了模型可能要把"必须输出 JSON"这类约束再强调一遍。第三，**成本/延迟画像变了**——比如从便宜的 DeepSeek 换到贵的 GPT-4，动态规划"省钱"的边际收益就变了，可能要重新权衡 LLM 兜底那层的使用频率。

一句话：**换模型是换发动机，不是重造车身**。架构和模型解耦带来的好处，就是模型升级时不用重构，只在配置层切换 + 针对新模型微调 prompt。

---

## 问题 32：Skill 的渐进式披露和热插拔流程？Skill 路由是怎么评测的？

> **核心思路**：启动只读 frontmatter（~50 token/个，省 93%）→ 按需 load_full_skill 加载正文；四阶段生命周期 Sync→Discover→Create/Download→Assign/Persist。路由评测用三层匹配（分级关键词 → LLM → 多信号兜底），置信度和 method 字段可观测。

### 回答

分三块讲：渐进式披露、热插拔（生命周期）、路由评测。

**第一块，渐进式披露。** 传统做法是把所有 Skill 正文全塞进 system prompt——4 个 Skill 每次 5000 token。我改成两段式：启动时只解析 SKILL.md 的 YAML frontmatter，得到 `SkillFrontmatter`（name/description/version/scope/tags/dependencies/checksum），每个就一行 `discovery_text`，约 50 token。Agent 通过 `list_skills` 只看到这份清单，判断"哪个 skill 可能有用"，再 `load_skill(name)` 按需加载完整正文。system prompt 里永远不预载全文。这就是"skill 优先加载什么"的答案——**先加载 frontmatter（元数据），不加载 body（正文）**，启动 token 省 93%。

**第二块，四阶段生命周期（热插拔）。** 一是 **Sync**——扫描 skills 目录，算 SHA256 checksum 做增量同步，改动的才重新索引；二是 **Discover**——`list_skills` 暴露 frontmatter，Agent 在 ReAct 循环里主动发现；三是 **Create/Download**——Agent 遇到不会的新模式，调 `create_skill` 把解法写成 SKILL.md，或 `download_skill(url)` 从外部拉，写入 ChromaDB；四是 **Assign/Persist**——SkillRouter 把新 skill 匹配到合适的 Agent，持久化到 ChromaDB + Redis，下次启动自动可用。关键点：**Agent 的能力不是写死的，是在使用中进化的**，而热插拔不打断运行——新增 skill 走 Sync→Assign 即可生效，不用重启。

**第三块，路由评测。** Skill→Agent 的匹配（`SkillRouter`）用三层递进，每层都有可观测的 `method` 字段。第一层**分级关键词评分**——Tier1 高特异性词（如"死锁/竞态条件"）+3 分，Tier2 中等 +2 分，Tier3 通用词 +1 分（单独命中不计分），另设 `exclude` 排除词（skill 含"修复"就排除分配给 reviewer）。总分 ≥3 且置信度 ≥0.6 直接命中，method 记 `keyword:tier1` 或 `keyword:tier2+tier3`。第二层 **LLM 语义匹配**——关键词评分不够时，把 skill 的 name/description/tags 和四个 Agent 的职责描述喂给 LLM 做轻量分类，temperature=0，method 记 `llm`。第三层**多信号兜底**——LLM 不可用时用动词信号（fix→fixer，权重 2）+ 名词信号（死锁→analyzer，权重 3）加权推断，差距 ≥2 直接定，完全没信号默认 bug-analyzer，method 记 `fallback`。

**怎么评测这个路由？** 看两个信号：`MatchResult.confidence`（0.4/0.65/0.80/0.95 分档）和 `method` 分布。核心指标是"兜底率"——`fallback` 和 `llm` 占比越高，说明关键词表覆盖越差；理想状态是 90% 以上走 `keyword:tier1/tier2` 零成本命中。人工标注一批 skill→正确 Agent 的 ground truth，就能算命中率和 F1，再反哺关键词表。这是评测层面的"规则优先、LLM 兜底"，和 Q23 的动态规划哲学一致。

---

## 问题 33：Skill 命中率不佳，且限定「只能命中一个 Skill、不能改 Skill」，怎么操作？

> **核心思路**：把"改 Skill"和"改路由"解耦。改不了 Skill 的内容，就改 Skill 的"门面"——重新打 tags/description（元数据）重定向路由，或给路由加规则/别名/降级策略。这是对"命中率"根因的逆向操作。

### 回答

先拆清约束："不能改 Skill"通常指的是**不能改 SKILL.md 的正文（知识内容）**，但 frontmatter（tags/description/name）和路由规则通常是能动的——这是破题点。

**第一步，定位命中率低在哪一层。** 用 Q32 的 `method` 字段分层诊断：是关键词评分命中了但命错了（`keyword` 层 precision 低），还是压根没命中掉到 LLM/兜底（recall 低），还是 LLM 层判断错（语义层 precision 低）。三种病因三种药。

**第二步，改 frontmatter 重定向，不动正文。** 如果 Skill 内容没问题、只是描述写得太泛导致路由误判，就改 `tags` 和 `description`——给"死锁定位"这个 skill 打上 `deadlock / 竞态 / 根因` 的标签，让 Tier1 关键词能命中。这是"不改 Skill 内容"前提下最直接的召回优化。

**第三步，改路由层，不碰 Skill。** 如果 frontmatter 也不能动，那就改 `SkillRouter` 这一侧：一是**加别名表**——把 skill 名字和"应归属 Agent"的映射写死在路由配置里，绕过关键词/LLM 的推断；二是**加规则修正**——针对那个误判 case 加一条显式规则（"skill 名含 X 时强制归 Y Agent"）；三是**降级策略**——如果"只能命中一个"是硬约束，就改成 top-1 强置信才命中、置信度不足就路由到兜底 Agent，而不是硬猜一个。

**第四步，如果不能改路由、不能改 Skill、还只能命中一个——那就在"命中后"做补偿。** 这是最狠的约束下唯一剩下的自由度：命中后如果发现 Agent 判断"这个 skill 其实不该我用"，允许它在 ReAct 里调 `update_skill` 把正确归属写回 frontmatter，或者通过 `recommend_skill_action` 把"这个 skill 建议归给 analyzer"的信号回传给主控，下次路由就修正了。等于用**运行时反馈**替代**离线改配置**——Skill 内容不动，但路由的学习信号来自实际使用。

**这一问考察的是"约束下的问题重定义"**：命中率不佳的根因可能在 content、metadata、router 三层里的任意一层，而"不能改 Skill"通常只锁死了 content 那一层。把能动的两层的优化空间榨干，再用运行时反馈闭环，是这道题想听到的完整思路。挂 100 个 Skill 的召回率/准确度/F1 优化，走的也是同一套分层——先扩 metadata 覆盖率提召回，再调关键词权重和排除词提 precision，最后用人工标注的 ground truth 算 F1 反向校准阈值（参考 Q32 的置信度分档）。

---

