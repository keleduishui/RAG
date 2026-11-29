# Stage 0：Multimodal RAG 系统架构详解

> 🔴 **P0 必读** — 面试必问"你的RAG项目是怎么做的"。以下是一段可以直接用于面试回答的叙述，涵盖设计动机、架构选型和关键权衡。

---

## 面试叙述版

我这个项目是一个针对文档的多模态 RAG 系统，核心要解决的问题是"用户看完冗长的 PDF 之后，能用自然语言精准搜到答案，而且图文一起返回"。整个系统从架构上分为两条线：一条离线的文档入库管道，一条在线的 RAG 问答流程。

离线这条线，我第一步是拿 PDF 做 OCR 解析。这里我没有用传统的 PaddleOCR 或者 Tesseract，因为文档里表格多、公式多、架构图多，传统 OCR 在这些复杂排版上效果很差。我选的是 Dots.OCR，它底层是一个视觉语言模型直接"看"整个页面输出 Markdown，这样表格结构自动变 Markdown table，图片区域自动给占位符，阅读顺序也被保留了。然后是切分策略——我也没用固定长度的 RecursiveCharacterTextSplitter，因为文档是按章节组织的，比如某个概念是一个完整的知识点，暴力截断会把一个概念拆到两个 chunk 里。所以我用的是 MarkdownHeaderTextSplitter，按标题层级 `#`、`##`、`###` 作为切分边界，这样每个 chunk 自然地是一个知识点单元。切完之后还有一个关键问题：图片怎么处理？一张架构图存成文件路径，用户搜相关概念的时候，光靠文件名是召不回来的。我的做法是把图片 chunk 送给 qwen3-vl-plus 生成一段 300 字以内的中文描述，这段描述文本替代原始路径存入 text 字段，这样图片知识就变成可检索的了。最后一步是向量化和入库。我做的是混合索引——稠密向量用 DashScope 的 multimodal-embedding-v1 编码，1024 维，稀疏向量不需要自己编码，Milvus 里配置了一个 BM25 Function，自动从 text 字段反向生成倒排索引。两个索引各有各的适用场景：像精确的编号或代码标识符，稠密向量语义太模糊召不准，但 BM25 的精确字符串匹配能 100% 命中；像同义改写这类语义匹配需求，BM25 找不到不同措辞之间的关联，但稠密向量的语义理解能召回来。两个结果通过 WeightedRanker 加权融合，各自权重 1.0，等于取了个平衡。

在线这条线，我用了 LangGraph 来做工作流编排。为什么不是自己写 if-else 循环？因为整个流程有十几个节点，每个节点之间还有动态路由逻辑，而且中间需要支持人工审核的中断恢复——LangGraph 的 StateGraph 把这些事情都抽象好了。所有节点共享一个 State 对象，每个节点返回需要更新的字段就行，框架自动 merge。路由由纯函数决定，返回字符串然后自动匹配到下一个节点。一条 query 进来，先经过 process_input 解析输入类型和内容，然后走 memory_recall_node 去 Redis 看看有没有历史记住的相关知识——如果有就不需要 LLM 决策，直接跳到知识库检索。然后进了关键一步 first_chatbot，我让多模态模型 qwen3-vl-plus 绑定了一个 search_context 工具，系统提示词强制它遇到文档相关问题必须调用工具。这一步其实模拟了"人类先想想有没有之前的对话可以参考"，而不是无脑检索。search_context 工具会在 Milvus 的历史上下文集合里做混合检索，并且我还在工具内部加了一层 RAGAS ContextRelevance 评估——检索回来的上下文如果相关性不够，直接清空，防止带上无关信息误导后面的生成。上下文没结果就进 retriever_node 查知识库，查完之后走 memory_store_node 把对话记录和知识事实存进 Redis。然后 third_chatbot 综合检索结果生成最终回答，后面接 evaluate_node 用 gpt-4o-mini 跑一遍 RAGAS ResponseRelevancy——为什么要用另一个模型评估而不是让生成模型自评？因为自己评自己会有系统性偏差，评估和生成必须解耦。分数在 0.7 以上直接返回给用户，0.7 以下触发 interrupt_before 暂停，等人工审核 approve 或者 rejected——rejected 了就走智谱 AI 的 web_search 做互联网搜索兜底。

记忆这一层我也做了一个分层设计。Redis 存的是结构化轻量数据，比如对话历史的摘要、知识事实的 topic-fact 键值对、问答记录，读写延迟不到一毫秒。Milvus 存的是完整对话文本的向量，用来做长期语义检索。Redis 到 Milvus 的写入是异步的，通过线程池 run_in_executor 扔到后台，用户不用等。另外我还做了一个热点探测——同一个 query 如果一小时内被问了两次以上，完整的回答就直接缓存到 Redis，下次直接拿，不用再走一遍完整的检索流程。

总结下核心思路就是两个"混合"——检索层混合稀疏和稠密做到精准+语义兼顾，记忆层混合 Redis 和 Milvus 做到快速+深度兼顾。评估层用 LLM 评价 LLM 形成质量闭环，工作流层用 LangGraph 的图编排模式把十几个步骤串起来并支持人工兜底。

---

## 5分钟精简版

我这个项目是一个多模态 RAG 系统，解决的核心问题是"用户看完冗长的 PDF 之后，能用自然语言精准搜到答案，图文一起返回"。整个系统分两条线：离线入库和在线问答。

离线这边，PDF 进来先用 Dots.OCR 做解析——它底层是一个视觉语言模型直接看页面输出 Markdown，不挑 PDF 格式，扫描件还是数字文档都一样处理。切分策略用的是 MarkdownHeaderTextSplitter 按标题层级切，碰上没有标题的文档就降级到 SemanticChunker 按语义相似度切，两道防线保证不会切出巨型 chunk。图片我用 qwen3-vl-plus 生成一段中文描述替代文件路径存入 text 字段，这样图片知识也能被文本检索命中。向量化做的是混合索引：稠密向量走 embedding API，稀疏向量不用自己编码，Milvus 内置的 BM25 Function 自动从 text 生成，两个结果通过 WeightedRanker 加权融合——精确编号靠 BM25 的字符串匹配，同义改写靠稠密向量的语义理解。

在线这边用 LangGraph StateGraph 编排了十几个节点。一条 query 进来先查 Redis 记忆——有历史知识直接检索，没有才走 LLM 决策。LLM 绑定了上下文检索工具，系统提示词强制它查资料而不是凭内身知识回答。工具内部还嵌了一层 RAGAS ContextRelevance 评估，检索结果不相关直接清空。最终回答生成后走 ResponseRelevancy 评估——特意用另一个模型 gpt-4o-mini 来评 qwen3-vl-plus 的回答，避免自己评自己的偏差。低于 0.7 分触发人工审核中断，被拒了就上互联网搜索兜底。

记忆做了热冷分层：Redis 存结构化轻量数据，读写不到一毫秒；Milvus 存完整对话的向量用于语义检索。写入走异步线程池不阻塞响应，还做了热点探测——同一个 query 一小时内被问两次以上就直接缓存到 Redis。

总结就是两个"混合"：检索层混合稀疏和稠密，记忆层混合 Redis 和 Milvus，再叠加一层 LLM 评估形成质量闭环。

---

## 3分钟速述版

我这个多模态 RAG 系统分两条线。离线入库这边，PDF 进来先用 Dots.OCR 做解析——它底层是视觉语言模型直接看页面输出 Markdown，不挑 PDF 格式，表格公式都能结构化保留。切分做了两道防线：首选 MarkdownHeaderTextSplitter 按标题层级切，没有标题的文档降级 SemanticChunker 按语义相似度切。图片用 qwen3-vl-plus 结合前后文生成中文描述替代文件路径存入 text 字段，这样图片知识也能被文本检索命中。向量化做混合索引：稠密向量走 embedding API 管语义匹配，稀疏向量靠 Milvus 内置 BM25 Function 自动生成管精确字符串匹配，WeightedRanker 等权融合——编号类查询靠稀疏，同义改写类靠稠密，互补盲区。

在线这条线用 LangGraph StateGraph 编排了十几个节点。query 进来先走 memory_recall_node 查 Redis 有无历史记住的相关知识，有就直接跳到知识库检索，没有才走 LLM 决策。first_chatbot 绑了 search_context 工具，系统提示词强制它查资料而不是凭自身知识回答。检索之后我在工具内部嵌了一层 RAGAS ContextRelevance 评估——召回的上下文和 query 不相关直接清空，不让错的上下文进生成环节。回答生成后再过 ResponseRelevancy 校验——评估用 gpt-4o-mini，生成用 qwen3-vl-plus，两个模型解耦避免自己评自己。低于 0.7 分触发 interrupt_before 暂停，人工审核 approve 就返回、rejected 就走智谱 AI 互联网搜索兜底。

记忆做了热冷分层：Redis 存结构化轻量数据，读写不到一毫秒；Milvus 存完整对话的向量做长期语义检索。写入走 `run_in_executor` 异步线程池不阻塞用户响应，还做了热点探测——同一 query 一小时内被问两次以上直接缓存完整回答到 Redis。核心思路就是两个"混合"：检索混合稀疏稠密互补盲区，记忆混合 Redis Milvus 互补速度与深度。
