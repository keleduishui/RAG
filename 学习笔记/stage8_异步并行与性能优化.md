# Stage 8：异步并行与性能优化

> 🔴 **P0 必读** — 生产环境必备，"P99延迟怎么优化"是高频题。重点读 一(并发模型)、三(优化技术汇总)、场景题22(长尾延迟)和23(线程池耗尽)。场景题24(PDF解析)可跳过。
>
> **对应源码**：[graph/save_context.py](https://d:/my_project/Multimodal_RAG/graph/save_context.py) ｜ [dots_ocr/parser.py](https://d:/my_project/Multimodal_RAG/dots_ocr/parser.py) ｜ [utils/embeddings_utils.py](https://d:/my_project/Multimodal_RAG/utils/embeddings_utils.py)
> **关键词**：asyncio、ThreadPoolExecutor、run_in_executor、Python GIL、单例模式

---

## 一、Python并发的三种模型

### 1.1 你的项目同时用了两种

```
┌─────────────────────────────────────────────────┐
│              asyncio（协程）                      │
│  ┌───────────┐  ┌───────────┐  ┌────────────┐  │
│  │ execute_  │  │ async def │  │ asyncio.   │  │
│  │ graph()   │  │ __call__  │  │ gather()   │  │
│  │ (async)   │  │ (ToolNode)│  │ (并行工具)  │  │
│  └───────────┘  └───────────┘  └────────────┘  │
│                                                  │
│  适用：IO密集型、不需要CPU长时间计算的场景         │
└─────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────┐
│         ThreadPoolExecutor（线程池）              │
│  ┌─────────────────┐  ┌──────────────────────┐  │
│  │ PDF解析          │  │ Milvus异步写入         │  │
│  │ ThreadPool(32)   │  │ run_in_executor(池,  │  │
│  │ pool.imap_       │  │   _sync_insert)      │  │
│  │ unordered()      │  │ max_workers=5        │  │
│  └─────────────────┘  └──────────────────────┘  │
│                                                  │
│  适用：需要多核CPU、调C扩展/阻塞IO的场景         │
└─────────────────────────────────────────────────┘
```

### 1.2 为什么PDF解析用线程池而不是asyncio

```python
# dots_ocr/parser.py
with ThreadPool(num_thread) as pool:   # 32线程
    for result in pool.imap_unordered(_execute_task, tasks):
        results.append(result)
        pbar.update(1)
```

`inference_with_vllm()` 底层调 `requests.post()`（同步HTTP），如果全用asyncio会被阻塞。线程池让每个线程独立阻塞，32页并行发送请求。

**Python GIL的影响**：HTTP请求大部分时间在等待网络IO，此时GIL释放，其他线程可以运行。所以32线程在网络IO密集场景下效率很高。

### 1.3 为什么Milvus写入用 `run_in_executor`

```python
# graph/save_context.py
async def async_insert(self, context_text, user, message_type):
    # ...
    loop = asyncio.get_event_loop()
    await loop.run_in_executor(thread_pool, self._sync_insert, data)
```

`_sync_insert` 调 `client.insert()`（pymilvus 同步API），如果在asyncio协程里直接调用，会阻塞整个事件循环。`run_in_executor` 把它丢到线程池执行，主协程不阻塞。

---

## 二、asyncio.gather 并行工具调用

```python
# graph/search_node.py: SearchContextToolNode.__call__()
tasks = []
for tool_call in message.tool_calls:
    task = self.tools_by_name[tool_call["name"]].ainvoke({...})
    tasks.append((tool_call, task))

# 并行执行所有工具调用（核心）
tool_results = await asyncio.gather(*[task for _, task in tasks])
```

**场景**：LLM一次发起了2个tool_calls → `search_context("Flink配置")` 和 `search_context("Flink checkpoint")` → 两个检索并行执行，总耗时 = max(单次耗时)，而不是累加。

---

## 三、项目中的性能优化技术汇总

### 3.1 索引层面

| 优化项 | 技术 | 效果 |
|--------|------|------|
| 稀疏倒排索引剪枝 | DAAT_MAXSCORE + drop_ratio_search=0.2 | 忽略低权重词，减少扫描量 |
| 稠密索引自动优化 | AUTOINDEX（HNSW） | 根据数据量自动调M和efConstruction |
| 混合检索并行执行 | 稀疏+稠密同时检索 | 总耗时 = max(单路耗时) |

### 3.2 请求层面

| 优化项 | 技术 | 效果 |
|--------|------|------|
| 速率控制 | 固定窗口限流 + 指数退避 | 避免429，充分利用配额 |
| 图片预检 | HEAD请求检查大小 | 超大图片提前跳过 |
| API合并 | 图文对embedding一次调用 | 减少API调用次数 |

### 3.3 数据层面

| 优化项 | 技术 | 效果 |
|--------|------|------|
| 热key缓存 | Redis incr计数 + hset缓存 | 高频查询避免重复Milvus检索 |
| 异步写入 | ThreadPool + run_in_executor | 不阻塞用户响应 |
| 标记位防重 | knowledge_stored / qa_record_saved | 中断恢复不重复写入 |
| 单例线程池 | 全局_milvus_writer_instance | 复用线程，避免频繁创建销毁 |

---

## 四、核心知识点速查表

| 概念 | 一句话解释 |
|------|-----------|
| asyncio.gather | 并行执行多个协程，等待全部完成 |
| run_in_executor | 把同步阻塞函数丢到线程池执行，主协程await不阻塞 |
| ThreadPoolExecutor | 预创建线程池，复用线程，避免频繁创建销毁 |
| Python GIL | 全局解释器锁，CPU密集任务用多进程，IO密集用多线程 |
| 单例模式 | 全局唯一实例，复用连接和线程池 |
| imap_unordered | 线程池的无序map，先完成的先返回 |

---

## 五、场景题

### 场景题 22：长尾延迟排查

> P99检索延迟突然从200ms飙升到2s。排查发现是 `asyncio.gather` 中有一个 `search_context` 调用特别慢。但同样的query，单独测试时很快。
>
> 分析：
> 1. 为什么 `asyncio.gather` 中的慢任务会影响整体延迟？
> 2. 如何给单个tool调用加超时？写出关键代码。
> 3. 超时后应该怎么处理？（直接丢弃该结果 vs 用默认值 vs 重试）

---

### 场景题 23：线程池耗尽

> `OptimizedMilvusAsyncWriter` 的线程池 `max_workers=5`。某天大量用户同时提问，5个线程全被Milvus写入占用。此时新的写入请求会怎样？如何优雅地处理线程池耗尽？
>
> 请设计一个方案，包括：队列、拒绝策略、监控告警。

---

### 场景题 24：PDF解析的并行粒度

> 当前PDF解析是页级并行（32线程，每页一个线程）。但遇到一份PDF：500页，其中490页是纯文字（解析很快），10页有大图（解析很慢）。这10个慢页面拖慢了整体完成时间，因为 `imap_unordered` 虽然不阻塞，但主线程要等所有页面完成才算完成。
>
> 如何改进？提示：考虑分治策略——先把页面分为"快页"和"慢页"，分别用不同线程池处理。

---

## 六、场景题答案

### 答案 22：长尾延迟排查

**1. 为什么asyncio.gather中慢任务影响整体延迟？**

`asyncio.gather` 的语义是"等待所有协程完成"。即使9个任务都在1ms内完成，只要1个任务耗时2s，`gather` 的返回时间就是2s。这不是 asyncio 的 bug，而是你的业务逻辑要求的——你需要所有 tool 的结果来构造完整的 ToolMessage 列表返回给 LLM，少一个都不行。

**2. 给单个tool调用加超时**：

核心工具从 `asyncio.gather` 换成 `asyncio.wait`——`gather` 不支持超时，`wait` 支持 `timeout` 参数。`wait` 返回两个集合：`done`（已完成的任务）和 `pending`（超时未完成的任务）。对于 done 的任务直接取结果；对于 pending 的任务，调用 cancel() 取消它们，然后向结果列表中注入一个"超时占位"的默认返回值。

一个重要的实现细节：并发任务列表中每个 task 的 identity 需要保留——因为返回的 done/pending 集合是无序的，你需要在构造 ToolMessage 时能把"哪个 tool_call 对应哪个结果"对号入座。建议用一个 dict 维护 tool_call_id 到 task 的映射关系，而不是依赖列表下标。

**3. 超时后的处理策略**：

| 策略 | 适用场景 | 当前场景选择 |
|------|---------|------------|
| 直接丢弃 | 该tool结果不是必需的 | 不适合——检索结果是LLM回答的关键输入 |
| 返回默认值 | 有合理的fallback | 适合——返回"检索超时，请重试或换个方式提问"，LLM可以基于此告知用户 |
| 自动重试 | 网络抖动导致的偶发超时 | 可以组合——重试1次（间隔100ms），仍超时再用默认值 |

对于检索工具超时的场景，LLM 收到"检索超时"的占位 ToolMessage 后有三种自然反应：用自身训练知识尝试回答、告知用户"抱歉检索超时，我基于已有知识为你回答"、建议用户缩小 query 范围重新提问。三种都比直接异常崩溃要好。

**进阶优化方向**：引入"部分结果可用"策略。不必等所有工具全部完成——如果 LLM 发起了3个 tool_calls，其中2个在50ms内返回，1个超时了。可以把已完成的2个结果先返回，超时的那个用占位值填充。LLM 至少能基于部分检索结果生成质量尚可的回答。

---

### 答案 23：线程池耗尽

**问题本质**：ThreadPoolExecutor 的默认任务队列是无界的（一个无限长的 FIFO 队列）。5个线程全忙时，第6个任务进入队列等待，第1000个也进入队列等待。没有反压机制——生产者（业务请求）速率超过消费者（Milvus写入）速率时，内存中堆积大量待写入任务，最终可能 OOM。

**完整方案由三部分组成**：

**一、有界队列 + 计数器。** 维护一个 pending_count 计数器和 queue_size 上限（如100）。每次提交任务前用锁检查——如果 pending_count 达到上限，触发拒绝策略；否则递增计数器，任务完成后在 finally 块中递减。这本质上是把 ThreadPoolExecutor 内置的无界队列替换为自维护的有界队列。

**二、拒绝策略选择。** "丢弃最旧"——扔掉队头最早的任务。选择这个策略的原因：Milvus 写入的是对话历史和上下文，新的对话比旧的对话更有价值（旧对话可能已经被之前的请求写入了）。如果场景是金融交易日志，那就应该选"阻塞等待"——因为每条数据都不能丢。不同业务场景选择不同策略，这是需要业务判断的设计决策。

**三、监控告警。** 暴露三个指标：pending_count（当前排队数）、dropped_count（累计丢弃数）、usage_ratio（排队数/容量上限）。监控告警阈值分两级——usage_ratio > 0.7 发预警（队列即将满载），dropped_count 增长 > 0 发告警（有数据丢失）。告警通道可以用钉钉/飞书 Webhook 或 Prometheus + Grafana。

**重要补充**：有界队列解决的是"生产>消费"时的内存保护问题，但如果长期生产>消费，即使有界队列也会持续丢数据。根本解决办法是提高消费速度——比如把 Milvus 写入改为批量模式（攒10条写一次，减少网络往返），或者增加 max_workers（但要确认 Milvus 服务端能否承受更高并发）。

---

### 答案 24：PDF解析的并行粒度

**问题本质**：所有页面扔进同一个线程池，无论页面复杂度如何，大家排队抢占同一批线程。10个大图页面（处理慢）占住线程后，490个轻量页面被堵在队列里。即使轻量页面只需要0.1秒处理，也得等大图页面释放线程。这就是"头等舱旅客被堵在经济舱通道"的问题。

**改进方案：快速预检 + 双线程池分治。**

**第一步：轻量预检分类。** 在提交到 OCR 处理之前，用极低成本对每页做复杂度评估。评估指标不是像素级分析（那样太慢），而是简单的启发式——图片的像素尺寸（宽×高）作为近似判断。超过阈值（如等效5MB）的判定为"慢页"（大概率包含大图、复杂布局、高DPI扫描），其余为"快页"（纯文字或简单图表）。

**第二步：双线程池分离。** 快页分配大线程池（如48线程），因为快页处理时间短、数量多，大池子保证高吞吐量。慢页分配小线程池（如8线程），因为慢页处理时间长、数量少，小池子避免它们抢占过多线程资源。两个池子同时启动，互不阻塞。

**第三步：结果合并排序。** 两个池子各自输出结果后，按页码排序合并。这里的关键点是——快页池大概率先完成（490页×0.1s=49s 总CPU时间，48线程≈1s 墙钟），慢页池还在跑（10页×5s=50s 总CPU时间，8线程≈6s 墙钟）。用户总等待时间 ≈ max(快页池完成时间, 慢页池完成时间) ≈ 慢页池完成时间，而不是原方案的 (490+10)×平均耗时/32线程。

**为什么不用更精确的分类方法？** 比如先跑一遍轻量 OCR 判断页面复杂度——这相当于把每页处理了两遍，完全不可取。启发式分类的关键是"分类成本 << 处理成本"。像素尺寸判断延迟<0.1ms，而 OCR 处理延迟几百ms，差了3个数量级，这个 tradeoff 很划算。

**如果慢页数量动态变化怎么办？** 比如某份 PDF 有200张大图。双线程池的方案仍然有效——慢页池的8线程处理200页，虽然慢但不会影响快页。如果需要更精细的控制，可以把线程池升级为弹性线程池——根据慢页数量动态调整池大小，但要设上限避免资源耗尽。

---
