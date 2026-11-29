# Stage 6：Redis分层记忆系统

> 🟡 **P1 重点** — Agent 记忆系统是核心组件，但面试深度通常不如 RAG 检索和评估。重点读 一(短长期分离设计)和四(高频数据优化)。场景题16/17/18都是中频好题。
>
> **对应源码**：[graph/memory.py](https://d:/my_project/Multimodal_RAG/graph/memory.py) ｜ [graph/redis_workflow.py](https://d:/my_project/Multimodal_RAG/graph/redis_workflow.py) ｜ [graph/save_context.py](https://d:/my_project/Multimodal_RAG/graph/save_context.py)
> **关键词**：Redis、短期记忆、长期记忆、知识事实、高频探测、异步写入

---

## 一、短-长期记忆分离设计

### 1.1 为什么需要两层

```
┌─────────────────────────────────────────────────────┐
│                    Redis（短期记忆）                  │
│  ┌───────────────┐  ┌─────────────┐  ┌────────────┐│
│  │ conversation  │  │ knowledge   │  │ qa_records  ││
│  │ (对话历史)     │  │ _facts      │  │ (问答记录)   ││
│  │ List: rpush   │  │ (知识事实)   │  │ List: rpush ││
│  │ 最近20条       │  │ Hash: hset  │  │ 最近50条    ││
│  └───────────────┘  └─────────────┘  └────────────┘│
│                                                      │
│  特点：低延迟(<1ms)、结构化、轻量化（只存摘要/关键词）   │
└─────────────────────────────────────────────────────┘
                         ↕ 异步写入
┌─────────────────────────────────────────────────────┐
│                  Milvus（长期记忆）                    │
│  ┌─────────────────────────────────────────────────┐│
│  │ t_context_collection: 完整对话 + dense/sparse向量 ││
│  │ 特点：高容量、支持ANN检索、向量化存储              ││
│  └─────────────────────────────────────────────────┘│
└─────────────────────────────────────────────────────┘
```

**核心设计原则**：Redis存"索引"（轻量化摘要），Milvus存"全文"（向量化内容）。

### 1.2 三种记忆类型

#### 对话历史（conversation）

```python
# memory.py
def store_conversation(self, user_id, role, content, session_id=None):
    key = f"conversation:{user_id}"
    message = {
        "role": role,
        "content": content,
        "timestamp": datetime.now().isoformat(),
        "session_id": session_id,
    }
    self.redis_client.rpush(key, json.dumps(message, ensure_ascii=False))
```

数据结构：Redis List，rpush追加。读取时用 `lrange(key, -20, -1)` 取最近20条。

#### 知识事实（knowledge_facts）

```python
def store_knowledge_fact(self, user_id, topic, fact, source=None):
    key = f"knowledge_facts:{user_id}"
    fact_data = {"topic": topic, "fact": fact, "source": source, "timestamp": ...}
    self.redis_client.hset(key, topic, json.dumps(fact_data))
```

数据结构：Redis Hash。topic作为field，同一topic新事实会覆盖旧事实（去重）。

#### 问答记录（qa_records）

```python
def store_qa_record(self, user_id, question, answer, evaluate_score, user_feedback, sources):
    key = f"qa_records:{user_id}"
    record = {"question": question, "answer": answer, "evaluate_score": ..., ...}
    self.redis_client.rpush(key, json.dumps(record))
```

数据结构：Redis List。保留评估分数和用户反馈，用于后续分析。

---

## 二、记忆的读写时机

### 2.1 读：检索前回忆

```python
# graph/workflow.py: memory_recall_node()
def memory_recall_node(state):
    recalled_facts = memory.recall_relevant_facts(user_id, input_text)
    # recall_relevant_facts内部用简单的query分词做关键词匹配
    return {'recalled_facts': recalled_facts, 'facts_recall_success': len(recalled_facts) > 0}
```

**匹配策略**（见 `recall_relevant_facts`）：
- 把query按空格分词 → 检查每个词是否出现在topic或fact文本中
- 任一query词匹配 → 认为相关

**当前局限**：纯字符串匹配，没有embedding检索，召回率有限。改进方向是用embedding做语义匹配。

### 2.2 写：流程结束存储

```python
# graph/workflow.py: memory_store_node()
def memory_store_node(state):
    # 1. 存最近2条对话
    for msg in messages[-2:]:
        memory.store_conversation(...)

    # 2. 存前3条检索结果的知识事实
    for doc in context_retrieved[:3]:
        key = text[:50]
        memory.store_knowledge_fact(...)

    # 3. 存问答记录（含评估分数+用户反馈）
    memory.store_qa_record(...)

    return {'knowledge_stored': True, 'qa_record_saved': True}
```

**标记位设计**：`knowledge_stored` 和 `qa_record_saved` 防止重复存储。State在图中流转，如果节点被重复执行（如中断恢复），标记位确保不重复写入。

---

## 三、长期记忆：异步多线程写入Milvus

### 3.1 为什么异步

```python
# graph/save_context.py
class OptimizedMilvusAsyncWriter:
    async def async_insert(self, context_text, user, message_type):
        data = {
            "context_text": context_text,
            "user": user,
            "timestamp": int(time.time() * 1000),
            "context_dense": self._get_dense_vector(context_text)  # 同步生成embedding
        }
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(thread_pool, self._sync_insert, data)  # 异步插入
```

同步插入Milvus需要网络IO（连远程Milvus服务器 `8.130.182.72:19530`），耗时可能数百ms。异步化后用户不需要等待写入完成。

### 3.2 单例模式

```python
_milvus_writer_instance = None
def get_milvus_writer():
    global _milvus_writer_instance
    if _milvus_writer_instance is None:
        _milvus_writer_instance = OptimizedMilvusAsyncWriter(...)
    return _milvus_writer_instance
```

全局唯一写入器，复用线程池（`max_workers=5`），避免重复创建连接。

---

## 四、高频数据优化（Redis工作流独有）

```python
# graph/redis_workflow.py
def generate_hot_key(user_query, context_text):
    core = context_text[:200].strip()
    return hashlib.md5(f"hot:{user_query}:{core}".encode()).hexdigest()

def is_high_frequency(key, ttl=3600):
    count = redis_client.incr(key)
    if count == 1:
        redis_client.expire(key, ttl)
    return count >= 2  # 1小时内被问到2次以上 → 热点

def cache_hot_data_to_redis(key, context_text, user, message_type, ttl=3600):
    redis_client.hset(key + "_data", mapping={...})
    redis_client.expire(key + "_data", ttl)
```

**逻辑**：同一query+相似context被访问≥2次/小时，缓存完整对话到Redis，下次直接从Redis取，避免Milvus检索。

---

## 五、核心知识点速查表

| 概念 | 一句话解释 |
|------|-----------|
| 短期记忆 | Redis结构化存储，低延迟(<1ms)，存摘要/关键词 |
| 长期记忆 | Milvus向量化存储，支持语义检索，存完整内容 |
| Hash存储 | Redis Hash，field=topic，自动去重 |
| 异步写入 | `run_in_executor` 不阻塞主线程写入Milvus |
| 热key探测 | incr计数+expire，1小时内>=2次视为热点 |
| 标记位 | `knowledge_stored`等布尔位防止重复存储 |

---

## 六、场景题

### 场景题 16：记忆检索升级

> 当前 `recall_relevant_facts()` 用字符串分词匹配，准确率低。比如用户之前问过"Flink的Checkpoint机制"，现在问"Flink怎么保证故障恢复"，字符串匹配找不到"Checkpoint"→"故障恢复"的关联。
>
> 请设计一个基于embedding的语义记忆检索方案，替换当前的字符串匹配。你需要考虑：
> 1. 知识事实存的时候要不要改数据结构？
> 2. 检索时embedding的开销怎么控制？
> 3. 怎么保证检索速度不超过50ms？

---

### 场景题 17：记忆衰减策略

> 当前所有知识事实永久保存。一段时间后发现：
> - 老事实（存储30天+）可能已经过时（如Flink版本更新后配置项变了）
> - Redis内存占用持续增长
>
> 设计一个记忆衰减/过期策略：
> 1. 如何给每条事实标记"新鲜度"？
> 2. 过时事实是直接删除还是标记但降低优先级？
> 3. Redis内存满了怎么办（假设你没开LRU淘汰）？

---

### 场景题 18：多用户记忆隔离

> 一个用户问过"Flink的state.backend配置"，另一个用户也在问同一问题。当前每个用户独立存储，第二个用户无法直接复用第一个用户的记忆。
>
> 如何设计"跨用户共享知识库记忆"的同时，保证各用户的私密对话不被泄露？请设计具体的key结构和访问控制策略。

---

## 七、场景题答案

### 答案 16：基于embedding的语义记忆检索

**核心思路：把知识事实从"Redis Hash + 字符串匹配"升级为"Milvus向量检索 + 语义匹配"。**

**1. 存储结构改造。** 当前知识事实存在Redis Hash中，key是topic的字符串，检索靠关键词匹配。改造后，每条知识事实在存储时同时计算embedding向量（用text-embedding-v4），一起写入一个专门的小型Milvus collection（本质上可以复用已有的t_context_collection的设计模式）。单用户的知识事实数量通常<500条，ANN检索延迟极低。

**2. 检索开销控制。** 每次检索的延迟构成是：query embedding计算（DashScope API约100ms）+ Milvus ANN检索（<10ms）= 总计约110ms。如果100ms的API延迟不可接受，有几个方向：一是批量化——攒多用户的query一起发embedding请求；二是换成本地部署的embedding模型（如BGE-small），延迟降到<5ms但需要GPU资源。

**3. 50ms内的极限优化。** 如果必须在50ms内完成，用两级缓存：L1是Redis缓存最近事实的embedding向量（把text-embedding-v4的向量存在Redis中），检索时计算query embedding后在Redis内存中做cosine相似度比对（<500条事实的cosine计算<5ms）。L1 miss时才回退L2 Milvus（这事很少发生，因为用户的知识事实量不大）。这里的最大瓶颈仍然是query embedding计算的API延迟——解决这个才能突破50ms。

---

### 答案 17：记忆衰减策略

**核心原则：不直接删除，而是降权——让"老且不活跃"的记忆自然沉到检索结果的底部。**

**1. 新鲜度模型的维度**：
- 年龄：创建多久了。线性衰减——刚创建的1.0分，30天后降到0分
- 闲置时间：最后一次被访问（召回）是什么时候。超过14天没被触碰，衰减加速（乘以0.5）
- 访问次数：被成功召回并用于回答的次数。用对数函数拉平——被访问1次和100次的差距不大（对数增长），避免少数热门事实垄断

**2. 综合评分**：`时间分数 + 访问加成`，总分0.0-1.0。召回时按分数排序，<0.2的直接不召回。这样"过时的Flink配置参数"自然被新版本的配置信息挤出Top-K。

**3. Redis内存管理**：当单用户的事实数量超过上限（如200条），触发淘汰：计算所有事实的分数，按分数排序，把低分事实迁移到Milvus长期存储（归档），在Redis中删除。这本质上是"热数据（Redis）+ 冷数据（Milvus）"的分层存储，不是直接丢弃。

**重要补充**：对于"Flink版本号变了配置项名称也跟着变"这种场景，光靠时间衰减不够——旧事实可能因为被频繁访问而分数很高。需要配合"事实版本标记"：当检测到同一topic的新事实和旧事实语义矛盾时，自动降低旧事实的分数。

---

### 答案 18：多用户记忆隔离

**核心设计：三层结构——公共知识库、共享记忆层、私有记忆层。**

**公共知识库（Milvus）**：存的是从文档解析的知识，如"Flink的Checkpoint机制"。所有用户查询时都检索这个公共库，不存在隔离问题。这一层现在就有。

**共享记忆层（Redis）**：存的是用户通过RAG问答"验证过"的知识事实。比如用户A问了"state.backend怎么配置"，回答被approve了，这个知识点就被mark为"经过验证的事实"，存入共享层。用户B问同类问题时可以直接复用，不再绕道LLM+检索。关键保护：共享记忆只存"可公开的知识事实"，不存任何用户私密对话内容。同时记录`verified_by`字段，追溯哪些用户验证过这个事实（用于去伪存真——多人验证的事实比单人验证的权重高）。

**私有记忆层（Redis）**：存的是用户个人的对话偏好、私密配置、企业特定信息。"我司的state.backend配置是rocksdb"这类信息绝对不能进入共享层。私有层用`user_id`做key命名空间隔离，和共享层物理隔离——检索时先查共享，再查私有，私有结果在相同topic下覆盖共享结果。

**安全边界**：三层之间的边界是——"是不是公开知识"作为能否进入共享层的判断条件。实现上，存储前可以用一个轻量分类（正则匹配敏感信息模式如IP地址、密码、token等），标记为疑似私密信息，默认进入私有层。

---
