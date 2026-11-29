# Stage 5：LangGraph工作流与Human-in-the-Loop

> 🔴 **P0 必读** — Agent/工作流编排是 2025-2026 最热考点。全章精读，尤其是一(StateGraph核心概念)、二(Human-in-the-Loop全章)、三(完整工作流路径)。场景题13(双中断点)和14(超时恢复)是高频题。
>
> **对应源码**：[graph/workflow.py](https://d:/my_project/Multimodal_RAG/graph/workflow.py) ｜ [graph/all_router.py](https://d:/my_project/Multimodal_RAG/graph/all_router.py) ｜ [graph/my_state.py](https://d:/my_project/Multimodal_RAG/graph/my_state.py)
> **关键词**：StateGraph、State、Node、ConditionalEdge、Checkpointer、中断恢复

---

## 一、LangGraph核心概念

### 1.1 StateGraph = 有向图 + 共享状态

```
┌─────────┐    ┌──────────────┐    ┌───────────────┐    ┌──────────┐
│ process │ → │  first_chatbot │ → │ search_context │ → │ retriever │
│ _input  │    └──────────────┘    └───────────────┘    │ _node    │
└─────────┘                                              └──────────┘
     │                                                        │
     │  State = {messages, input_type, context_retrieved,     │
     │           evaluate_score, human_answer, ...}            │
     │                                                        ↓
     │                                                   ┌──────────────┐
     └────────────────────────────────────────────────→ │ third_chatbot │
                                                         └──────────────┘
```

每个节点是一个纯函数，签名是 `(State, Config) -> Dict[str, Any]`。返回的dict会merge回State，下一个节点看到的是更新后的State。

### 1.2 State定义（MultiModalRAGState）

```python
# graph/my_state.py
class MultiModalRAGState(MessagesState):  # 继承MessagesState，自带messages字段
    input_type: Literal["has_text", "only_image"]
    context_retrieved: Optional[List[Dict[str, str]]]
    images_retrieved: Optional[List[str]]
    evaluate_score: Optional[float]
    human_answer: Optional[str] = 'rejected'
    recalled_facts: Optional[List[Dict]]
    # ... 更多字段
```

**MessagesState继承**：LangGraph内置类型，自动管理 `messages` 列表（HumanMessage、AIMessage、ToolMessage），节点的返回字典如果包含 `"messages"` key，会自动append而不是覆盖。

### 1.3 条件边（ConditionalEdge）

```python
# graph/all_router.py
def route_human_node(state: MultiModalRAGState):
    if state.get('evaluate_score') >= 0.7:
        return END      # 质量达标，直接结束
    return 'human_approval'  # 不达标，送人工审核

# graph/workflow.py 注册条件边
builder.add_conditional_edges('evaluate_node', route_human_node,
    {"human_approval": "human_approval", END: END})
```

条件边本质是一个 **switch语句**：路由函数返回字符串 → Graph引擎匹配到目标节点。

---

## 二、Human-in-the-Loop 机制详解

### 2.1 静态中断（interrupt_before）

```python
# graph/workflow.py
graph = builder.compile(
    checkpointer=checkpointer,
    store=store,
    interrupt_before=['human_approval']  # ← 静态中断点
)
```

**interrupt_before**：每次执行到 `human_approval` 节点**之前**自动暂停。状态被checkpointer持久化，等待外部恢复。

### 2.2 中断检测与恢复

```python
# graph/workflow.py: execute_graph()
async def execute_graph(user_input: str) -> str:
    current_state = graph.get_state(config)  # 检查当前是否处于中断状态
    if current_state.next:   # .next不为空 → 有中断，等待恢复
        update_state(user_input, config)     # 更新human_answer
        async for chunk in graph.astream(None, config, stream_mode='values'):
            ...  # 从中断点继续执行
    else:                    # 正常流程
        ...
```

**关键判断**：`current_state.next`。如果图正常结束，`.next` 为空tuple `()`；如果停在中断点，`.next` 包含下一个待执行的节点名。

### 2.3 update_state 的意义

```python
def update_state(user_answer, config):
    if user_answer == 'approve':
        new_message = "approve"
    else:
        new_message = "rejected"
    graph.update_state(
        config=config,
        values={'human_answer': new_message}
    )
```

`graph.update_state()` 在中断期间修改State中的 `human_answer` 字段，然后 `graph.astream(None, config)` 从中断点继续执行。注意传 `None` 表示"没有新输入，直接用现有State继续"。

### 2.4 审批流转

```
human_approval节点
       ↓
route_human_approval_node 检查 human_answer
       ├─ "approve" → END（回答被认可，返回用户）
       └─ "rejected" → fourth_chatbot
                         → web_search_node（网络搜索）
                         → fourth_chatbot（基于搜索结果重新生成回答）
                         → END
```

"rejected"路径相当于一个**fallback策略**：知识库不行 → 人工不认可 → 搜索引擎兜底。

---

## 三、完整工作流路径（逐节点走读）

```
1. START
      ↓
2. process_input        → 解析输入类型，提取文本+图片
      ↓
3. memory_recall_node   → 从Redis回忆历史知识事实
      ↓ (route_memory_recall)
   ├─ 有记忆/纯图片 → 4b. retriever_node（跳过LLM决策）
   └─ 无记忆 → 4a. first_chatbot
                    ↓
              5. search_context（检索历史上下文）
                    ↓ (route_llm_or_retriever)
                 ├─ 有结果 → 6a. second_chatbot
                 └─ 无结果 → 6b. retriever_node
                                ↓
              7. memory_store_node（存储对话/知识/QA记录）
                                ↓
              8. third_chatbot（综合生成最终回答）
                                ↓
              9. evaluate_node（RAGAS评估）
                                ↓ (route_evaluate_node)
                 ├─ 纯图片 → END（RAGAS不支持多模态评估）
                 └─ 有文本 → 继续
                                ↓ (route_human_node)
                 ├─ score >= 0.7 → END
                 └─ score < 0.7 → 10. human_approval（中断！）
                                    ↓ (route_human_approval_node)
                       ├─ approve → END
                       └─ rejected → 11. fourth_chatbot
                                       → 12. web_search_node
                                       → 回到11
```

---

## 四、核心知识点速查表

| 概念 | 一句话解释 |
|------|-----------|
| State | 图中流转的共享数据对象，节点返回dict来更新它 |
| Node | 纯函数节点，`(State, Config) → Dict[partial_state]` |
| ConditionalEdge | 动态路由：路由函数返回的字符串决定下一节点 |
| Checkpointer | 持久化State的组件，支持中断恢复 |
| interrupt_before | 在指定节点前自动暂停（静态中断） |
| get_state().next | 判断当前是否处于中断状态的依据 |
| update_state() | 中断期间修改State的方法 |

---

## 五、场景题

### 场景题 13：双中断点设计

> 当前只有一个中断点 `human_approval`。产品经理提出新需求：
> - 当用户query涉及"安全配置"时，在检索前也要中断，人工确认query意图后再继续
> - 当query涉及"性能调优"时，不中断
>
> 请设计这个逻辑：
> 1. State中需要新增什么字段？
> 2. 在哪里插入新的中断点？
> 3. 如何根据query内容动态决定是否中断？（LangGraph的`interrupt_before`是静态的）

---

### 场景题 14：超时恢复

> 某次人工审核节点中断后，审核人员请假了，中断状态一直挂着。用户等了30分钟没收到回复。
>
> 如何设计一个中断超时机制？思路提示：考虑在 `graph.get_state(config)` 后检查中断挂起的时长，超过N分钟后自动按"approve"或"rejected"处理。

---

### 场景题 15：并发中断

> 两个用户同时在 `human_approval` 节点中断。当前用 `config = {"configurable": {"thread_id": session_id}}` 隔离不同会话。
>
> 验证：如果两个用户的中断都挂起，`graph.get_state(config)` 能否正确区分为两人各自的状态？如果不能，怎么修改？

---

## 六、场景题答案

### 答案 13：双中断点设计

**核心矛盾**：`interrupt_before` 是静态配置——"到达某节点前一定中断"。你的需求是动态的——"只在query涉及安全配置时才中断"。

**State新增字段**：增加两个布尔标记——`require_security_review`（是否需要安全审核，在process_input中判断）和 `security_review_approved`（审核是否通过，由外部update_state注入）。

**方案A（推荐）：条件路由绕过。** 新增一个"分发节点"（本身不做任何事，纯粹的路由跳板）。分发节点上的条件路由函数检查`require_security_review`——如果为true，走向security_review节点（触发了interrupt_before，暂停）；如果为false，直接绕过中断点，走向下一个正常节点。这样就实现了"动态决定是否中断"，而不需要修改interrupt_before的静态配置。这个方案的理解关键是：不是让中断变动态，而是让"是否走到中断节点"变动态。

**方案B：用interrupt()函数。** LangGraph提供了`interrupt()`函数，可以在节点内部动态触发中断。与interrupt_before不同，`interrupt()`只在运行时代码执行到它时才生效。如果`require_security_review`为false，security_review节点可以直接return跳过而不调用interrupt()。但有一个重要注意事项：用interrupt()恢复时，LangGraph会从START重新执行所有节点直到interrupt()位置——这意味着前面的节点都会被重复执行。因此process_input等上游节点必须是幂等的（重复执行不会产生副作用如重复写入）。

**安全审核人员的操作**：审核query意图后，如果是误匹配（"token过期"只是概念性提问），通过update_state注入`security_review_approved=True`恢复工作流。

---

### 答案 14：超时恢复

**核心思路**：在中断挂起时记录时间戳，通过外部机制定期检查挂起时长，超时自动处理。

**单实例方案**：在`execute_graph`中包装超时逻辑。获取state后，从checkpointer存储的metadata中读取中断挂起的时间戳，计算已挂起时长。如果超过阈值（如30分钟），自动执行"超时策略"——保守做法是自动approve（等于认可当前回答并返回用户），激进做法是自动reject（触发网络搜索重新生成）。选择保守还是激进取决于业务场景：智能制造场景中，宁可保留一个可能不太好的回答，也不要自动触发网络搜索引入不可信的外部信息。

**分布式方案（推荐生产）**：利用Redis的key过期机制。创建中断时，在Redis中设置一个key（`SETEX pending_approval:{thread_id} 1800 "1"`，1800秒=30分钟），同时用Redis的keyspace notification订阅过期事件。当key到期触发回调时，自动执行update_state+恢复工作流。这个方案的优势是不需要额外的定时轮询任务，Redis的过期机制本身保证了时效性。

**给用户的反馈**：超时自动处理后，需要通过消息告知用户"您的请求因审核超时已自动处理"，避免用户困惑为什么突然收到了回复。

---

### 答案 15：并发中断

**能正确隔离。** 隔离机制依赖于LangGraph Checkpointer的key设计。

Checkpointer（无论是InMemorySaver还是RedisSaver）内部是一个键值存储，**键就是`config["configurable"]["thread_id"]`**。每个用户会话创建时生成独立的UUID作为thread_id，不同thread_id在存储中对应不同的键，状态完全隔离。

**验证逻辑**：你的项目中`session_id = str(uuid.uuid4())`，每个执行上下文有一个独立的session_id。用户A和用户B有不同的session_id，对应Checkpointer中不同的存储位置。`graph.get_state(config)` 根据thread_id从存储中取出对应状态，两人互不影响。

**生产环境注意点**：如果服务多实例部署，Checkpointer必须指向共享存储（如所有实例连接同一个Redis），否则中断在第一台机器上挂着，用户刷新页面后请求被路由到第二台机器，第二台机器找不到中断状态。你的项目用`RedisSaver`替代`InMemorySaver`时已经解决了这个问题——Redis是共享的。

**还需要确保的**：thread_id的UUID生成必须真正做到全局唯一，不能在多实例部署下发生碰撞。标准UUID v4的碰撞概率已经极低（2^122分之一），实际使用中不需要额外处理。

---
