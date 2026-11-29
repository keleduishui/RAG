# Stage 7：多模型调度与LLM工程化

> 🔴 **P0 必读** — Tool Calling / Function Calling 是 Agent 基础，面试必问。重点读 二(Tool Binding 全章)。场景题19(死循环)、20(降级)、21(工具选择)全部高频。
>
> **对应源码**：[my_llm.py](https://d:/my_project/Multimodal_RAG/my_llm.py) ｜ [graph/tools.py](https://d:/my_project/Multimodal_RAG/graph/tools.py) ｜ [graph/search_node.py](https://d:/my_project/Multimodal_RAG/graph/search_node.py)
> **关键词**：多模型分工、Tool Binding、Function Calling、ToolNode、Pydantic schema

---

## 一、RAG系统中的模型矩阵

### 1.1 五类模型的分工

```
┌────────────────────────────────────────────────────────────┐
│                      模型调度全景                           │
├──────────────┬─────────────────┬───────────────────────────┤
│ 模型          │ 职责             │ 选型原因                  │
├──────────────┼─────────────────┼───────────────────────────┤
│ qwen3-vl-plus│ 主推理引擎       │ 多模态(文本+图片输入)     │
│ (阿里云)      │ 工具调用         │ Function Calling原生支持  │
│              │ 最终回答生成     │ 中文理解好                │
├──────────────┼─────────────────┼───────────────────────────┤
│ gpt-4o-mini  │ RAGAS评估        │ 成本低(比4o便宜20倍)     │
│ (OpenAI HK)  │ 上下文相关性判断  │ 速度快                    │
│              │                  │ 评估任务无需视觉能力      │
├──────────────┼─────────────────┼───────────────────────────┤
│ Dots.OCR     │ 文档布局解析     │ 自部署数据安全            │
│ (VLLM)       │ PDF→Markdown     │ 工业文档专优             │
├──────────────┼─────────────────┼───────────────────────────┤
│ text-embed   │ 文本向量化       │ 1024维中文好             │
│ -v4 (阿里云) │ 评估embedding    │ 便宜(0.0007元/千token)   │
├──────────────┼─────────────────┼───────────────────────────┤
│ multimodal-  │ 多模态向量化     │ 文本+图片统一向量空间     │
│ embedding-v1 │ Any2Any检索      │ DashScope原生支持         │
├──────────────┼─────────────────┼───────────────────────────┤
│ zhipuai      │ 网络搜索         │ 免费额度                  │
│ web_search   │ 评估不达标fallback│ 中文搜索效果好            │
└──────────────┴─────────────────┴───────────────────────────┘
```

### 1.2 模型切换的工程实践

注意 `my_llm.py` 中有大量被注释掉的模型配置：

```python
# 阿里云千问
# llm = ChatOpenAI(model='qwen3-max', api_key=ALIBABA_API_KEY, ...)

# DeepSeek
# llm = ChatOpenAI(model='deepseek-reasoner', api_key=DEEPSEEK_API_KEY, ...)

# 本地VLLM
# llm = ChatOpenAI(model='qwen3-8b', api_key='xx', base_url=LOCAL_BASE_URL)

# Kimi K2
# llm = ChatOpenAI(model='kimi-k2-0711-preview', api_key=K2_API_KEY, ...)
```

**设计意图**：所有模型通过 `ChatOpenAI` 统一接口访问（OpenAI兼容协议），切换模型只需修改 `model` 参数名，代码逻辑零改动。

---

## 二、Tool Binding 与 Function Calling

### 2.1 @tool 装饰器的魔力

```python
# graph/tools.py
@tool('search_context', parse_docstring=True)
async def search_context(query: str = None, user_name: str = None) -> str:
    """
    根据用户的输入，检索与查询相关的历史上下文信息，然后给出正确的回答。

    Args:
        query: (可选)用户刚刚输入的文本内容。
        user_name: (可选)当前的用户名。

    Returns:
        从历史上下文中检索到的结果。
    """
    ...
```

**`parse_docstring=True`**：LangChain自动解析Google风格的docstring，生成tool的schema：
- 函数名 → tool name
- 参数说明 → JSON Schema的properties描述
- Returns → 返回值描述

### 2.2 LLM如何决定调用哪些工具

```python
# graph/workflow.py
llm_with_tools = multiModal_llm.bind_tools(tools)
system_message = SystemMessage(content="...你必须且只能调用 search_context 工具...")
return {"messages": [llm_with_tools.invoke([*state["messages"], system_message])]}
```

**流程**：
1. `bind_tools(tools)` 把tool的JSON Schema注入到LLM的system prompt
2. LLM推理 → 如果决定需要检索 → 输出 `AIMessage(tool_calls=[{"name": "search_context", "args": {"query": "..."}}])`
3. 不直接输出文本，而是输出"tool_calls"指令

### 2.3 自定义 ToolNode

```python
# graph/search_node.py
class SearchContextToolNode:
    async def __call__(self, inputs: dict):
        # 1. 从最后一条消息提取tool_calls
        message = inputs["messages"][-1]

        # 2. 并行执行所有tool calls
        tasks = []
        for tool_call in message.tool_calls:
            task = self.tools_by_name[tool_call["name"]].ainvoke(
                {'query': ..., 'user_name': ...}
            )
            tasks.append((tool_call, task))

        # 3. asyncio.gather 并行等待
        tool_results = await asyncio.gather(*[task for _, task in tasks])

        # 4. 构造ToolMessage返回
        outputs.append(ToolMessage(content=str(result), name=tool_call["name"], ...))
        return {"messages": outputs}
```

**为什么自定义而不是用LangGraph默认ToolNode**：默认ToolNode是同步的，你的`search_context`工具是async的，需要自定义异步版本。

### 2.4 Pydantic Schema约束

```python
# graph/tools.py
class SearchInput(BaseModel):
    query: str = Field(description='需要搜索的内容或者关键词')

@tool('my_search', args_schema=SearchInput, ...)
def my_search(query: str) -> str:
    ...
```

**作用**：告诉LLM这个工具需要什么格式的参数。LLM会尽量按Field描述生成args。

---

## 三、核心知识点速查表

| 概念 | 一句话解释 |
|------|-----------|
| bind_tools | 把工具schema注入LLM，使LLM能输出tool_calls |
| @tool装饰器 | 自动从函数签名+docstring生成工具schema |
| ToolMessage | LLM工具调用的返回消息，包含tool_call_id关联 |
| tool_calls | AIMessage中LLM的"我要调用这个工具"指令 |
| parse_docstring | 自动解析docstring生成参数描述 |
| args_schema | Pydantic模型定义工具参数的精确格式 |

---

## 四、场景题

### 场景题 19：Tool调用死循环

> 用户query："帮我查一下Flink的配置"。LLM调用了`search_context`，返回"没有找到相关的历史上下文信息"。然后LLM又输出了一次tool_calls，再次调用`search_context`... 形成死循环。
>
> 分析：
> 1. 为什么会死循环？（提示：看workflow的边配置）
> 2. 当前代码中 `route_llm_or_retriever` 的兜底策略是什么？
> 3. 如果兜底策略失效，如何增加最大重试次数限制？

---

### 场景题 20：模型降级策略

> 生产环境 `qwen3-vl-plus` 偶尔超时（>10s）或返回429。你需要设计一个降级策略：
>
> 要求：
> 1. 主模型超时3s后自动切换到备用模型
> 2. 备用模型不要是多模态的（降低成本），但要能处理已有上下文的文本生成
> 3. 降级时要在日志中标记，便于后续分析
>
> 请写出核心代码（伪代码即可）。

---

### 场景题 21：Tool选择歧义

> 现在有3个工具：`search_context`（检索历史上下文）、`retrieve_knowledge`（检索知识库）、`my_search`（网络搜索）。LLM在面对"Flink怎么配置"时，有时选`search_context`，有时选`retrieve_knowledge`，结果质量不稳定。
>
> 如何让LLM更一致地选择工具？有两种思路：
> - A：在system prompt中规定工具选择的优先级和场景
> - B：不要让LLM选，改用程序逻辑路由
>
> 分析A和B的trade-off，并给出你的推荐方案。

---

## 五、场景题答案

### 答案 19：Tool调用死循环

**1. 为什么会死循环？**

死循环的根源在于 LangGraph 的图拓扑中存在"环形回路"——`first_chatbot` → `tools_condition` → `search_context` → 路由回到 `first_chatbot`。每次循环中 LLM 都看到相同的上下文（空检索结果），它认为"我还没完成检索任务"，于是再次发起 tool_calls。这个循环会一直持续，直到达到 LangGraph 的 recursion_limit 才被强制终止。

本质上是**反馈信号缺失**——LLM 看不到它已经尝试过工具调用了，因为 ToolMessage 返回"没有找到相关信息"后，LLM 的反应往往是"换个关键词再试一次"，而不是"接受空结果并自行回答"。

**2. route_llm_or_retriever 的兜底策略**：

检查工具返回的 ToolMessage 内容——如果为空或包含"没有找到"的字样，不把结果送回 LLM 做二次推理，而是直接转向知识库检索（retriever_node）。这个设计思路是对的：当历史上下文没命中时，不浪费时间让 LLM 重新决策，直接走知识库检索路径。但这个兜底只在"工具返回空结果"的场景生效——如果工具返回了部分相关但质量不高的结果，LLM 仍可能进入循环。

**3. 防止死循环的方案**：

**方案A（应用层计数器）**：在 State 中维护一个 tool_call_count 计数器。每次进入工具调用节点时递增，在路由函数中检查——超过阈值（如3次）直接导向 END 或强制让 LLM 基于已有信息回答。这个方案精确但需要改造 State 和多个节点。

**方案B（框架层限制）**：利用 LangGraph 编译时的 recursion_limit 参数，设置一个合理的上限（如25个节点执行步数）。超过后 LangGraph 会抛出 GraphRecursionError，在 execute_graph 层捕获后返回兜底回复。这个方案改动最小，一行配置解决问题，但粒度较粗——不会区分"正常的深度推理"和"异常的死循环"。

**推荐组合**：方案B作为全局兜底（防止任何意外死循环），方案A用于关键循环节点做细粒度控制（早发现早退出，节省 LLM 调用成本）。

---

### 答案 20：模型降级策略

**核心设计思路**：当主模型（qwen3-vl-plus）出现超时或不可用时，自动降级到备用纯文本模型，同时保留"恢复检测"机制——一旦主模型恢复正常，自动切回。

**几个关键设计决策**：

**超时控制**：不在 SDK 层面设置 timeout（SDK 的超时行为不可控且重试逻辑黑盒），而是用 asyncio.wait_for 在外层包装超时。这样做的好处是——超时后你可以精确控制后续行为（降级而不是无脑重试），并且主模型和备用模型的超时时间可以独立配置（主模型3秒，备用模型可以给更长的10秒）。

**消息适配层**：备用模型选纯文本模型（如 qwen3-max 或 gpt-4o-mini），因为降级场景下需要的是低成本和稳定，不需要多模态能力。但主模型收到的消息中可能包含图片（多模态 content list），必须做一层适配——把消息列表中的视觉内容剥离，只保留文本部分拼接后传给备用模型。这个适配是降级策略中最容易被忽略的工程细节。

**状态标记与恢复**：维护一个降级状态标记。每次成功调用主模型后检查——如果之前处于降级模式，记录日志"主模型已恢复"。这个信息有两个用途：一是运维告警（频繁降级说明主模型供应商有问题），二是性能基线（可以算主模型月可用率）。

**日志设计**：每条降级日志需要包含：触发原因（超时 vs 429 vs 其他）、降级到哪个模型、降级时的请求摘要（脱敏后）。降级是"异常事件"，日志越详细，事后排查越容易定位是供应商问题还是自己的 query 特征触发了模型 bug。

**和主模型的衔接**：在 workflow 节点（如 first_chatbot）中使用时，将模型路由器的调用封装为"带 fallback 的调用"，返回结果中附带 model_used 字段写入 State。后续节点可以依据这个字段调整行为——比如备用模型返回的结果可以跳过某些针对多模态的后续处理。

---

### 答案 21：Tool选择歧义

**A和B的trade-off**：

| 维度 | A: Prompt引导 | B: 程序路由 |
|------|-------------|-----------|
| 灵活性 | 高（LLM可理解细微差别） | 低（规则固定） |
| 一致性 | 中（LLM不一定遵守prompt） | 高（规则100%确定） |
| 维护成本 | 低（改prompt即可） | 高（加规则要改代码） |
| 边界case | LLM自行判断 | 需要在规则中覆盖 |
| 延迟 | LLM多次推理 | 快速字符串匹配 |

**推荐方案：A+B混合（程序路由做初筛，LLM做复核）**

核心思想：**程序负责"缩小范围"，LLM负责"在范围内精准选择"**。

具体做法是在 first_chatbot 调用 LLM 之前，先跑一个轻量的规则引擎对 query 做分类——检查是否有近期同类提问（Redis 缓存命中）、query 是否包含技术编号特征（偏知识库检索）、query 是否包含时效性关键词如"最新"（偏网络搜索）、query 是否和当前对话有强延续关系（偏上下文检索）。分类完成后，只把匹配的工具子集 bind 给 LLM，而不是把全部3个工具都暴露。

这样做的好处：LLM 选择空间从"3选1"缩小为"1~2选1"，一致性大幅提升；同时 LLM 仍然保留了语义理解能力——比如 query 中"Flink怎么配置"被路由到只暴露知识库检索，但如果 query 中同时提到了"上周在会议上讨论过"，程序可能判断需要上下文检索，于是暴露两个工具让 LLM 二选一。

**进阶优化**：在日志中记录"程序推荐工具"和"LLM实际选择工具"的差异，积累一段时间后分析——哪些 query 特征导致了程序和 LLM 的判断分歧。这些分歧 case 可以用来迭代优化规则引擎（如果程序判断错了）或者优化 prompt（如果 LLM 选错了）。本质上这是一个"教师-学生"反馈循环。
