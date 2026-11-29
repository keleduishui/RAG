# Stage 4：RAGAS评估体系与质量闭环

> 🔴 **P0 必读** — "大模型应用怎么保证回答质量"是面试必问题。全章精读，尤其是二(两层评估架构)和三(阈值设置依据)。场景题10(评估延迟)和11(评估偏差)是高频题。
>
> **对应源码**：[evaluate/evaluate_self.py](https://d:/my_project/Multimodal_RAG/evaluate/evaluate_self.py) ｜ [graph/evaluate_node.py](https://d:/my_project/Multimodal_RAG/graph/evaluate_node.py)
> **关键词**：RAGAS、ContextRelevance、ResponseRelevancy、两层评估、SingleTurnSample

---

## 一、RAG系统的"质量无感知"问题

传统RAG开发中，开发者在本地跑几条case看结果，觉得不错就上线。但实际效果可能是：
- 检索回来了"看起来相关"但实际答非所问的上下文
- LLM生成了流畅但包含幻觉的回答
- 用户默默忍受低质量回答，不反馈

RAGAS（RAG Assessment）的做法：**用LLM评估LLM**，把评估指标量化、自动化，融入工作流形成闭环。

---

## 二、你的两层评估体系

### 2.1 架构图

```
知识库检索结果
      ↓
  【第1层】ContextRelevance
  评估：检索到的上下文和query相关度
  时机：search_context 工具内部
      ↓  score < 1.0? → 清空检索结果
      ↓  score >= 1.0? → 继续
      
LLM生成回答
      ↓
  【第2层】ResponseRelevancy  
  评估：回答和query+上下文的一致性
  时机：evaluate_node
      ↓  score < 0.7? → Human-in-the-loop
      ↓  score >= 0.7? → 直接返回
```

### 2.2 第1层：ContextRelevance（上下文相关性）

```python
# evaluate/evaluate_self.py
async def evaluate_context(self, question: str, contexts: List[str]) -> float:
    sample = SingleTurnSample(
        user_input=question,
        retrieved_contexts=contexts,
    )
    scorer = ContextRelevance(llm=self.evaluator_llm)
    return await scorer.single_turn_ascore(sample)
```

**打分标准**：
| 分数 | 含义 | 例子 |
|------|------|------|
| 0 | 完全不相关 | query="Flink配置"，context="Spark调优指南" |
| 1 | 部分相关 | query="Flink Checkpoint配置"，context="Flink概述（未涉及Checkpoint）" |
| 2 | 完全相关 | query="Flink Checkpoint配置"，context="Checkpoint的interval和timeout参数" |

**你当前过滤阈值**：`score < 1.0` → 清空上下文。这意味着要求"至少部分相关"，很严格。

### 2.3 第2层：ResponseRelevancy（回答相关性）

```python
# evaluate/evaluate_self.py
async def evaluate_answer(self, question: str, contexts: List[Dict], response: str) -> float:
    sample = SingleTurnSample(
        user_input=question,
        retrieved_contexts=[context['text'] for context in contexts],
        response=response,
    )
    scorer = ResponseRelevancy(llm=self.evaluator_llm, embeddings=self.evaluator_embeddings)
    return await scorer.single_turn_ascore(sample)
```

**ResponseRelevancy的内部原理**：
1. LLM把response拆成多个独立陈述（claim）
2. 对每个claim，计算它和question+context的语义相似度
3. 如果某个claim在context中找不到支撑，扣除分数（防止幻觉）
4. 最终分数 = 有支撑的claim / 总claim数

**你当前阈值**：`score >= 0.7` → 通过；`< 0.7` → 中断等待人工审核。

### 2.4 评估LLM选型

```python
# graph/evaluate_node.py
evaluator_llm = LangchainLLMWrapper(llm)  # llm = gpt-4o-mini
evaluator_embeddings = LangchainEmbeddingsWrapper(embedding)  # text-embedding-v4
```

**为什么单独用一个LLM做评估**：
- 评估和生成要脱耦，避免"自己评自己"的偏差
- gpt-4o-mini 成本低、速度快，评估任务不需要视觉能力
- 评估是异步的，不影响用户等待回复的体验

---

## 三、评估阈值设置的经验依据

| 阈值 | 效果 | 适用场景 |
|------|------|---------|
| ContextRelevance < 1.0 | 宁可空返回、不返回错误上下文 | 智能制造/医疗等高准确率要求 |
| ResponseRelevancy < 0.5 | 只拦截明显幻觉 | 闲聊机器人 |
| ResponseRelevancy < 0.7 | 拦截部分相关但不够精准的回答 | 你的项目（技术问答） |
| ResponseRelevancy < 0.9 | 只允许高度精确的回答 | 法律/合规问答 |

---

## 四、核心知识点速查表

| 概念 | 一句话解释 |
|------|-----------|
| RAGAS | RAG评估框架，用LLM评估检索和生成质量 |
| SingleTurnSample | 单轮对话评估样本（question + contexts + response） |
| ContextRelevance | 评估检索上下文和query的语义相关性（0-2分） |
| ResponseRelevancy | 评估回答与query+context的一致性，检测幻觉 |
| LangchainLLMWrapper | 把LangChain LLM包装成RAGAS兼容的接口 |
| async单轮评估 | `single_turn_ascore()`，异步不阻塞 |

---

## 五、场景题

### 场景题 10：评估延迟问题

> ContextRelevance评估每次耗时约800ms，加上ResponseRelevancy的600ms，评估总耗时1.4s。用户感觉回复慢了。
>
> 请设计至少两个优化方案，使评估不增加用户感知延迟。提示：考虑当前代码中哪些地方是同步等待评估结果的。

---

### 场景题 11：评估LLM偏差

> 你发现用gpt-4o-mini做评估有时会出现"参考答案偏差"——当生成回答和参考答案用词不同但语义相同时，被错误地打低分。例如：
> - Context: "Flink的容错依赖Checkpoint机制"
> - Answer: "Flink通过Checkpointing实现故障恢复" → 被打0.5分（评估LLM认为"容错"≠"故障恢复"）
>
> 如何缓解这种偏差？至少给出两种方法。

---

### 场景题 12：评估阈值的AB测试

> 你怀疑当前 `evaluate_score >= 0.7` 的阈值是否最优。想做一个AB测试：
> - A组：阈值0.7（当前）
> - B组：阈值0.5
>
> 请设计这个AB测试方案，包括：分流策略、数据收集、评估指标、最终决策依据。

---

## 六、场景题答案

### 答案 10：评估延迟问题

**核心矛盾**：评估需要LLM推理（几百ms），但用户期望即时回复。关键是要把"评估"从"用户等待路径"中剥离。

**方案一：先返回后评估。** 生成回答后立即返回给用户，同时把评估任务丢到后台异步执行。评估分数只是写入日志，不影响当前请求的返回。这是最直接的解耦方式——用户感知延迟 = 生成延迟（不含评估）。代价是这次请求的评估结果不参与本次的质量控制（不会触发Human-in-the-loop），只能用于事后分析和模型优化。

**方案二：流式输出期间并行评估。** 在生成流式输出token的同时，启动评估协程。两个任务并行——生成任务完成后立即推送给用户，评估任务稍后完成。如果评估不达标，可以在流结束后追加一条"系统提示"（如"检测到回答可能不够准确，正在为您优化..."），然后触发interrupt。这个方案兼顾了即时响应和质量控制，但实现复杂度最高。

**方案三：采样评估。** 不是每次请求都评估，而是按比例采样（如10%）。被采样的请求走完整的评估+质量控制路径，不被采样的请求直接返回。对用户来说，90%的请求没有评估延迟。采样策略可以用session_id哈希保证同一用户的一致性体验。当通过采样发现整体质量下降时，再临时提高评估频率。

**推荐**：方案一作为基线（改造最小），配合方案三做质量监控（降低评估成本）。只有在质量要求极高的场景才上方案二。

---

### 答案 11：评估LLM偏差

**问题本质**：评估LLM的语义理解粒度比实际需要的更"粗糙"——它把字面差异当成语义差异，没有理解技术语境下的同义性。

**方法一：Few-shot校准。** 在传给RAGAS的评估prompt中增加校准示例（通过RAGAS的自定义prompt机制）。给出2-3对"字面不同但语义等价"的例子，告诉评估LLM这些应该给高分。本质上是在评估LLM的上下文中建立"技术同义词表"，教会它在特定领域内的语义等价判断标准。这个方法改动最小，直接用RAGAS的prompt定制能力，不需要额外模型。

**方法二：双评估+一致性校验。** 用两个不同的评估模型（如gpt-4o-mini + qwen-turbo）分别独立评估同一份回答。如果两个模型的分数差异>0.3，说明这个case有歧义，标记为"需要人工判断"而不是直接信任任一模型的分数。如果两个模型分数接近，取均值。这个方案的原理是：两个不同训练数据的模型不太可能犯同样的偏差错误——如果一个模型误判了，另一个大概率不误判，分歧就会被检测到。

**方法三：评估置信度。** 修改RAGAS的prompt，让评估LLM在输出评分的同时输出置信度（如"我对这个评分的确信程度是80%"）。低置信度的评估结果降权或不采用。但这个方法有个隐含问题：LLM对自己判断的置信度估计本身也可能不准——它可能理所当然地给错误判断打高置信度。

**推荐组合**：方法一（低成本快速见效）+ 方法二只在采样到的请求上开启（控制成本）。

---

### 答案 12：评估阈值的AB测试

**分流策略**：用user_id哈希取模做稳定分流，不要随机分流。原因：同一用户应该始终在同一组，否则用户这次看到回答直接返回（B组，阈值低），下次又被要求人工审核（A组，阈值高），体验割裂。同时按用户维度分组也方便后续做per-user的指标分析。

**数据收集维度**：
- 基础指标：每组请求量、人工触发率、用户approve/reject比例
- 效率指标：端到端P50/P99延迟（含人工等待时间）、人工审核员工作量（每小时处理多少条）
- 质量指标（最关键）：每周从B组自动通过的case中随机抽50条，人工标注是否确实存在错误。这是golden truth，用来验证"降低阈值是否导致低质量回答流出"

**决策逻辑**：如果B组bad_case率相比A组没有显著上升（≤1.2倍），且B组的净通过率（自动通过+人工approve）显著高于A组（如15%+），说明降低阈值得到了明显的效率收益而没有明显质量损失，应切换到0.5。如果bad_case率显著上升，维持0.7。如果结果模糊（有收益但质量也有一定下降），折中取0.6再跑一轮。

**运行周期**：至少1周，确保每组收集到≥1000个有效样本（尤其是触发人工审核的样本），统计上才有说服力。

---
