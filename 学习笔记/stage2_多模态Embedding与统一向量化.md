# Stage 2：多模态Embedding与统一向量化

> 🟡 **P1 重点** — Embedding 选型和速率控制是 RAG 基础功。重点读 一(Any2Any原理)、三(速率控制)、四(模型分工)；二(base64管线)可略读。
>
> **对应源码**：[utils/embeddings_utils.py](https://d:/my_project/Multimodal_RAG/utils/embeddings_utils.py) ｜ [my_llm.py](https://d:/my_project/Multimodal_RAG/my_llm.py)
> **关键词**：DashScope、multimodal-embedding-v1、Any2Any、速率控制、429重试

---

## 一、Any2Any 跨模态检索的原理

### 1.1 核心问题

传统检索：
- 文本搜文本 ✓
- 图片搜图片 ✗（需要单独训练图片特征提取器）
- 文本搜图片 ✗（文本和图片在不同向量空间）

Any2Any的目标：**文本、图片、图文对 → 同一个1024维向量空间**，在这个空间里：
- `cosine_similarity(embed("有界流示意图"), embed(有界流图片))` 很高
- `cosine_similarity(embed(架构图), embed("Flink架构"))` 也很高

### 1.2 multimodal-embedding-v1 的三种输入模式

```python
# 模式1：纯文本
input_data = [{"text": "有界流和无界流的区别"}]

# 模式2：纯图片（本地文件 → base64）
api_img, store_path = image_to_base64("flink_arch.png")
input_data = [{"image": api_img}]  # api_img = "data:image/png;base64,iVBO..."

# 模式3：图文对（图片+描述联合编码）
input_data = [{"image": img_base64, "text": "Flink任务提交流程图"}]
```

模式3是你项目中实际使用的：`process_item_with_guard()` 中，如果item同时有 `image_path` 和 `text`（图片描述），就用图文对模式。

### 1.3 统一向量空间的关键

DashScope内部是**双塔模型**：
- **Image Tower**：ViT编码图片 → 1024维
- **Text Tower**：BERT-like编码文本 → 1024维
- **对比学习训练**：让匹配的图文对向量接近，不匹配的远离

所以你存进去的向量和检索query的向量在同一个空间，可以直接算cosine距离。

---

## 二、图片Base64处理管线

```python
# utils/embeddings_utils.py
def normalize_image(img: str) -> Tuple[str, str]:
    if low.startswith("http://") or low.startswith("https://"):
        # URL: HEAD请求检查可达性和大小
        head = requests.head(raw, timeout=5, allow_redirects=True)
        size = int(head.headers.get("Content-Length") or 0)
        if size > MAX_IMAGE_BYTES:  # > 3MB直接跳过
            return "", ""
        return raw, raw

    if os.path.isfile(raw):
        return image_to_base64(raw)  # 本地文件 → base64
```

**为什么限制3MB**：DashScope API对单张图片有大小限制，超限会直接报错。用HEAD请求预检，避免无效调用浪费配额。

---

## 三、生产级速率控制

### 3.1 固定窗口限流器

```python
class FixedWindowRateLimiter:
    def acquire(self):
        now = time.monotonic()
        elapsed = now - self.window_start
        if elapsed >= self.window_seconds:  # 超过60s，新窗口开始
            self.window_start = now
            self.count = 0
        if self.count >= self.limit:        # 本窗口满了
            sleep_sec = self.window_seconds - elapsed
            time.sleep(sleep_sec)           # 等窗口重置
            self.window_start = time.monotonic()
            self.count = 0
        self.count += 1
```

**调用时机**：每次 `call_dashscope_once()` 的第一步就是 `limiter.acquire()`。

### 3.2 429重试 + 指数退避

```python
# milvus_db/db_operator.py
while True:
    result = process_item_with_guard(item.copy())
    if result.get("dense"):     # 成功获取到embedding
        break
    attempts += 1
    if attempts > MAX_429_RETRIES:  # 最多5次
        break
    backoff = BASE_BACKOFF * (2 ** (attempts - 1)) * (0.8 + random.random() * 0.4)
    time.sleep(backoff)
```

**指数退避公式**：
```
第1次重试：2.0 × 2⁰ × (0.8~1.2) ≈ 1.6~2.4s
第2次重试：2.0 × 2¹ × (0.8~1.2) ≈ 3.2~4.8s
第3次重试：2.0 × 2² × (0.8~1.2) ≈ 6.4~9.6s
```

**为什么要加随机因子 `(0.8 + random.random() * 0.4)`**：防止多个并发请求在完全相同的间隔重试，再次同时触发429（"thundering herd"问题）。

---

## 四、两个Embedding模型的分工

| 模型 | 使用位置 | 用途 |
|------|---------|------|
| `multimodal-embedding-v1` | `process_item_with_guard()` | 入库时：将文本/图片/图文对转为1024维向量存Milvus |
| `multimodal-embedding-v1` | `call_dashscope_once()` (检索时) | 检索时：将query转为同空间向量 |
| `text-embedding-v4` | `my_llm.py: embedding` | RAGAS评估、SemanticChunker内部计算句子相似度 |

**为什么评估用 text-embedding-v4 而不是 multimodal**：评估只涉及文本（query vs context），text-embedding-v4便宜且快；multimodal-embedding-v1 更贵，仅用在需要图文对齐的场景。

---

## 五、核心知识点速查表

| 概念 | 一句话解释 |
|------|-----------|
| 双塔模型 | Image Tower + Text Tower，输出在同一向量空间 |
| 图文对嵌入 | 图片+描述联合编码，实现"以文搜图" |
| 固定窗口限流 | 60s内最多120次API调用，超过则sleep |
| 指数退避 | 重试间隔 = 基础时间 × 2^重试次数 |
| 随机抖动 | 退避时间加随机因子，避免惊群效应 |
| HEAD预检 | HTTP HEAD请求提前检查图片大小，避免无效调用 |

---

## 六、场景题

### 场景题 4：embedding模型迁移

> 公司决定把 `multimodal-embedding-v1` 换成本地部署的 `CLIP-ViT-L/14`。CLIP输出的向量维度是768维。
>
> 问题：
> 1. 现有Milvus中1024维的数据怎么处理？
> 2. 换模型后，要不要重新入库所有数据，还是可以共存？
> 3. 如何设计迁移方案，做到"不停服切换"？

---

### 场景题 5：速率限制器升级

> 当前 `FixedWindowRateLimiter` 有个问题：如果刚好在窗口边界，前0.1秒发了60个请求，窗口重置后0.1秒又发了60个请求，那120ms内实际发了120个请求，远超120/min的限制。这叫"边界突发"问题。
>
> 请设计一个滑动窗口限流器（Sliding Window）替代方案，说明核心数据结构和算法。

---

### 场景题 6：base64性能问题

> 产品经理反馈：上传一张500MB的高清设计图纸，embedding调用耗时30s+。排查发现是 `image_to_base64()` 阶段，对500MB图片读文件+base64编码就需要8秒，再加上网络传输，总时间超30s。
>
> 你能想出至少两个优化方向吗？需要考虑图片质量和embedding精度的trade-off。

---

## 七、场景题答案

### 答案 4：embedding模型迁移

**1. 现有1024维数据怎么处理？**

必须全量重新入库。根本原因是不同embedding模型的向量空间不兼容——CLIP和DashScope是不同团队用不同数据训练的，即使你强行把1024维截断到768维或补零，同一张图在两个模型中的向量坐标完全不同。就像把北京坐标系的地图坐标直接标在上海地图上，距离关系是乱的。

**2. 能不能新旧共存？**

技术上可以通过创建两个collection实现过渡期共存——新数据写入新collection（768维），检索时先查新库，结果不足再回退查旧库。但这本质上是过渡方案，维护两套schema和检索逻辑的成本会持续累积，检索延迟也会因为两次查询而增加。只适合1-2周的迁移窗口。

**3. 不停服切换方案**

三阶段灰度迁移：

**Phase 1（双写）**：所有新入库数据同时写入旧collection和新collection。检索流量仍然全部走旧collection，用户无感知。同时启动后台批量任务，把存量数据用CLIP重编码写入新collection。这个过程可能需要数小时到一天，但全在后台跑，不影响服务。

**Phase 2（灰度切流）**：用一个流量路由层，按百分比逐步把检索请求导向新collection。从5%开始，对比新旧结果的差异率、用户反馈、检索延迟。如果没有明显退化，逐步加到20%→50%→100%。路由层需要支持新collection结果不足时自动回退旧collection的兜底逻辑。

**Phase 3（下线旧库）**：全量切到新collection后，旧collection保留一周作为只读备份。确认没有需要回滚的问题后再删除。

**关键风险点**：新旧模型的检索结果排序可能不同。灰度期间同一个query走不同collection返回不同结果，用户能感知。建议在灰度初期对返回结果做diff分析，如果排序差异>30%，暂缓切换并排查。

---

### 答案 5：滑动窗口限流器

**问题本质**：固定窗口的"边界突发"是因为窗口之间是离散的——上一个窗口的最后一毫秒和下一个窗口的第一毫秒之间没有关联，系统只看到"当前窗口内60次未超标"。

**滑动窗口的核心思想**：任何时候只看"过去N秒内的请求次数"，窗口是连续滑动的，没有边界概念。

**单机实现思路**：用一个时间戳队列（如`collections.deque`）。每次请求来，先把队列中超过窗口时间的记录清掉，然后检查队列长度——如果小于limit就放行并把当前时间戳入队，否则拒绝。这个操作是O(n)的（清理过期记录），但因为队列长度受limit限制，实际耗时极低。

**分布式实现思路**：如果多个服务实例共享限流配额，需要用Redis。用Redis的Sorted Set（ZSET），member存请求的唯一ID（如uuid），score存时间戳。每次请求时，用`ZREMRANGEBYSCORE`删掉窗口外的记录，用`ZCARD`看当前窗口内有多少条。如果在limit内，用`ZADD`加入当前请求。这三个操作用pipeline打包成原子操作，避免并发竞争。

**滑动窗口 vs 固定窗口**：固定窗口的边界问题在滑动窗口中完全不存在——因为"过去60秒"这个时间段在每一毫秒都是不同的，不存在"上一窗口末尾+下一窗口开头"的叠加效应。代价是实现稍复杂，且分布式环境下对Redis有依赖。

---

### 答案 6：base64性能问题

**方案一：服务端压缩resize。** 核心思路是"先缩小再编码"——embedding模型的输入尺寸通常在1024px以内（多模态模型内部会resize），所以500MB原图的细节在embedding阶段本来就会被丢弃。可以先在服务端用PIL把图片等比缩放到最长边2048px，再转JPEG（quality 85）压缩。这个操作通常把500MB降到5MB以内，base64编码时间从8秒降到<100ms。trade-off很轻微：文字细节在极端缩小后可能略微模糊，但对embedding的语义向量影响很小——模型本来就不依赖像素级细节。

**方案二：URL直传代替base64。** 很多embedding API不只是接受base64，也支持直接传图片URL。如果能把图片先上传到OSS，然后把OSS URL传给API，就省掉了"base64编码+大体积HTTP body传输"两个开销。代价是多了一步OSS上传，但如果图片本身已经存在服务器上，或者你的服务本身就有文件存储，这个方案几乎没有额外成本。DashScope的multimodal-embedding-v1支持这种方式。

**方案三：异步流水线。** 前两个方案解决的是实际耗时，这个方案解决的是用户感知耗时。上传大图后立即返回"图片分析中"，后台异步做压缩+编码+embedding，完成后通过WebSocket推送给前端。用户不需要盯着白屏等30秒。但需要注意：这个方案本身没有减少实际耗时，如果并发大图多了，后端的处理队列可能积压。

**推荐组合**：方案一（压缩）+ 方案二（URL直传）减少实际耗时，方案三作为用户体验兜底。三者不互斥。

---
