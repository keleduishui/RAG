# Stage 1：多模态文档解析与预处理（OCR + SemanticChunker）

> 🟢 **P2 选读** — LLM App Dev 面试几乎不考 OCR 部署和 PDF 解析。仅 SemanticChunker 概念和场景题2（表格合并）有通用价值，其余可跳过。
>
> **对应源码**：[dots_ocr/](https://d:/my_project/Multimodal_RAG/dots_ocr/) ｜ [splitters/](https://d:/my_project/Multimodal_RAG/splitters/)
> **关键词**：Dots.OCR、VLLM部署、章节分块、SemanticChunker、跨页段落合并

---

## 一、传统OCR在工业场景的三大痛点

### 1.1 乱序问题

传统OCR（Tesseract/PaddleOCR）按"先上后下、先左后右"的规则排列文本块。对于下面这种双栏论文排版：

```
┌──────────────────────────────────┐
│  标题（通栏）                      │
├────────────────┬─────────────────┤
│ 左栏第1段      │  右栏第1段       │
│ 左栏第2段      │  右栏第2段       │
│ 左栏配图       │  右栏第3段       │
├────────────────┴─────────────────┤
│  总结（通栏）                      │
└──────────────────────────────────┘
```

传统OCR的输出可能是："左栏第1段 → 右栏第1段 → 左栏第2段 → 右栏第2段 → ..."，完全打乱了阅读顺序。**Dots.OCR的做法**：视觉大模型一次性理解整页布局，直接输出"标题 → 左栏→ 右栏→ 总结"的正确阅读顺序。

### 1.2 表格和公式识别差

传统OCR把表格识别成零散的文本行，丢失行列结构。Dots.OCR用prompt指定输出格式为Markdown，表格自动转为`| col1 | col2 |`的MD表格语法。

### 1.3 跨页段落断裂

这是最隐蔽的问题。一段话从第3页末尾延续到第4页开头，传统OCR按页处理，这句话就被切成两块独立文本，后续检索时语义不完整。

---

## 二、Dots.OCR 部署架构

```
┌──────────────┐     OpenAI兼容API      ┌─────────────────┐
│  parser.py   │ ──────────────────────→ │  VLLM Server     │
│  (客户端)     │  /v1/chat/completions   │  (AutoDL GPU)    │
│              │ ←────────────────────── │  port: 6006      │
│  ThreadPool  │     JSON/Markdown        │  model: dots_ocr │
│  多线程并行    │                         └─────────────────┘
└──────────────┘
```

**关键参数理解：**

| 参数 | 值 | 为什么 |
|------|-----|--------|
| `temperature` | 0.1 | OCR是确定性任务，需要稳定输出，低温度减少随机性 |
| `max_completion_tokens` | 16384 | 复杂页面（多图、多表）输出可能很长，要留足空间 |
| `num_thread` | 32 | PDF页之间无依赖，可并行处理 |
| `dpi` | 200 | 平衡清晰度和处理速度 |
| `no_fitz_preprocess` | True | 这个项目用的是已经扫描好的PDF，不需要PyMuPDF再预处理 |

**调用链路（源码走读）：**

```
main.py: upload_pdf → parse_pdf
  → dots_ocr/parser.py: do_parse()
    → DotsOCRParser.__init__()   # 初始化VLLM连接参数
    → DotsOCRParser.parse_file() # 自动识别PDF/图片
      → parse_pdf(input_path)    # PDF分支
        → load_images_from_pdf() # 每页转图片
        → ThreadPool(32线程)     # 并行
          → _parse_single_image() # 核心：传图+VLLM推理
            → fetch_image()      # 图像resize到合适尺寸
            → smart_resize()     # 智能调整宽高
            → get_prompt()       # 根据prompt_mode生成prompt
            → inference_with_vllm() # 调OpenAI兼容API
            → post_process_output() # 解析JSON → layout cells
            → layoutjson2md()    # layout数据 → Markdown
```

---

## 三、章节分块 + SemanticChunker 两层策略

这是你独立设计的核心策略，解决"跨页割裂"问题。

### 3.1 第一层：结构分块（MarkdownHeaderTextSplitter）

```python
# splitters/splitter_md.py
self.headers_to_split_on = [
    ("#", "Header 1"),     # 一级标题（章节）
    ("##", "Header 2"),    # 二级标题
    ("###", "Header 3"),   # 三级标题
]
self.text_splitter = MarkdownHeaderTextSplitter(self.headers_to_split_on)
```

**工作原理**：扫描MD文件中的 `#` `##` `###` 标记，在标题边界处切分文本。切分后每个chunk自带标题元数据（Header 1/2/3）。

**为什么这样设计**：工业文档（技术手册、设计规范）有明确的章节结构，按标题切分天然保持了章节的语义完整性。

### 3.2 标题层级继承（add_title_hierarchy）

```python
# splitters/splitter_md.py: add_title_hierarchy()
current_titles = {1: "", 2: "", 3: ""}
for doc in documents:
    for level in range(1, 4):
        header_key = f'Header {level}'
        if header_key in new_metadata:
            current_titles[level] = new_metadata[header_key]  # 更新当前层级
            for lower_level in range(level + 1, 4):
                current_titles[lower_level] = ""              # 重置子层级
```

**场景**：第4页只有 `### 3.1.2 子标题`，没有 `## 第三章`。标题继承机制会自动补全 `Header 2 = "第三章"`，保证每个chunk都知道自己属于哪个章节。这样跨页的内容，也能通过"章节归属"找到上下文。

### 3.3 第二层：语义分块（SemanticChunker）

```python
self.semantic_splitter = SemanticChunker(
    embedding, breakpoint_threshold_type="percentile"
)
```

**工作原理**：

```
原文句子序列：
S1 → S2 → S3 → S4 → S5 → S6

1. 对每个句子用embedding模型生成向量
2. 计算相邻句子向量的余弦距离：
   S1→S2: 0.12   S2→S3: 0.08   S3→S4: 0.45  ← 断层！
   S4→S5: 0.15   S5→S6: 0.11

3. "percentile"模式：取所有距离的90分位数作为阈值
   0.45 > 阈值 → 在S3和S4之间断开
```

**仅对长文本启用**（`if len(d.page_content) > self.text_chunk_size`），短文本直接用结构分块结果，避免过度分割。

### 3.4 图片上下文注入

```python
# milvus_db/db_operator.py: generate_image_description()
def generate_image_description(data_list):
    for index, item in enumerate(data_list):
        if item.get('image_path'):
            prev_text, next_text = get_surrounding_text_content(data_list, index)
            # 构建prompt：前文 + 图片 + 后文
            response = multiModal_llm.invoke([...])
            item['text'] = response.content  # 用多模态LLM描述图片
```

**为什么重要**：图片本身无法被文本query检索。通过多模态LLM生成的描述文本，图片也能参与"以文搜图"。

---

## 四、核心知识点速查表

| 概念 | 一句话解释 |
|------|-----------|
| Dots.OCR | 基于Qwen3-VL的视觉大模型，一步完成"定位+识别+排序" |
| VLLM | 高性能LLM推理引擎，支持OpenAI兼容API |
| MarkdownHeaderTextSplitter | 按H1/H2/H3标题边界切分文档 |
| SemanticChunker | 按embedding空间中断点切分，保持语义完整 |
| percentile断点 | 取相邻句子距离的百分位数作为切分阈值 |
| 标题层级继承 | 把上级标题自动补到子级chunk的metadata中 |
| 图片描述注入 | 多模态LLM结合前后文生成图片文本描述 |

---

## 五、场景题

### 场景题 1：表格断裂

> 你接到一个需求：某个PDF中包含大量跨页的表格（第3页表格的"总计"行在第4页开头）。当前Dots.OCR按页解析，表格被切成两半。怎么解决？

**提示方向**：考虑在`process_md_dir`环节做后处理——检测MD中不完整的表格标记（比如只有`|---|`但前面的表头缺失），合并相邻页面的MD内容。

**请你设计一个方案，说明：**
1. 在哪里插入处理逻辑（哪个文件的哪个函数）
2. 如何判断"表格不完整"
3. 合并策略是什么

---

### 场景题 2：SemanticChunker 阈值调优

> 测试发现 `breakpoint_threshold_type="percentile"` 在你当前的工业文档（技术白皮书，段落之间主题分明）上切得太碎，一个技术要点被切成3个chunk。你有两个选择：
> - A：换成 `"standard_deviation"`
> - B：保持 `percentile`，但调大 `text_chunk_size` 阈值
>
> 选哪个？为什么？如果都不行，还有什么方案？

---

### 场景题 3：OCR准确率突然下降

> 上线后某天，Dots.OCR对某类文档的解析准确率从92%降到78%。排查发现这批文档是手机拍摄的纸质文件，有阴影和倾斜。当前流程直接调 `fetch_image() → inference_with_vllm()`。
>
> 你会怎么处理这种"非标准扫描件"？请给出端到端的处理链。

---

## 六、场景题答案

### 答案 1：表格断裂

**核心思路：在分块之前做跨页合并，本质是"先修复、再分块"。**

**1. 处理时机**

在 `process_md_dir()` 读取完所有MD文件之后、调用 `MarkdownHeaderTextSplitter` 之前插入预处理。这个位置很关键——合并发生在分块之前，因为分块后的chunk已经丢失了"页边界"信息，再想判断跨页就很困难了。

**2. 如何判断表格不完整**

思路是用MD表格的Markdown语法特征做边界检测：
- **开头不完整**：MD内容的最前面几行直接出现了 `|---|---|` 分隔线，但前面没有表头行（`|col1|col2|`），说明这个表格是从上一页延续下来的——上一页已经有表头了，本页只有数据行
- **结尾不完整**：MD内容的最后若干行是表格数据行（包含`|`符号），但后面没有闭合的分隔线或空行作为表格结束标记。表格以数据行直接结束，大概率下面还有续行

用正则匹配 `|` 和 `-` 的模式就能实现判断，不需要复杂逻辑。

**3. 合并策略**

按 `get_sorted_md_files` 的排序遍历相邻两页。如果前一页结尾不完整、后一页开头不完整，就把后一页中从第一个分隔线之后的内容（跳过重复的表头），直接拼接到前一页尾部。合并后跳过当前页，把合并结果作为新的"前一页"继续向后处理。

**需要注意**：这种基于Markdown语法的判断只对Dots.OCR输出的Markdown表格有效。如果OCR把表格识别成了普通文本行（而不是`|xxx|`格式），就需要回到OCR阶段解决——在prompt中强调"表格必须输出Markdown table格式"。

---

### 答案 2：SemanticChunker 阈值调优

**选 B，保持 percentile 但调大 text_chunk_size。**

理由：

- **A（换 standard_deviation）的风险**：标准差断点假设相邻句子的embedding距离呈正态分布。但技术白皮书的段落结构是"段内紧密、段间跳跃"，相似度分布呈双峰——段内距离集中在低值区，段间距离集中在高值区。正态分布假设不成立，标准差阈值可能切得更碎，甚至把同一段落的句子也切开了。
- **B 更可控**：`text_chunk_size` 本质是一个"触发阈值"，只有超过这个长度的chunk才进入语义分割。从1000调到1500-2000，意味着更多中等长度的chunk只经历结构分块（MarkdownHeaderTextSplitter），不触发语义分割。效果是"切分更少、块更大"，直接解决过度切分的问题，而且结果可预测——调节大小你能大致算出受影响chunk的比例。

**如果B还不够**：方案C——把断点类型换成 `interquartile`（四分位距）。IQR对异常值更鲁棒：如果大部分相邻句子距离在0.1-0.3范围内，但有一个极端的0.8（比如插图说明和下一节标题之间），percentile可能被极端值拉高阈值导致不该切的地方没切。IQR只看中间50%数据的分布，受极端值影响小。配合降低断点百分位数（如95分位→85分位），让触发切分更难。

---

### 答案 3：OCR准确率突然下降

**核心思路：在OCR推理前插入一个"图像质量分类+自适应预处理"管线，根据质量自动决定要不要预处理。**

整体处理链分为五个阶段：

**第1步：图像质量检测。** 用拉普拉斯算子算清晰度、HSV空间的V通道算亮度分布、Hough变换检测倾斜角。三项指标分别设定阈值，超出范围的标记对应的问题类型。这一步是轻量级检测，不修改图像。

**第2步：自适应预处理。** 根据检测结果有选择地处理——倾斜就做透视变换纠偏，阴影重就用CLAHE做自适应直方图均衡化（它有局部对比度增强的优势，不像全局均衡化那样会过度提亮亮区），文字模糊就用Otsu二值化增强对比度。注意：预处理只针对有问题的图片，正常的扫描件直接跳过，不引入额外的质量损失。

**第3步：可选超分。** 如果检测到图片分辨率极低（比如手机远距离拍摄的A4纸），用Real-ESRGAN这类超分辨率模型做2x增强。这个步骤很重（GPU推理耗时），所以要有严格的触发条件——比如短边<1000px才触发。

**第4步：OCR推理。** 预处理后的图片送入Dots.OCR，流程不变。

**第5步：置信度校验。** OCR输出的layout cells数量如果异常少（比如一个正常的文档页应该有不少于5个文本块，结果只识别出2个），说明即使预处理后质量仍然不足。这种情况标记为低置信度，走人工审核队列，而不是把不可靠的结果入库。

**插入位置**：在 `_parse_single_image()` 的 `fetch_image()` 之前。也可以抽象成一个独立的 `ImageQualityPipeline` 类放在 `image_utils.py` 中，便于后续其他OCR场景复用。

---
