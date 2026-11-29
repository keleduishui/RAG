# Stage 9：前端工程化（React + TypeScript + MUI）

> 🟢 **P2 选读** — 纯前端内容，LLM App Dev 面试不考（除非全栈岗）。场景题25(流式输出状态机)有一定通用性，其余可跳过。
>
> **对应源码**：[frontend/](https://d:/my_project/Multimodal_RAG/frontend/)
> **关键词**：React、TypeScript、Material-UI、Vite、状态管理、流式输出

---

## 一、技术栈概览

```
frontend/
├── src/
│   ├── App.tsx                    # 根组件：ThemeProvider + CssBaseline
│   ├── main.tsx                   # 入口：ReactDOM.createRoot
│   ├── components/
│   │   └── ChatInterface.tsx      # 聊天主界面（核心）
│   ├── services/
│   │   └── api.ts                 # 后端API封装
│   └── type/
│       └── index.ts               # TypeScript类型定义
├── vite.config.ts                 # Vite构建配置
├── tsconfig.json                  # TypeScript配置
└── package.json                   # 依赖管理
```

---

## 二、Material-UI 主题系统

```typescript
// App.tsx
const theme = createTheme({
  palette: {
    primary: { main: '#2196f3' },     // 蓝色系（主色调）
    secondary: { main: '#ff9800' },    // 橙色系（强调色）
  },
  typography: {
    fontFamily: '"Roboto", "Helvetica", "Arial", sans-serif',
  },
});

function App() {
  return (
    <ThemeProvider theme={theme}>
      <CssBaseline />           {/* 全局CSS Reset */}
      <ChatInterface />
    </ThemeProvider>
  );
}
```

**设计意图**：
- `ThemeProvider`：全局注入主题，子组件通过 `sx` prop 或 `useTheme()` hook 访问
- `CssBaseline`：MUI的CSS reset，统一不同浏览器的默认样式

---

## 三、ChatInterface 组件职责分析

虽然我们没有完整的 `ChatInterface.tsx` 源码，但从项目的Gradio版本（`graph/workflow_gradio.py`）可以推断前端的职责：

| 职责 | 实现方式 |
|------|---------|
| 消息展示 | 对话气泡列表，支持Markdown渲染 + 图片显示 |
| 多模态输入 | 文本框 + 图片上传按钮 |
| 流式输出 | SSE / WebSocket 流式显示LLM输出 |
| 人工审批 | 显示待审批内容 + approve/reject按钮 |
| 状态管理 | 对话状态、等待状态、错误状态 |

---

## 四、API层设计

```typescript
// services/api.ts（推断设计）
interface ApiService {
  // 发送消息（流式）
  sendMessage(query: string, image?: File): AsyncGenerator<string>;

  // 获取对话历史
  getHistory(sessionId: string): Promise<Message[]>;

  // 人工审批
  submitApproval(sessionId: string, decision: 'approve' | 'reject'): Promise<void>;
}
```

**与后端工作流的对接**：
- 新消息 → `POST /chat` → `execute_graph()` 
- 人工审批 → `POST /approve` → `update_state()` → `graph.astream(None, config)`
- 流式响应 → SSE → `async for chunk in graph.astream(...)`

---

## 五、Vite构建配置

```typescript
// vite.config.ts
export default defineConfig({
  plugins: [react()],
  server: {
    port: 3000,
    proxy: {
      '/api': {
        target: 'http://localhost:8000',
        changeOrigin: true,
      }
    }
  }
})
```

**为什么用Vite**：开发服务器秒启动（ES原生模块，不打包），HMR热更新，比Webpack快一个数量级。

---

## 六、核心知识点速查表

| 概念 | 一句话解释 |
|------|-----------|
| ThemeProvider | MUI主题注入，子组件自动继承主题变量 |
| CssBaseline | 全局CSS Reset，统一浏览器默认样式 |
| createTheme | 定义色板、字体等全局样式变量 |
| tsconfig.json | TypeScript编译选项（strict模式、路径别名等） |
| Vite proxy | 开发时API代理，避免跨域问题 |

---

## 七、场景题

### 场景题 25：流式输出与人工中断的UI交互

> 当前工作流中，大部分请求直接返回结果，少数请求在 `human_approval` 节点中断。设计ChatInterface的UI交互：
>
> 1. 流式输出时，UI如何展示"打字中"的动画？
> 2. 突然中断进入人工审批时，UI如何切换状态（从"接收中"→"等待审批"）？
> 3. 用户点击approve/reject后，如何恢复流式输出或触发网络搜索重跑？
>
> 请画出状态机图，标注每个状态和转换条件。

---

### 场景题 26：Markdown + 图片混合渲染

> LLM返回的Markdown中混合了图片引用：`![架构图](flink_arch.png)`。前端需要：
> 1. 把Markdown正确渲染为HTML（代码块高亮、表格等）
> 2. 把本地图片路径 `flink_arch.png` 替换为实际可访问的URL
> 3. 支持图片点击放大
>
> 请选择合适的技术栈（react-markdown / markdown-it / 其他），并说明图片路径转换方案。

---

### 场景题 27：多模态输入组件

> 用户需要同时输入文本和上传图片。设计一个"图文混合输入"组件：
> - 支持文本输入框 + 图片拖拽/粘贴
> - 图片上传后在输入框内显示缩略图
> - 发送时文本和图片一起提交（对应后端的 `text&image_path` 格式）
>
> 请描述组件的数据结构和关键的事件处理逻辑。

---

## 八、场景题答案

### 答案 25：流式输出与人工中断的UI交互

**状态机图**：

```
                    ┌─────────────┐
        页面加载 →  │   空闲态    │
                    └──────┬──────┘
                           │ 用户发送消息
                           ↓
                    ┌─────────────┐
                    │   流式接收   │ ← SSE onmessage 逐token更新UI
                    │  (typing..) │
                    └──────┬──────┘
                           │
              ┌────────────┼────────────┐
              │ stream_end              │ interrupt_signal
              ↓                         ↓
       ┌─────────────┐          ┌─────────────┐
       │   完成态     │          │  等待审批态  │
       │ (显示完整回复)│          │ 显示待审批内容│
       └─────────────┘          └──────┬──────┘
                                       │
                          ┌────────────┼────────────┐
                          │ 用户点approve           │ 用户点reject
                          ↓                         ↓
                   ┌─────────────┐          ┌─────────────┐
                   │   完成态     │          │  重新生成态  │
                   │ (显示完整回复)│          │ (流式接收新结果│
                   └─────────────┘          └─────────────┘
```

**关键设计点**：

**消息数据结构**：每条消息需要承载一个状态字段（ChatState 枚举：idle / streaming / pending_approval / completed），而不仅仅是 role + content。因为同一消息在生命周期中会经历多个状态——它从 streaming 态进入，可能直接到 completed，也可能被中断进入 pending_approval。消息 ID 是跨状态追踪的关键——state 变了但 ID 不变，React 的 key 保证不会重新挂载 DOM。

**SSE事件协议设计**：后端通过 SSE 推送三种事件类型——`token`（流式文本增量，逐字追加到当前消息 content）、`interrupt`（携带待审批的预览内容 + session_id，前端关闭 SSE 连接并切换到审批态）、`done`（流正常结束，切换到完成态）。事件类型的语义要清晰，避免前端用正则匹配 content 内容来判断状态（非常脆弱）。

**审批恢复的流式处理**：reject 路径需要重新建立 SSE 连接。关键参数是 session_id——因为后端 LangGraph 用 thread_id 持久化了中断状态，前端发起的"恢复"请求需要携带同一个 session_id，后端才能找到挂起的状态并从中断点继续执行。approve 路径不需要重连 SSE——直接标记 completed 即可，因为被 approve 的回答已经在流式接收阶段完整展示了。

**状态切换的UI过渡**：从 streaming → pending_approval 的切换最需要设计感。不是粗暴地清空内容再重绘——而是保留已流式展示的内容（作为"待审批预览"），在消息气泡底部插入一个审批操作栏（approve / reject 按钮 + 提示文案）。如果用户点 reject，内容被清空并显示"正在重新生成..."的 typing 动画；如果点 approve，审批栏消失，消息标记为 completed。这个过渡的用户感知应该是"审阅完成"，而不是"重新加载"。

---

### 答案 26：Markdown + 图片混合渲染

**技术栈选择：react-markdown + remark/rehype 插件生态。**

- `react-markdown`：将 Markdown AST 转为 React 组件树，天然支持自定义组件渲染（img、code、table 等）
- `remark-gfm`：GitHub Flavored Markdown 扩展（表格、删除线、任务列表）
- `rehype-highlight`：代码块语法高亮（底层是 highlight.js）
- 自定义 remark 插件：遍历 AST 中的 image 节点，改写图片 URL

**图片路径转换方案**：

LLM 返回的 Markdown 中包含本地路径引用（如 `![架构图](flink_arch.png)`），但这个路径在前端浏览器中无法直接访问。需要做路径转换。

**方案A（后端静态文件服务）**：后端暴露一个 `/api/images/{filename}` 端点，根据 filename 从服务器的文件存储中读取图片并流式返回。前端自定义 remark 插件遍历 AST，把所有非 http/data 协议的图片 URL 统一改写为 `/api/images/{encodeURIComponent(filename)}`。这个方案最简单，但每张图片都是一次 HTTP 请求，大批量图片时请求数多。

**方案B（OSS/CDN预上传）**：入库阶段就将图片上传到 OSS，存入 Milvus 的 image_path 字段就是 OSS URL。这样 LLM 返回的图片引用直接是可访问的 CDN URL，前端不需要任何改写。这个方案性能最好（CDN 加速），但入库流程多了一步 OSS 上传。

**方案C（路径映射表）**：后端在返回回答的同时返回一个 metadata 字段，包含 `{"flink_arch.png": "https://cdn.example.com/abc123.png"}` 的映射表。前端维护一个全局的 ImageResolver，先查映射表，查不到再 fallback 到静态文件服务。这个方案最灵活——入库路径和访问路径完全解耦。

**图片点击放大**：在自定义的 img 组件上绑定 onClick → 打开一个 Dialog/Lightbox。用 CSS `cursor: zoom-in` 提示可点击。Lightbox 内渲染原图（max-height: 80vh，自适应），点遮罩层或关闭按钮关闭。

**安全注意事项**：如果使用 `rehype-raw` 支持原始 HTML，需要配合 HTML 白名单过滤（如只允许 img、table 等安全标签），防止 LLM 输出中嵌入 `<script>` 标签导致 XSS。如果你的场景 LLM 输出完全受控（system prompt 约束只能输出 Markdown），可以不用 rehype-raw。

---

### 答案 27：多模态输入组件

**数据结构设计**：

每条附件是一个 Attachment 对象，包含：唯一 ID（uuid，用于 React key 和删除操作）、原始 File 对象（用于上传）、预览 URL（通过 `URL.createObjectURL` 生成的本地 blob URL，用于缩略图展示）、上传进度（0-100）、状态（pending / uploading / done / error）。

文本和附件以 MultimodalInput 结构组合——`{ text: string, attachments: Attachment[] }`。发送时需要将两者拼成后端 `process_input` 能识别的格式（如 `text&image_path1|image_path2`）。

**关键事件处理**：

**拖拽（Drag & Drop）**：在输入区域监听 onDrop 事件，从 `e.dataTransfer.files` 中提取图片文件，过滤掉非 image 类型。需要同时 preventDefault 防止浏览器默认行为（直接打开图片）。

**粘贴（Clipboard）**：监听 onPaste 事件，从 `e.clipboardData.items` 中遍历，找到 type 以 `image/` 开头的 item，调用 `getAsFile()` 获取 File 对象。注意：剪贴板中可能同时包含文本和图片，需要只处理图片 item，文本部分让 textarea 的默认行为处理。

**缩略图预览**：用 `URL.createObjectURL(file)` 生成本地预览 URL，赋给 img 标签的 src。注意这个 URL 的生命周期管理——组件卸载时或用户删除附件时，必须调用 `URL.revokeObjectURL()` 释放内存。否则每次拖拽图片都在内存中创建新 blob URL 且不释放，长时间使用会内存泄漏。

**图片上传时机**：有两种策略——"发送时上传"和"选中时上传"。"选中时上传"用户选中图片后立即开始后台上传，发送时只需传回服务器路径，用户感知延迟更短（图片上传和文本编辑并行）。"发送时上传"实现更简单，不需要管理上传状态机。推荐后者作为基线，前者作为体验优化迭代方向。

**上传进度展示**：大图上传时，缩略图角落叠加一个进度条（用 XMLHttpRequest 的 `onprogress` 事件获取进度，fetch API 不支持上传进度回调）。进度条从 0 到 100% 线性增长，完成后缩略图恢复正常。

**发送格式拼接**：如果有图片，先完成所有图片上传，获取服务器返回的路径列表（如 `["flink_arch.png", "flink_config.png"]`）。拼接规则——有文本也有图片时为 `{text}&{path1}|{path2}`，纯图片时为 `{path1}|{path2}`。这个格式需要和 backend 的 process_input 节点的解析逻辑对齐。

**错误处理**：图片上传失败时，标记该附件状态为 error，显示重试按钮。发送时检查是否有 error 状态的附件——如果有，阻止发送并提示用户。删除附件时取消正在进行的上传（用 AbortController）。

---
