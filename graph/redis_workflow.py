import os
import uuid
import hashlib
from redis import Redis  # Redis客户端

from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.redis import RedisSaver
from langgraph.constants import END, START
from langgraph.graph import StateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.store.redis import RedisStore
from graph.all_router import (
    route_only_image,
    route_llm_or_retriever,
    route_evaluate_node,
    route_human_node,
    route_human_approval_node
)
from graph.evaluate_node import evaluate_answer
from graph.my_state import MultiModalRAGState, InvalidInputError
from graph.print_messages import pretty_print_messages
from graph.save_context import get_milvus_writer
from graph.search_node import SearchContextToolNode, retriever_node
from graph.tools import search_context, my_search
from my_llm import multiModal_llm
from utils.embeddings_utils import image_to_base64
from utils.log_utils import log

# ====================== Redis 配置 ======================
REDIS_CONFIG = {
    "host": "localhost",
    "port": 6379,
    "db": 1,
    "password": "",
    "decode_responses": True
}
redis_client = Redis(
    host=REDIS_CONFIG["host"],
    port=REDIS_CONFIG["port"],
    db=REDIS_CONFIG["db"],
    password=REDIS_CONFIG["password"],
    decode_responses=REDIS_CONFIG["decode_responses"]
)

# RedisSaver（同步）和 RedisStore
checkpointer = RedisSaver(redis_client=redis_client)
store = RedisStore(redis_client)

# ====================== Milvus 异步写入工具 ======================
def submit_milvus_async(coro):
    """
    安全地提交 Milvus 异步写入任务
    """
    import asyncio
    try:
        loop = asyncio.get_running_loop()
        loop.create_task(coro)
    except RuntimeError:
        asyncio.run(coro)

# ====================== 高频数据工具 ======================
def generate_hot_key(user_query: str, context_text: str) -> str:
    core = context_text[:200].strip()
    return hashlib.md5(f"hot:{user_query}:{core}".encode()).hexdigest()

def is_high_frequency(key: str, ttl: int = 3600) -> bool:
    count = redis_client.incr(key)
    if count == 1:
        redis_client.expire(key, ttl)
    return count >= 2

def cache_hot_data_to_redis(key, context_text, user, message_type, ttl=3600):
    redis_client.hset(
        key + "_data",
        mapping={
            "context_text": context_text,
            "user": user,
            "message_type": message_type,
        },
    )
    redis_client.expire(key + "_data", ttl)
    log.info(f"[Redis] 高频数据已缓存，key={key}")

# ====================== 工作流节点 ======================
tools = [search_context]
web_tools = [my_search]

def process_input(state: MultiModalRAGState, config: RunnableConfig):
    user_name = config["configurable"].get("user_name", "shilv")
    last_message = state["messages"][-1]

    input_type = "has_text"
    text_content = None
    image_url = None

    if isinstance(last_message, HumanMessage):
        for item in last_message.content:
            if item.get("type") == "text":
                text_content = item.get("text")
            elif item.get("type") == "image_url":
                image_url = item.get("image_url", {}).get("url")
    else:
        raise InvalidInputError("非法输入")

    if not text_content and image_url:
        input_type = "only_image"

    return {
        "input_type": input_type,
        "user": user_name,
        "input_text": text_content,
        "input_image": image_url,
    }

def first_chatbot(state: MultiModalRAGState):
    llm_with_tools = multiModal_llm.bind_tools(tools)
    system_message = SystemMessage(content="""你是一名专精于 Apache Flink 的AI助手。
涉及 Flink 技术问题必须调用 search_context 工具。""")
    return {"messages": [llm_with_tools.invoke([*state["messages"], system_message])]}

def second_chatbot(state: MultiModalRAGState):
    return {"messages": [multiModal_llm.invoke(state["messages"])]}

def third_chatbot(state: MultiModalRAGState):
    context_hits = state.get("context_retrieved", [])
    images = state.get("images_retrieved", [])

    context_blocks = []
    for i, hit in enumerate(context_hits, 1):
        context_blocks.append(
            f"检索内容 {i}:\n{hit.get('text')}\n来源：{hit.get('filename')}"
        )

    context = "\n\n".join(context_blocks) or "未检索到相关上下文。"

    user_content = []
    if state.get("input_text"):
        user_content.append({"type": "text", "text": state["input_text"]})
    if state.get("input_image"):
        user_content.append({"type": "image_url", "image_url": {"url": state["input_image"]}})

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", f"根据上下文回答问题：\n{context}"),
            ("user", user_content)
        ]
    )

    return {"messages": [(prompt | multiModal_llm).invoke({})]}

def human_approval(state: MultiModalRAGState):
    log.info("进入人工审批节点")
    log.info(f"状态中的人工审批信息：{state.get('human_answer')}")

def fourth_chatbot(state: MultiModalRAGState):
    llm_tools = multiModal_llm.bind_tools(web_tools)
    return {
        "messages": [
            llm_tools.invoke([
                SystemMessage(content="请优先使用搜索工具回答问题"),
                HumanMessage(content=[{"type": "text", "text": state.get("input_text")}])
            ])
        ]
    }

# ====================== 构建 LangGraph ======================
builder = StateGraph(MultiModalRAGState)

builder.add_node("process_input", process_input)
builder.add_node("first_chatbot", first_chatbot)
builder.add_node("search_context", SearchContextToolNode(tools=tools))
builder.add_node("retriever_node", retriever_node)
builder.add_node("second_chatbot", second_chatbot)
builder.add_node("third_chatbot", third_chatbot)
builder.add_node("evaluate_node", evaluate_answer)
builder.add_node("human_approval", human_approval)
builder.add_node("fourth_chatbot", fourth_chatbot)
builder.add_node("web_search_node", ToolNode(tools=web_tools))

builder.add_edge(START, "process_input")
builder.add_conditional_edges(
    "process_input",
    route_only_image,
    {"retriever_node": "retriever_node", "first_chatbot": "first_chatbot"},
)
builder.add_conditional_edges(
    "first_chatbot",
    tools_condition,
    {"tools": "search_context", END: END},
)
builder.add_conditional_edges(
    "search_context",
    route_llm_or_retriever,
    {"retriever_node": "retriever_node", "second_chatbot": "second_chatbot"},
)
builder.add_edge("retriever_node", "third_chatbot")
builder.add_conditional_edges(
    "third_chatbot",
    route_evaluate_node,
    {"evaluate_node": "evaluate_node", END: END},
)
builder.add_conditional_edges(
    "evaluate_node",
    route_human_node,
    {"human_approval": "human_approval", END: END},
)
builder.add_conditional_edges(
    "human_approval",
    route_human_approval_node,
    {"fourth_chatbot": "fourth_chatbot", END: END},
)
builder.add_conditional_edges(
    "fourth_chatbot",
    tools_condition,
    {"tools": "web_search_node", END: END},
)
builder.add_edge("web_search_node", "fourth_chatbot")

graph = builder.compile(
    checkpointer=checkpointer,
    store=store,
    interrupt_before=["human_approval"],
)

session_id = str(uuid.uuid4())
config = {"configurable": {"user_name": "shilv", "thread_id": session_id}}

def update_state(user_answer):
    if user_answer == "approve":
        val = "approve"
    else:
        val = "rejected"
    graph.update_state(config=config, values={"human_answer": val})

# ====================== 同步执行 ======================
def execute_graph(user_input: str):
    result = ""
    current_state = graph.get_state(config)

    # ---- 人工审批恢复 ----
    if current_state.next:
        update_state(user_input)
        for chunk in graph.stream(None, config, stream_mode="values"):
            pretty_print_messages(chunk, last_message=True)
        return result

    # ---- 新输入 ----
    message = HumanMessage(content=[{"type": "text", "text": user_input}])
    for chunk in graph.stream({"messages": [message]}, config, stream_mode="values"):
        pretty_print_messages(chunk, last_message=True)

    current_state = graph.get_state(config)

    if not current_state.next:
        msgs = current_state.values.get("messages", [])
        if msgs and isinstance(msgs[-1], AIMessage):
            context_text = msgs[-1].content
            user = current_state.values.get("user", "shilv")

            hot_key = generate_hot_key(user_input, context_text)
            if is_high_frequency(hot_key):
                cache_hot_data_to_redis(hot_key, context_text, user, "AIMessage")

            submit_milvus_async(
                get_milvus_writer().async_insert(
                    context_text=context_text,
                    user=user,
                    message_type="AIMessage",
                )
            )
    else:
        result = (
            "系统认为当前回答可能不准确。\n"
            "请输入 approve 认可，或 rejected 重新生成。"
        )

    return result

# ====================== CLI ======================
def main():
    while True:
        user_input = input("用户输入：")
        if user_input.lower() in ("exit", "quit", "退出"):
            break
        res = execute_graph(user_input)
        if res:
            print("AI:", res)

if __name__ == "__main__":
    main()
