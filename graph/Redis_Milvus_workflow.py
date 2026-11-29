import uuid
import hashlib
from redis import Redis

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
    route_human_approval_node,
)
from graph.evaluate_node import evaluate_answer
from graph.my_state import MultiModalRAGState, InvalidInputError
from graph.print_messages import pretty_print_messages
from graph.save_context import get_milvus_writer
from graph.search_node import SearchContextToolNode, retriever_node
from graph.tools import search_context, my_search

from my_llm import multiModal_llm
from utils.log_utils import log

# =========================================================
# Redis（同步）
# =========================================================
redis_client = Redis(host="localhost", port=6379, db=1, decode_responses=True)

# =========================================================
# 热数据工具
# =========================================================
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
    log.info(f"[Redis] 热数据已缓存，key={key}")

# =========================================================
# LangGraph Store / Checkpointer（同步）
# =========================================================
checkpointer = RedisSaver(redis_client=redis_client)
store = RedisStore(redis_client)

# =========================================================
# Tools
# =========================================================
tools = [search_context]
web_tools = [my_search]

# =========================================================
# Nodes
# =========================================================
def process_input(state: MultiModalRAGState, config: RunnableConfig):
    user = config["configurable"].get("user_name", "shilv")
    last = state["messages"][-1]

    text = None
    image = None

    if isinstance(last, HumanMessage):
        for item in last.content:
            if item["type"] == "text":
                text = item["text"]
            elif item["type"] == "image_url":
                image = item["image_url"]["url"]
    else:
        raise InvalidInputError("非法输入")

    return {
        "input_type": "only_image" if image and not text else "has_text",
        "user": user,
        "input_text": text,
        "input_image": image,
    }

def first_chatbot(state: MultiModalRAGState):
    llm = multiModal_llm.bind_tools(tools)
    return {
        "messages": [
            llm.invoke([
                *state["messages"],
                SystemMessage(content="涉及 Flink 问题必须调用 search_context")
            ])
        ]
    }

def second_chatbot(state: MultiModalRAGState):
    return {"messages": [multiModal_llm.invoke(state["messages"])]}

def third_chatbot(state: MultiModalRAGState):
    context_blocks = []
    for idx, hit in enumerate(state.get("context_retrieved", []), 1):
        context_blocks.append(f"检索内容 {idx}:\n{hit['text']}\n来源: {hit.get('filename', '')}")
    context = "\n\n".join(context_blocks) or "未检索到相关上下文。"

    user_content = []
    if state.get("input_text"):
        user_content.append({"type": "text", "text": state["input_text"]})
    if state.get("input_image"):
        user_content.append({"type": "image_url", "image_url": {"url": state["input_image"]}})

    prompt = ChatPromptTemplate.from_messages([
        ("system", f"根据上下文生成回答:\n{context}"),
        ("user", user_content)
    ])

    chain = prompt | multiModal_llm
    return {"messages": [chain.invoke({})]}

def human_approval(state: MultiModalRAGState):
    log.info("进入人工审批节点")
    log.info(f"当前审批状态: {state.get('human_answer', None)}")

def fourth_chatbot(state: MultiModalRAGState):
    llm_tools = multiModal_llm.bind_tools(web_tools)
    input_text = state.get("input_text", "")
    return {
        "messages": [
            llm_tools.invoke([
                SystemMessage(content="请优先使用互联网搜索工具回答问题"),
                HumanMessage(content=[{"type": "text", "text": input_text}])
            ])
        ]
    }

# =========================================================
# Graph 构建
# =========================================================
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
builder.add_conditional_edges("process_input", route_only_image,
    {"retriever_node": "retriever_node", "first_chatbot": "first_chatbot"}
)
builder.add_conditional_edges("first_chatbot", tools_condition,
    {"tools": "search_context", END: END}
)
builder.add_conditional_edges("search_context", route_llm_or_retriever,
    {"retriever_node": "retriever_node", "second_chatbot": "second_chatbot"}
)
builder.add_edge("retriever_node", "third_chatbot")
builder.add_conditional_edges("third_chatbot", route_evaluate_node,
    {"evaluate_node": "evaluate_node", END: END}
)
builder.add_conditional_edges("evaluate_node", route_human_node,
    {"human_approval": "human_approval", END: END}
)
builder.add_conditional_edges("human_approval", route_human_approval_node,
    {"fourth_chatbot": "fourth_chatbot", END: END}
)
builder.add_conditional_edges("fourth_chatbot", tools_condition,
    {"tools": "web_search_node", END: END}
)
builder.add_edge("web_search_node", "fourth_chatbot")

graph = builder.compile(
    checkpointer=checkpointer,
    store=store,
    interrupt_before=["human_approval"]
)

# =========================================================
# Session 配置
# =========================================================
session_id = str(uuid.uuid4())
config = {"configurable": {"user_name": "shilv", "thread_id": session_id}}

# =========================================================
# 完全同步执行
# =========================================================
def execute_graph(user_input: str):
    message = HumanMessage(content=[{"type": "text", "text": user_input}])

    # 执行 Graph 流程（同步）
    for chunk in graph.stream({"messages": [message]}, config, stream_mode="values"):
        pretty_print_messages(chunk, last_message=True)

    # 热数据 + Milvus 同步写入
    state = graph.get_state(config)
    msgs = state.values.get("messages", [])
    if msgs and isinstance(msgs[-1], AIMessage):
        text = msgs[-1].content
        key = generate_hot_key(user_input, text)
        if is_high_frequency(key):
            cache_hot_data_to_redis(key, text, "shilv", "AIMessage")
        writer = get_milvus_writer()
        writer.insert(context_text=text, user="shilv", message_type="AIMessage")

# =========================================================
# CLI
# =========================================================
def main():
    while True:
        q = input("用户输入：")
        if q.lower() in ("exit", "quit", "退出"):
            break
        execute_graph(q)

if __name__ == "__main__":
    main()
