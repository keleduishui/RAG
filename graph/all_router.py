from langgraph.constants import END

from graph.my_state import MultiModalRAGState


def route_memory_recall(state: MultiModalRAGState):
    """
    根据记忆回忆结果路由：
    - 如果成功回忆到知识事实，直接进入 retriever_node 进行补充检索
    - 如果只有图片输入（无文本），进入 retriever_node
    - 否则进入 first_chatbot
    """
    input_type = state.get('input_type')
    facts_recall_success = state.get('facts_recall_success', False)

    # 如果只有图片输入，直接检索
    if input_type == 'only_image':
        return 'retriever_node'

    # 如果成功回忆到知识，进入检索补充
    if facts_recall_success:
        return 'retriever_node'

    # 否则进入 LLM 判断
    return 'first_chatbot'


def route_only_image(state: MultiModalRAGState):
    """
    如果用户仅仅输入图片，则进入知识库检索节点（retriever_node），否则（有文本输入）进入LLM节点（first_chatbot）
    """

    if state.get('input_type') == 'only_image':
        return "retriever_node"
    return 'first_chatbot'

def route_llm_or_retriever(state: MultiModalRAGState):
    """
    动态路由函数，如果上下文检索到结果，则进入LLM节点，否则进入知识库检索节点
    """
    if messages := state.get("messages", []):
        tool_message = messages[-1]
    else:
        raise ValueError("No message found in input")

    if not tool_message.content or tool_message.content == "没有找到相关的历史上下文信息。":
        return "retriever_node  "
    return 'second_chatbot'



def route_evaluate_node(state: MultiModalRAGState):
    """
    动态路由函数，如果用户仅仅输入图片，则不进行评估（目前RAGAS还不支持多模态评估），其他情况下进入评估节点
    """

    if state.get('input_type') == 'only_image':
        return END
    return 'evaluate_node'

def route_human_node(state: MultiModalRAGState):
    """
    动态路由函数，如果评估后的分值低于0.7，则进入人工介入节点
    """

    if state.get('evaluate_score') >= 0.7:
        return END
    return 'human_approval'


def route_human_approval_node(state: MultiModalRAGState):
    """
    动态路由函数，如果用户输入的是：approve 则结束，否则进入网络搜索
    """

    if state.get('human_answer') == 'approve':
        return END
    return 'fourth_chatbot'

