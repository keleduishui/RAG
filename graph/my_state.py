from typing import Literal, Optional, List, Dict

from langgraph.graph import MessagesState


class MultiModalRAGState(MessagesState):
    """状态数据的结构类"""

    input_type: Literal["has_text", "only_image"]  # 用户输入类型
    context_retrieved: Optional[List[Dict[str, str]]]  # 从向量数据库中检索到的文本内容
    images_retrieved: Optional[List[str]]  # 从向量数据库中检索到的图片路径

    needs_retrieval: Optional[bool] = False  # 是否需要检索
    evaluate_score: Optional[float]  # 评估分数
    final_response: Optional[str]  # 最终回答

    input_image: Optional[str] # 用户输入的图片，里面是base64编码的图片
    input_text: Optional[str]  # 用户输入的文本
    user: str = "shilv"

    human_answer: Optional[str] = 'rejected' # 用户是否同意RAG给的最终回答

    # Redis 记忆相关字段
    recalled_facts: Optional[List[Dict]]  # 从 Redis 回忆的知识事实
    facts_recall_success: Optional[bool] = False  # 是否成功回忆到知识事实
    qa_record_saved: Optional[bool] = False  # 问答记录是否已保存
    knowledge_stored: Optional[bool] = False  # 知识事实是否已存储



# 自定义异常类
class InvalidInputError(Exception):
    """自定义异常，用于表示无效输入"""
    def __init__(self, message: str, error_code: int = 400):
        self.message = message
        self.error_code = error_code
        super().__init__(self.message)