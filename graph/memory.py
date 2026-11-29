"""
Redis 记忆持久化模块
================================

功能：
1. 对话历史记忆 - 跨会话保存对话消息
2. 知识事实记忆 - 记住检索到的知识事实
3. 问答历史记忆 - 保存 RAG 回答、评估分数、用户反馈

前置条件：
pip install redis

Redis 启动：
redis-server
"""

import json
import logging
from datetime import datetime
from typing import Optional, Any, List, Dict

try:
    import redis
    REDIS_AVAILABLE = True
except ImportError:
    REDIS_AVAILABLE = False
    print("[警告] Redis 未安装。请运行: pip install redis")

logger = logging.getLogger("memory")


# ============================================
# Redis 连接配置（从 env_utils 导入）
# ============================================

from utils.env_utils import REDIS_HOST, REDIS_PORT, REDIS_DB


# ============================================
# 记忆管理类
# ============================================

class RAGMemory:
    """
    RAG 记忆管理器

    功能：
    - 存储对话历史（跨会话）
    - 存储知识事实（检索结果）
    - 存储问答记录（问题、答案、评估、反馈）

    Redis 数据结构：
    ─────────────────────────────────────
    conversation:{user_id}              → 对话历史（列表，长期保存）
    knowledge_facts:{user_id}:{topic}   → 知识事实（字典）
    qa_records:{user_id}                → 问答记录（列表）
    """

    def __init__(self, redis_host: str = REDIS_HOST, redis_port: int = REDIS_PORT):
        """初始化 Redis 连接"""
        if not REDIS_AVAILABLE:
            self.redis_client = None
            logger.warning("Redis 不可用，使用内存存储")
            self._memory_cache = {}
            return

        try:
            self.redis_client = redis.Redis(
                host=redis_host,
                port=redis_port,
                db=REDIS_DB,
                decode_responses=True,
            )
            self.redis_client.ping()
            logger.info(f"Redis 连接成功: {redis_host}:{redis_port}")
        except redis.ConnectionError as e:
            logger.warning(f"Redis 连接失败: {e}")
            self.redis_client = None
            self._memory_cache = {}

    # ============================================
    # 对话历史记忆
    # ============================================

    def store_conversation(self, user_id: str, role: str, content: str,
                           session_id: Optional[str] = None) -> None:
        """
        存储一条对话消息

        参数：
            user_id: 用户 ID
            role: 角色（user/assistant）
            content: 消息内容
            session_id: 可选的会话 ID
        """
        key = f"conversation:{user_id}"
        message = {
            "role": role,
            "content": content,
            "timestamp": datetime.now().isoformat(),
            "session_id": session_id,
        }

        if self.redis_client:
            self.redis_client.rpush(key, json.dumps(message, ensure_ascii=False))
        else:
            if key not in self._memory_cache:
                self._memory_cache[key] = []
            self._memory_cache[key].append(message)

        logger.debug(f"存储对话: {role} - {content[:50]}...")

    def get_conversation_history(self, user_id: str, limit: int = 20) -> List[Dict]:
        """
        获取对话历史

        参数：
            user_id: 用户 ID
            limit: 最大消息数

        返回：
            消息列表
        """
        key = f"conversation:{user_id}"

        if self.redis_client:
            messages = self.redis_client.lrange(key, -limit, -1)
            return [json.loads(m) for m in messages]
        else:
            return self._memory_cache.get(key, [])[-limit:]

    # ============================================
    # 知识事实记忆
    # ============================================

    def store_knowledge_fact(self, user_id: str, topic: str, fact: str,
                              source: Optional[str] = None) -> str:
        """
        存储知识事实

        参数：
            user_id: 用户 ID
            topic: 主题/关键词
            fact: 知识内容
            source: 来源文件名

        返回：
            确认消息
        """
        key = f"knowledge_facts:{user_id}"
        fact_data = {
            "topic": topic,
            "fact": fact,
            "source": source,
            "timestamp": datetime.now().isoformat(),
        }

        if self.redis_client:
            # 使用 Hash 存储，key 为 topic
            self.redis_client.hset(key, topic, json.dumps(fact_data, ensure_ascii=False))
        else:
            if key not in self._memory_cache:
                self._memory_cache[key] = {}
            self._memory_cache[key][topic] = fact_data

        logger.info(f"存储知识事实: {user_id}/{topic}")
        return f"已记住知识: {topic}"

    def recall_knowledge_fact(self, user_id: str, topic: str) -> Optional[Dict]:
        """
        回忆知识事实

        参数：
            user_id: 用户 ID
            topic: 主题/关键词

        返回：
            知识事实数据（如果没有则返回 None）
        """
        key = f"knowledge_facts:{user_id}"

        if self.redis_client:
            value = self.redis_client.hget(key, topic)
            if value:
                return json.loads(value)
            return None
        else:
            return self._memory_cache.get(key, {}).get(topic)

    def recall_all_facts(self, user_id: str) -> List[Dict]:
        """
        回忆用户所有知识事实

        参数：
            user_id: 用户 ID

        返回：
            所有知识事实列表
        """
        key = f"knowledge_facts:{user_id}"

        if self.redis_client:
            facts = self.redis_client.hgetall(key)
            return [json.loads(v) for v in facts.values()]
        else:
            return list(self._memory_cache.get(key, {}).values())

    def recall_relevant_facts(self, user_id: str, query: str,
                               keywords: Optional[List[str]] = None) -> List[Dict]:
        """
        回忆与查询相关的知识事实

        参数：
            user_id: 用户 ID
            query: 查询文本
            keywords: 可选的关键词列表

        返回：
            相关知识事实列表
        """
        all_facts = self.recall_all_facts(user_id)
        if not all_facts:
            return []

        relevant = []
        for fact in all_facts:
            topic = fact.get("topic", "")
            fact_text = fact.get("fact", "")
            # 简单关键词匹配
            if keywords:
                if any(kw.lower() in topic.lower() or kw.lower() in fact_text.lower()
                       for kw in keywords):
                    relevant.append(fact)
            else:
                # 使用查询文本进行匹配
                query_words = query.lower().split()
                if any(word in topic.lower() or word in fact_text.lower()
                       for word in query_words):
                    relevant.append(fact)

        return relevant

    # ============================================
    # 问答历史记忆
    # ============================================

    def store_qa_record(self, user_id: str, question: str, answer: str,
                         evaluate_score: Optional[float] = None,
                         user_feedback: Optional[str] = None,
                         sources: Optional[List[str]] = None) -> str:
        """
        存储问答记录

        参数：
            user_id: 用户 ID
            question: 用户问题
            answer: RAG 回答
            evaluate_score: RAGAS 评估分数
            user_feedback: 用户反馈（approve/rejected）
            sources: 来源文件列表

        返回：
            确认消息
        """
        key = f"qa_records:{user_id}"
        record = {
            "question": question,
            "answer": answer,
            "evaluate_score": evaluate_score,
            "user_feedback": user_feedback,
            "sources": sources,
            "timestamp": datetime.now().isoformat(),
        }

        if self.redis_client:
            self.redis_client.rpush(key, json.dumps(record, ensure_ascii=False))
        else:
            if key not in self._memory_cache:
                self._memory_cache[key] = []
            self._memory_cache[key].append(record)

        logger.info(f"存储问答记录: {user_id} - {question[:50]}...")
        return f"已保存问答记录"

    def get_qa_history(self, user_id: str, limit: int = 50) -> List[Dict]:
        """
        获取问答历史

        参数：
            user_id: 用户 ID
            limit: 最大记录数

        返回：
            问答记录列表
        """
        key = f"qa_records:{user_id}"

        if self.redis_client:
            records = self.redis_client.lrange(key, -limit, -1)
            return [json.loads(r) for r in records]
        else:
            return self._memory_cache.get(key, [])[-limit:]

    def update_qa_feedback(self, user_id: str, question: str,
                           feedback: str) -> bool:
        """
        更新问答记录的用户反馈

        参数：
            user_id: 用户 ID
            question: 问题内容（用于定位记录）
            feedback: 用户反馈

        返回：
            是否成功更新
        """
        key = f"qa_records:{user_id}"

        if self.redis_client:
            # 获取所有记录，找到匹配的，更新
            records = self.redis_client.lrange(key, 0, -1)
            for i, record_str in enumerate(records):
                record = json.loads(record_str)
                if record.get("question") == question:
                    record["user_feedback"] = feedback
                    record["feedback_timestamp"] = datetime.now().isoformat()
                    # Redis List 不支持直接修改，需要删除并重新添加
                    self.redis_client.lset(key, i, json.dumps(record, ensure_ascii=False))
                    logger.info(f"更新问答反馈: {question[:30]}... -> {feedback}")
                    return True
        else:
            records = self._memory_cache.get(key, [])
            for record in records:
                if record.get("question") == question:
                    record["user_feedback"] = feedback
                    return True

        return False

    def get_successful_qa(self, user_id: str) -> List[Dict]:
        """
        获取成功的问答记录（高评分或用户认可）

        参数：
            user_id: 用户 ID

        返回：
            成功问答记录列表
        """
        records = self.get_qa_history(user_id)
        successful = []
        for record in records:
            score = record.get("evaluate_score", 0)
            feedback = record.get("user_feedback", "")
            # 高评分或用户认可
            if score >= 0.7 or feedback == "approve":
                successful.append(record)
        return successful

    # ============================================
    # 清理
    # ============================================

    def clear_conversation(self, user_id: str) -> None:
        """清除对话历史"""
        key = f"conversation:{user_id}"
        if self.redis_client:
            self.redis_client.delete(key)
        else:
            self._memory_cache.pop(key, None)

    def clear_knowledge_facts(self, user_id: str) -> None:
        """清除知识事实"""
        key = f"knowledge_facts:{user_id}"
        if self.redis_client:
            self.redis_client.delete(key)
        else:
            self._memory_cache.pop(key, None)

    def clear_qa_records(self, user_id: str) -> None:
        """清除问答记录"""
        key = f"qa_records:{user_id}"
        if self.redis_client:
            self.redis_client.delete(key)
        else:
            self._memory_cache.pop(key, None)

    def clear_all(self, user_id: str) -> None:
        """清除用户所有数据"""
        self.clear_conversation(user_id)
        self.clear_knowledge_facts(user_id)
        self.clear_qa_records(user_id)


# ============================================
# 全局记忆实例
# ============================================

memory = RAGMemory()


# ============================================
# 工具函数（供 LangGraph 工具调用）
# ============================================

async def remember_fact_tool(user_id: str, key: str, value: str,
                              source: Optional[str] = None) -> str:
    """记住知识事实（作为工具）"""
    return memory.store_knowledge_fact(user_id, key, value, source)


async def recall_fact_tool(user_id: str, key: str) -> str:
    """回忆知识事实（作为工具）"""
    result = memory.recall_knowledge_fact(user_id, key)
    if result:
        return f"回忆到知识: {result.get('fact', '')}（来源: {result.get('source', '未知')}）"
    return f"没有记住关于 '{key}' 的知识"


async def save_qa_tool(user_id: str, question: str, answer: str,
                       score: Optional[float] = None) -> str:
    """保存问答记录（作为工具）"""
    return memory.store_qa_record(user_id, question, answer, evaluate_score=score)


# ============================================
# 测试
# ============================================

if __name__ == "__main__":
    print("=" * 60)
    print("RAG Redis 记忆管理测试")
    print("=" * 60)

    # 测试连接
    if REDIS_AVAILABLE:
        try:
            test_memory = RAGMemory()
            print(f"Redis 状态: {'可用' if test_memory.redis_client else '不可用'}")
        except:
            print("Redis 状态: 连接失败")
    else:
        print("Redis 状态: 未安装")

    # 测试对话历史
    print("\n测试对话历史：")
    memory.store_conversation("user_001", "user", "什么是 Flink的有界流？")
    memory.store_conversation("user_001", "assistant", "有界流是指有明确结束边界的数据流...")

    history = memory.get_conversation_history("user_001")
    print(f"对话历史: {history}")

    # 测试知识事实
    print("\n测试知识事实：")
    memory.store_knowledge_fact("user_001", "有界流", "有界流有明确的开始和结束", "第一章 Apache Flink 概述")
    memory.store_knowledge_fact("user_001", "无界流", "无界流没有结束边界，数据持续产生", "第一章 Apache Flink 概述")

    fact = memory.recall_knowledge_fact("user_001", "有界流")
    print(f"回忆有界流: {fact}")

    all_facts = memory.recall_all_facts("user_001")
    print(f"所有知识事实: {all_facts}")

    # 测试问答记录
    print("\n测试问答记录：")
    memory.store_qa_record(
        "user_001",
        "什么是 Flink的有界流？",
        "有界流是指有明确结束边界的数据流...",
        evaluate_score=0.85,
        user_feedback="approve"
    )

    qa_history = memory.get_qa_history("user_001")
    print(f"问答历史: {qa_history}")