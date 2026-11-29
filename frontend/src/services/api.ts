import axios from 'axios';

// 环境变量配置（可在.env文件中修改）
const API_BASE_URL = import.meta.env.VITE_API_BASE_URL || 'http://localhost:8000/api';

// 上传图片
export const uploadImage = async (file: File): Promise<{ image_base64: string }> => {
  const formData = new FormData();
  formData.append('file', file);

  const response = await axios.post(`${API_BASE_URL}/upload-image`, formData, {
    headers: {
      'Content-Type': 'multipart/form-data',
    },
  });

  return response.data;
};

// 发送聊天消息（SSE流式）
export const sendChatMessage = (
  sessionId: string | null,
  message: string,
  imageBase64?: string,
  onMessage: (data: any) => void,
  onComplete: () => void
) => {
  // 发送POST请求传递参数
  axios.post(`${API_BASE_URL}/chat`, {
    session_id: sessionId,
    message,
    image_base64: imageBase64,
  }).catch(err => {
    console.error('发送聊天请求失败:', err);
    onComplete();
  });

  // 创建SSE连接接收流式响应
  const eventSource = new EventSource(`${API_BASE_URL}/chat`);

  eventSource.onmessage = (event) => {
    if (event.data === '[DONE]') {
      eventSource.close();
      onComplete();
      return;
    }

    try {
      const data = JSON.parse(event.data);
      onMessage(data);
    } catch (e) {
      console.error('解析消息失败:', e);
    }
  };

  eventSource.onerror = (error) => {
    console.error('SSE错误:', error);
    eventSource.close();
    onComplete();
  };

  return eventSource;
};

// 提交审批结果
export const submitApproval = (
  sessionId: string,
  approval: string,
  onMessage: (data: any) => void,
  onComplete: () => void
) => {
  // 发送审批请求
  axios.post(`${API_BASE_URL}/approval`, {
    session_id: sessionId,
    approval,
  }).catch(err => {
    console.error('提交审批失败:', err);
    onComplete();
  });

  // 创建SSE连接接收响应
  const eventSource = new EventSource(`${API_BASE_URL}/approval`);

  eventSource.onmessage = (event) => {
    if (event.data === '[DONE]') {
      eventSource.close();
      onComplete();
      return;
    }

    try {
      const data = JSON.parse(event.data);
      onMessage(data);
    } catch (e) {
      console.error('解析审批消息失败:', e);
    }
  };

  eventSource.onerror = (error) => {
    console.error('审批SSE错误:', error);
    eventSource.close();
    onComplete();
  };

  return eventSource;
};