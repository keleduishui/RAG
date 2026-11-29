import React, { useState, useRef, useEffect } from 'react';
import ReactMarkdown from 'react-markdown';
import { v4 as uuidv4 } from 'uuid';
import {
  Box,
  TextField,
  Button,
  IconButton,
  Typography,
  Paper,
  CircularProgress,
  Stack,
  Dialog,
  DialogTitle,
  DialogContent,
  DialogActions,
  Snackbar,
  Alert
} from '@mui/material';
import {
  Send as SendIcon,
  Image as ImageIcon,
  Clear as ClearIcon
} from '@mui/icons-material';
import { ChatMessage, ChatSession } from '../types';
import { uploadImage, sendChatMessage, submitApproval } from '../services/api';

const ChatInterface: React.FC = () => {
  // 核心状态
  const [session, setSession] = useState<ChatSession>({
    sessionId: uuidv4(),
    messages: [],
    isApprovalPending: false,
  });
  const [message, setMessage] = useState('');
  const [image, setImage] = useState<File | null>(null);
  const [imagePreview, setImagePreview] = useState('');
  const [loading, setLoading] = useState(false);
  const [approvalDialogOpen, setApprovalDialogOpen] = useState(false);
  const [approvalInput, setApprovalInput] = useState('');
  const [snackbarOpen, setSnackbarOpen] = useState(false);
  const [snackbarMsg, setSnackbarMsg] = useState('');
  const [snackbarSeverity, setSnackbarSeverity] = useState<'error' | 'success'>('error');

  // DOM引用
  const chatEndRef = useRef<HTMLDivElement>(null);

  // 自动滚动到底部
  useEffect(() => {
    chatEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [session.messages]);

  // 图片上传处理
  const handleImageChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (file) {
      // 限制图片大小5MB
      if (file.size > 5 * 1024 * 1024) {
        setSnackbarMsg('图片大小不能超过5MB！');
        setSnackbarSeverity('error');
        setSnackbarOpen(true);
        return;
      }
      setImage(file);
      setImagePreview(URL.createObjectURL(file));
    }
  };

  // 清除图片
  const clearImage = () => {
    setImage(null);
    setImagePreview('');
    if (image) {
      URL.revokeObjectURL(imagePreview);
    }
  };

  // 显示提示框
  const showSnackbar = (msg: string, severity: 'error' | 'success') => {
    setSnackbarMsg(msg);
    setSnackbarSeverity(severity);
    setSnackbarOpen(true);
  };

  // 发送消息核心逻辑
  const handleSendMessage = async () => {
    if (!message.trim() && !image) return;

    setLoading(true);

    // 添加用户消息到历史
    const userMessage: ChatMessage = {
      id: uuidv4(),
      role: 'user',
      content: message,
      imageUrl: imagePreview,
      type: image ? 'image' : 'text',
    };

    setSession(prev => ({
      ...prev,
      messages: [...prev.messages, userMessage],
    }));

    try {
      let imageBase64 = '';
      // 上传图片（如有）
      if (image) {
        const uploadResult = await uploadImage(image);
        imageBase64 = uploadResult.image_base64;
      }

      // 发送聊天请求
      sendChatMessage(
        session.sessionId,
        message,
        imageBase64,
        (data) => {
          // 处理流式消息
          if (data.type === 'message' || data.type === 'tool') {
            setSession(prev => {
              const messages = [...prev.messages];
              const lastMsg = messages[messages.length - 1];

              if (lastMsg?.role === 'assistant' && !lastMsg.content) {
                messages[messages.length - 1] = {
                  ...lastMsg,
                  content: data.content,
                  type: data.type === 'tool' ? 'tool' : 'text'
                };
              } else {
                messages.push({
                  id: uuidv4(),
                  role: 'assistant',
                  content: data.content,
                  type: data.type === 'tool' ? 'tool' : 'text'
                });
              }

              return { ...prev, messages };
            });
          } else if (data.type === 'approval') {
            setSession(prev => ({ ...prev, isApprovalPending: true }));
            setApprovalDialogOpen(true);
            setApprovalInput('');
          }
        },
        () => {
          // 完成回调
          setLoading(false);
          setMessage('');
          clearImage();
          showSnackbar('消息发送成功！', 'success');
        }
      );

      // 添加AI消息占位
      setSession(prev => ({
        ...prev,
        messages: [
          ...prev.messages,
          { id: uuidv4(), role: 'assistant', content: '', type: 'text' }
        ],
      }));

    } catch (error) {
      console.error('发送消息失败:', error);
      setLoading(false);
      setMessage('');
      clearImage();
      showSnackbar('发送消息失败，请重试！', 'error');
    }
  };

  // 提交审批结果
  const handleApprovalSubmit = () => {
    if (!approvalInput) return;

    setLoading(true);
    setApprovalDialogOpen(false);

    submitApproval(
      session.sessionId,
      approvalInput,
      (data) => {
        if (data.type === 'message') {
          setSession(prev => {
            const messages = [...prev.messages];
            const lastMsg = messages[messages.length - 1];

            if (lastMsg?.role === 'assistant') {
              messages[messages.length - 1] = {
                ...lastMsg,
                content: data.content
              };
            } else {
              messages.push({
                id: uuidv4(),
                role: 'assistant',
                content: data.content,
                type: 'text'
              });
            }

            return { ...prev, messages, isApprovalPending: false };
          });
        }
      },
      () => {
        setLoading(false);
        showSnackbar(`审批已提交（${approvalInput}）`, 'success');
      }
    );
  };

  return (
    <Box sx={{
      display: 'flex',
      flexDirection: 'column',
      height: '90vh',
      maxWidth: '1200px',
      margin: '0 auto',
      padding: 2,
      gap: 2
    }}>
      {/* 标题 */}
      <Typography variant="h4" align="center" gutterBottom>
        多模态RAG - Flink技术助手
      </Typography>

      {/* 聊天区域 */}
      <Paper
        sx={{
          flex: 1,
          overflow: 'auto',
          padding: 2,
          borderRadius: 2,
          backgroundColor: '#f9f9f9'
        }}
      >
        <Box sx={{ display: 'flex', flexDirection: 'column', gap: 2 }}>
          {session.messages.length === 0 ? (
            <Box sx={{ textAlign: 'center', padding: 4 }}>
              <Typography variant="body1" color="text.secondary">
                请输入问题或上传图片，我会为你解答Flink相关技术问题
              </Typography>
            </Box>
          ) : (
            session.messages.map((msg) => (
              <Box
                key={msg.id}
                sx={{
                  display: 'flex',
                  justifyContent: msg.role === 'user' ? 'flex-end' : 'flex-start',
                }}
              >
                <Box
                  sx={{
                    maxWidth: '70%',
                    padding: 2,
                    borderRadius: 2,
                    backgroundColor: msg.role === 'user'
                      ? '#e3f2fd'
                      : msg.type === 'tool' ? '#fff3e0' : '#ffffff',
                    boxShadow: 1,
                  }}
                >
                  {msg.imageUrl && (
                    <Box sx={{ mb: 2 }}>
                      <img
                        src={msg.imageUrl}
                        alt="用户上传"
                        style={{
                          maxWidth: '100%',
                          borderRadius: '8px',
                          maxHeight: '300px',
                          objectFit: 'contain'
                        }}
                      />
                    </Box>
                  )}

                  <ReactMarkdown>
                    {msg.content || (loading && msg.role === 'assistant' ? '' : '')}
                  </ReactMarkdown>

                  {loading && msg.role === 'assistant' && msg.content === '' && (
                    <Box sx={{ display: 'flex', justifyContent: 'flex-end', mt: 1 }}>
                      <CircularProgress size={20} />
                    </Box>
                  )}
                </Box>
              </Box>
            ))
          )}
          <div ref={chatEndRef} />
        </Box>
      </Paper>

      {/* 输入区域 */}
      <Paper sx={{ padding: 2, borderRadius: 2 }}>
        <Stack direction="column" gap={2}>
          {/* 图片预览 */}
          {imagePreview && (
            <Box sx={{
              position: 'relative',
              border: '1px solid #ccc',
              borderRadius: 1,
              padding: 1,
              display: 'inline-block'
            }}>
              <img
                src={imagePreview}
                alt="预览"
                style={{ maxWidth: '100%', maxHeight: '150px', borderRadius: '4px' }}
              />
              <IconButton
                sx={{ position: 'absolute', top: 0, right: 0, bgcolor: 'rgba(255,255,255,0.7)' }}
                onClick={clearImage}
              >
                <ClearIcon />
              </IconButton>
            </Box>
          )}

          <Stack direction="row" gap={2} alignItems="flex-end">
            <TextField
              fullWidth
              variant="outlined"
              placeholder="请输入Flink相关问题..."
              value={message}
              onChange={(e) => setMessage(e.target.value)}
              disabled={loading || session.isApprovalPending}
              multiline
              rows={2}
            />

            {/* 图片上传按钮 */}
            <label>
              <IconButton
                component="span"
                disabled={loading || session.isApprovalPending}
                color="primary"
              >
                <ImageIcon />
              </IconButton>
              <input
                type="file"
                accept="image/*"
                onChange={handleImageChange}
                style={{ display: 'none' }}
              />
            </label>

            {/* 发送按钮 */}
            <Button
              variant="contained"
              color="primary"
              onClick={handleSendMessage}
              disabled={loading || session.isApprovalPending || (!message.trim() && !image)}
              endIcon={<SendIcon />}
            >
              发送
            </Button>
          </Stack>
        </Stack>
      </Paper>

      {/* 审批对话框 */}
      <Dialog open={approvalDialogOpen} onClose={() => setApprovalDialogOpen(false)}>
        <DialogTitle>AI回复审批</DialogTitle>
        <DialogContent>
          <Typography gutterBottom>
            系统评估后认为回复可能不够准确，请确认是否批准当前回复：
          </Typography>
          <TextField
            fullWidth
            label="输入 approve 或 rejected"
            value={approvalInput}
            onChange={(e) => setApprovalInput(e.target.value)}
            margin="normal"
          />
        </DialogContent>
        <DialogActions>
          <Button onClick={() => setApprovalDialogOpen(false)}>取消</Button>
          <Button
            onClick={handleApprovalSubmit}
            color="primary"
            disabled={!approvalInput || !['approve', 'rejected'].includes(approvalInput.toLowerCase())}
          >
            提交
          </Button>
        </DialogActions>
      </Dialog>

      {/* 提示框 */}
      <Snackbar
        open={snackbarOpen}
        autoHideDuration={3000}
        onClose={() => setSnackbarOpen(false)}
      >
        <Alert severity={snackbarSeverity} sx={{ width: '100%' }}>
          {snackbarMsg}
        </Alert>
      </Snackbar>
    </Box>
  );
};

export default ChatInterface;