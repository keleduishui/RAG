export interface ChatMessage {
  id: string;
  role: 'user' | 'assistant' | 'system';
  content: string;
  imageUrl?: string;
  type: 'text' | 'image' | 'approval' | 'tool';
}

export interface ChatSession {
  sessionId: string;
  messages: ChatMessage[];
  isApprovalPending: boolean;
}