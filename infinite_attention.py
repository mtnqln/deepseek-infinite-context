import torch
import torch.nn as nn
import math

class InfiniteAttention(nn.Module):
    """
    Standard Scaled Dot-Product Attention.
    In the 'DeepSeek-OCR' paradigm, the 'Keys' and 'Values' come from the 
    Compressed Visual Tokens (the long document), while the 'Query' is the user's question.
    """
    def __init__(self, dim=256, heads=4):
        super().__init__()
        self.dim = dim
        self.heads = heads
        self.head_dim = dim // heads
        self.scale = self.head_dim ** -0.5
        
        self.to_q = nn.Linear(dim, dim, bias=False)
        self.to_k = nn.Linear(dim, dim, bias=False)
        self.to_v = nn.Linear(dim, dim, bias=False)
        
        self.to_out = nn.Linear(dim, dim)

    def forward(self, query_tokens, visual_context_tokens):
        """
        query_tokens: (Batch, Seq_Q, Dim) -> e.g. user text question embedding
        visual_context_tokens: (Batch, Seq_K, Dim) -> The compressed document image
        """
        B, Q, _ = query_tokens.shape
        B, K, _ = visual_context_tokens.shape
        
        # Projections
        q = self.to_q(query_tokens)
        k = self.to_k(visual_context_tokens)
        v = self.to_v(visual_context_tokens)
        
        # Split heads: (B, Seq, Heads, Head_Dim)
        q = q.view(B, Q, self.heads, self.head_dim).transpose(1, 2)
        k = k.view(B, K, self.heads, self.head_dim).transpose(1, 2)
        v = v.view(B, K, self.heads, self.head_dim).transpose(1, 2)
        
        # Attention: Softmax(QK^T / scale)
        dots = torch.matmul(q, k.transpose(-1, -2)) * self.scale
        attn = dots.softmax(dim=-1)
        
        # Aggregate Values
        out = torch.matmul(attn, v)
        
        # Merge heads
        out = out.transpose(1, 2).contiguous().view(B, Q, self.dim)
        return self.to_out(out), attn
