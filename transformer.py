import torch
from modules import Linear,Multihead_self_attention,RMSNorm,SwiGLUFFN,Embeddings,softmax
from torch import nn

class TransformerBlock(nn.Module):
    def __init__(self,d_model: int,num_heads: int,d_ff: int,max_seq_len: int,device = None):
        super().__init__()
        self.attn_rms = RMSNorm(d_model,device=device)
        self.ffn_rms = RMSNorm(d_model,device=device)

        self.multihead_attention = Multihead_self_attention(num_heads,d_model,max_seq_len,device=device)
        self.ffn = SwiGLUFFN(d_model,d_ff,device)
    def forward(self,x):
        attn_residual = x + self.multihead_attention(self.attn_rms(x))
        ffn_residual = attn_residual + self.ffn(self.ffn_rms(attn_residual))
        return ffn_residual
    
class Transformer(nn.Module):
    def __init__(self,vocab_size: int,context_length: int,num_layers: int,d_model: int,d_ff: int,num_heads: int,device = None):
        super().__init__()
        self.embed = Embeddings(vocab_size,d_model,device=device)
        self.blocks = nn.ModuleList([TransformerBlock(d_model,num_heads,d_ff,context_length,device) for i in range(num_layers)])
        self.norm = RMSNorm(d_model,device=device)
        self.out = Linear(d_model,vocab_size,device=device)

        
    def forward(self,x: torch.Tensor):
        x = self.embed(x)
        for block in self.blocks:
            x = block(x)
        x = self.norm(x)
        return self.out(x)

