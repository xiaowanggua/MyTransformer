import torch
from torch import nn
from einops import rearrange
import math
class Linear(nn.Module):
    def __init__(self, in_features, out_features, device=None, dtype=None):
        super().__init__()
        self.w= nn.Parameter(torch.zeros((in_features,out_features),device=device,dtype=dtype))
        std = 0.2/(in_features+out_features)
        torch.nn.init.trunc_normal_(self.w,0,std,-3*std,3*std)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x@self.w

class Embeddings(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, device=None, dtype=None):
        super().__init__()
        self.embedding = nn.Parameter(torch.zeros((num_embeddings,embedding_dim),device=device,dtype=dtype))
        torch.nn.init.trunc_normal_(self.embedding,0,1,-3,3)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.embedding[token_ids]

class RMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-5, device=None, dtype=None):
        super().__init__()
        self.d_model = d_model
        self.g = nn.Parameter(torch.ones(d_model,device=device,dtype=dtype))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        in_dtype = x.dtype
        x = x.to(torch.float32)
        rms = torch.rsqrt( x.pow(2).mean(keepdim=True,dim=-1) + self.eps)
        return ((x * rms) * self.g).to(in_dtype)
    
class SwiGLUFFN(nn.Module):
    # (silu(x@W1) * (x@W3))W2
    def silu(self,x):
        return x * torch.sigmoid(x)
    
    def __init__(self, d_model: int,d_ff: int,device=None, dtype=None):

        super().__init__()
        self.w1 = Linear(d_model,d_ff,device,dtype)
        self.w3 = Linear(d_model,d_ff,device,dtype)

        self.w2 = Linear(d_ff,d_model,device,dtype)

    def forward(self,x: torch.Tensor) -> torch.Tensor:
        return self.w2(((self.silu(self.w1(x))) * (self.w3(x))))


class RotaryPositionalEmbedding(nn.Module):
    def __init__(self, theta: float, d_k: int, max_seq_len: int, device=None):
        super().__init__()
        gettheta = lambda i,k: i/theta**((2*k - 2)/d_k)
        k_list = torch.arange(1,d_k//2+1,device=device,dtype=torch.float32).unsqueeze(0)
        i_list = torch.arange(0,max_seq_len,device=device,dtype=torch.float32).unsqueeze(1)
        cos = torch.cos(gettheta(i_list,k_list))
        sin = torch.sin(gettheta(i_list,k_list))
        self.register_buffer('cos', cos, persistent=False)
        self.register_buffer('sin', sin, persistent=False)

    def forward(self, x: torch.Tensor, token_positions: torch.Tensor) -> torch.Tensor:
        cos = self.cos[token_positions]
        sin = self.sin[token_positions]
        x_even = x[...,0::2] 
        x_odd = x[...,1::2]
        out_even = x_even * cos - x_odd * sin
        out_add = x_even * sin +  x_odd * cos
        return torch.stack((out_even,out_add),dim=-1).flatten(-2)

def softmax(x: torch.Tensor,dim :int = -1):
    expx = torch.exp(x - torch.max(x,dim=dim,keepdim=True).values)
    return expx / expx.sum(dim=dim,keepdim=True)

def scaled_dot_product_attention(Q: torch.tensor,K: torch.tensor,V: torch.tensor,mask: torch.BoolTensor = None) -> torch.Tensor:
    score = torch.einsum("...ik,...jk->...ij",Q,K)
    if mask is not None:
        score = score.masked_fill(~mask,float('-inf'))
    return softmax(score/math.sqrt(Q.shape[-1]))@V

class Multihead_self_attention(nn.Module):
        def __init__(self,num_heads: int,d_model: int,max_seq_len: int,device = None):
            super().__init__()
            self.num_heads = num_heads
            self.d_model = d_model
            self.d_qkv = d_model // num_heads
            self.W_Q = Linear(d_model,d_model,device=device)
            self.W_K = Linear(d_model,d_model,device=device)
            self.W_V = Linear(d_model,d_model,device=device)
            self.W_O = Linear(d_model,d_model,device=device)
            self.rope = RotaryPositionalEmbedding(theta=10000,d_k=self.d_qkv,max_seq_len=max_seq_len,device=device)

        def forward(self,x: torch.Tensor):
            position = torch.arange(0,x.shape[-2],device=x.device)
            Q = self.W_Q(x)
            K = self.W_K(x)
            V = self.W_V(x)
            Q = self.rope(rearrange(Q,'b ... s (h d)->b ... h s d',h = self.num_heads),position)
            K = self.rope(rearrange(K,'b ... s (h d)->b ... h s d',h = self.num_heads),position)
            V = rearrange(V,'b ... s (h d)->b ... h s d',h = self.num_heads)
            mask = ~torch.triu(torch.ones((x.shape[-2],x.shape[-2]),device=x.device),diagonal=1).bool()
            return self.W_O(rearrange(scaled_dot_product_attention(Q,K,V,mask=mask),'b ... h s d->b ... s (h d)'))