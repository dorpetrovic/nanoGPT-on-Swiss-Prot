import torch 
import torch.nn as nn
import torch.nn.functional as F
from config import (VOCAB_SIZE, N_EMBED, N_HEADS, 
                    HEAD_SIZE, BLOCK_SIZE, BATCH_SIZE,
                    N_LAYERS, DROPOUT)


device = 'cuda' if torch.cuda.is_available() else 'cpu'
#Batch, Time, Channel


class SelfAttention(nn.Module):
    def __init__(self,n_embed, head_size):
        super().__init__()
        self.W_q = nn.Linear(n_embed, head_size, bias=False)
        self.W_k = nn.Linear(n_embed, head_size, bias=False)
        self.W_v = nn.Linear(n_embed, head_size, bias=False)
        self.register_buffer('tril', torch.tril(torch.ones(BLOCK_SIZE,BLOCK_SIZE)))
        self.dropout = nn.Dropout(DROPOUT)

    def forward(self,x):
        B,T,C = x.shape
        Q = self.W_q(x)
        K = self.W_k(x)
        V = self.W_v(x)

        wei = Q @ K.transpose(-2,-1) * C**-0.5
        wei = wei.masked_fill(self.tril[:T,:T]==0, float('-inf'))
        wei = F.softmax(wei, dim = -1)
        wei = self.dropout(wei)
        out = wei @ V
        return out 

class MultiHeadAttention(nn.Module):
    def __init__(self, n_embed, n_heads):
        super().__init__()
        self.n_heads = n_heads
        self.n_embed = n_embed
        head_size = n_embed // n_heads
        self.heads = nn.ModuleList([SelfAttention(n_embed,HEAD_SIZE) for _ in range(N_LAYERS)])   
        self.proj =  nn.Linear(n_embed,n_embed)
        self.dropout = nn.Dropout(DROPOUT)

    def forward(self,x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        out = self.proj(out)
        out = self.dropout(out)
        return out 
    
class FeedForward(nn.Module):
    def __init__(self,n_embed):
        super().__init__()
        self.ff = nn.Sequential(
            nn.Linear(n_embed,4*n_embed),
            nn.ReLU(),
            nn.Linear(4*n_embed,n_embed),
            nn.Dropout(DROPOUT)
          )
    def forward(self,x):
        return self.ff(x)

class Block(nn.Module):
    def __init__(self,n_embed, n_heads):
        super().__init__()
        self.attn  = MultiHeadAttention(n_embed, n_heads)
        self.ff = FeedForward(n_embed)
        self.ln1 = nn.LayerNorm(n_embed)
        self.ln2 = nn.LayerNorm(n_embed)
        
    def forward(self,x):
        x = x + self.attn(self.ln1(x))
        x = x + self.ff(self.ln2(x))
        return x

class ProteinGPT(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size,N_EMBED)
        self.position_embeding = nn.Embedding(BLOCK_SIZE,N_EMBED)
        self.heads = nn.Sequential(
            # Block(N_EMBED, N_HEADS),
            # Block(N_EMBED, N_HEADS),
            # Block(N_EMBED, N_HEADS),
            *[Block(N_EMBED, N_HEADS) for _ in range(N_LAYERS)],
            nn.LayerNorm(N_EMBED)
        )
        self.linear = nn.Linear(N_EMBED, vocab_size)


    def forward(self, idx, targets=None):
        B,T = idx.shape
        token_embed = self.token_embedding(idx)
        position_embed = self.position_embeding(torch.arange(T, device=idx.device))
        x = token_embed + position_embed
        x = self.heads(x) 
        logits = self.linear(x)

        if targets is None:
            return logits, None
        
        B, T, C = logits.shape
        loss = F.cross_entropy(
            logits.view(B*T,C), #cross entorpy expects (N,num_classes)
            targets.view(B*T)
            )

        return logits, loss
