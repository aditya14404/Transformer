import torch
import torch.nn as nn
import math

class InputEmbeddings(nn.Module):
    def __init__(self,d_model: int,vocab_size: int):
        super().__init__()
        self.d_model = d_model
        self.vocab_size = vocab_size
        self.layer = nn.Embedding(vocab_size,d_model)
    def forward(self,x):
        return self.layer(x) * math.sqrt(self.d_model)

class PositionalEmbedding(nn.Module):
    def __init__(self,d_model: int,seq_len: int,dropout: float = 0.2):
        super().__init__()
        self.d_model = d_model
        self.seq_len = seq_len
        self.dropout = nn.Dropout(dropout)

        pe = torch.zeros(seq_len,d_model)
        pos = torch.arange(0,seq_len,dtype = torch.float).unsqueeze(1) # (seq_len,1)
        div = torch.exp((torch.arange(0,d_model,2).float() * (-4.0 * math.log(10.0))) / d_model)
        pe[:,0::2] = torch.sin(pos * div)
        pe[1:,1::2] = torch.cos(pos * div)

        pe = pe.unsqueeze(0) # (batch_size,seq_len,d_model)
        self.register_buffer("pe",pe)
    def forward(self,x):
        x = x + (self.pe[:,:x.shape[1],:]).requires_grad_(False)
        return  self.dropout(x)

class LayerNormalization(nn.Module):
    def __init__(self,eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.gamma = nn.Parameter(torch.ones(1))
        self.beta = nn.Parameter(torch.zeros(1))
    def forward(self,x):
        mean = x.mean(dim = -1,keepdim = True)
        var = x.var(dim = -1,keepdim = True,unbiased = False)
        x = (x - mean) / torch.sqrt(var + self.eps)
        return self.gamma * x + self.beta

class FeedForwardBlock(nn.Module):
    def __init__(self,d_ffn: int,d_model: int,dropout: float = 0.2):
        super().__init__()
        self.d_ffn = d_ffn
        self.d_model = d_model
        self.linear = nn.Sequential(
            nn.Linear(d_model,d_ffn),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_ffn,d_model)
        )
    def forward(self,x):
        return self.linear(x)

class MultiHeadAttention(nn.Module):
    def __init__(self,d_model: int,h: int,dropout: float = 0.2):
        super().__init__()
        self.d_model = d_model
        self.num_heads = h
        assert d_model%h == 0,"d_model is not divisible by num_heads!"
        self.d_k = d_model // h

        self.Wq = nn.Linear(d_model,d_model)
        self.Wv = nn.Linear(d_model,d_model)
        self.Wk = nn.Linear(d_model,d_model)
        self.Wo = nn.Linearn(d_model,d_model)

        self.dropout = nn.Dropout(dropout)
    @staticmethod
    def attention(query,key,value,mask = None,dropout = 0.2):
        d_k = query.shape[-1]
        attention_scores = torch.matmul(query,key.transpose(-2,-1)) / math.sqrt(d_k)

        if mask:
            attention_scores = attention_scores.masked_fill(mask == 0,float('-inf'))
        if dropout:
            attention_scores = dropout(attention_scores)

        attention_scores = torch.softmax(attention_scores,dim = -1)
        output = torch.matmul(attention_scores,value)

        return output,attention_scores
    def forward(self,q,k,v,mask = None):
        query = self.Wq(q)
        key = self.Wk(k)
        value = self.Wv(v)

        #(batch_size,seq_len,d_model) -> (batch_size,seq_len,h,d_k) -> (batch_size,h,seq_len,d_k)
        query = query.view(query.shape[0],query.shape[1],self.h,self.d_k).transpose(1,2)
        key = key.view(key.shape[0],key.shape[1],self.h,self.d_k).transpose(1,2)
        value = value.view(value.shape[0],value.shape[1],self.h,self.d_k).transpose(1,2)

        x,attention_scores = MultiHeadAttention.attention(query,key,value,mask,self.dropout)
        x.transpose(1,2).contiguous().view(x.shape[0],-1,self.h * self.d_k)
        return self.Wo(x)

class ResidualConnection(nn.Module):
    def __init__(self,dropout:float = 0.2):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.norm = LayerNormalization()
    def forward(self,x,sublayer):
        return x + self.dropout(sublayer(self.norm(x)))

class EncoderBlock(nn.Module):
    def __init__(self,self_attention_block: MultiHeadAttention,feed_forward_block: FeedForwardBlock,dropout: float = 0.2):
        super().__init__()
        self.self_attention_block = self_attention_block
        self.feed_forward_block = feed_forward_block
        self.residual_connections = nn.ModuleList([ResidualConnection(dropout),ResidualConnection(dropout)])
    def forward(self,x,src_mask = None):
        x = self.residual_connections[0](x,lambda x:self.self_attention_block(x,x,x,src_mask))
        x = self.residual_connections[1](x,self.feed_forward_block)
        return x

class Encoder(nn.Module):
    def __init__(self,layers: nn.ModuleList):
        super().__init__()
        self.layers = layers
        self.norm = LayerNormalization()
    def forward(self,x,src_mask = None):
        for layer in self.layers:
            x = layer(x,src_mask)
        return self.norm(x)

class DecoderBlock(nn.Module):
    def __init_(self,cross_attention_block: MultiHeadAttention,masked_self_attention_block: MultiHeadAttention,feed_forward_block: FeedForwardBlock,dropout:float = 0.2):
        super().__init__()
        self.masked_self_attention_block = masked_self_attention_block
        self.cross_attention_block = cross_attention_block
        self.feed_forward_block = feed_forward_block

        self.residual_connections = nn.ModuleList([ResidualConnection(dropout) for _ in range(3)])
    def forward(self,x,encoder_output,src_mask = None,trg_mask = None):
        x = self.residual_connections[0](x,lambda x:self.masked_self_attention_block(x,x,x,trg_mask))
        x = self.residual_connections[1](x,lambda x:self.cross_attention_block(x,encoder_output,encoder_output,src_mask))
        x = self.residual_connections[0](x,self.feed_forward_block)
        return x

class Decoder(nn.Module):
    def __init__(self,layers: nn.ModuleList):
        super().__init__()
        self.layers = layers
        self.norm = LayerNormalization()
    def forward(self,x,encoder_output,src_mask = None,trg_mask = None):
        for layer in self.layers:
            x = layer(x,encoder_output,src_mask,trg_mask)
        return self.norm(x)

class ProjectionLayer(nn.Module):
    def __init__(self,d_model: int,vocab_size: int):
        super().__init__()
        self.linear = nn.Linear(d_model,vocab_size)
    def forward(self,x):
        return torch.log_softmax(self.linear(x),dim = -1)

class Transformer(nn.Module):
    def __init__(self,encoder: Encoder,decoder: Decoder,src_embed: InputEmbeddings,trg_embed: InputEmbeddings,src_pos: PositionalEmbedding,trg_pos: PositionalEmbedding,projection_layer: ProjectionLayer):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.projection_layer = projection_layer
        self.src_embed = src_embed
        self.trg_embed = trg_embed
        self.src_pos = src_pos
        self.trg_pos = trg_pos
    def encode(self,src,src_mask):
        src = self.src_embed(src)
        src = self.src_pos(src)
        return self.encoder(src,src_mask)
    def decode(self,trg,encoder_output,src_mask,trg_mask):
        trg = self.trg_embed(trg)
        trg = self.trg_pos(trg)
        return self.decoder(trg,encoder_output,src_mask,trg_mask)
    def project(self,output):
        return self.projection_layer(output)

def build_transformer(src_vocab: torch.tensor,trg_vocab: torch.tensor,src_seq_len: int,trg_seq_len: int,d_ffn: int,N: int = 6,d_model: int = 512,h: int = 8,dropout:float = 0.2):
    src_embed = InputEmbeddings(d_model,src_vocab)
    trg_embed = InputEmbeddings(d_model,trg_vocab)
    src_pos = PositionalEmbedding(d_model,src_seq_len,dropout)
    trg_pos = PositionalEmbedding(d_model,trg_seq_len,dropout)
    encoder_layers = nn.ModuleList([EncoderBlock(MultiHeadAttention(d_model,h,dropout),FeedForwardNetwork(d_ffn,dropout),dropout) for _ in range(N)])
    decoder_layers = nn.ModuleList([DecoderBlock(MultiHeadAttention(d_model,h,dropout),MultiHeadAttention(d_model,h,dropout),FeedForwardNetwork(d_ffn,dropout),dropout) for _ in range(N)])

    encoder = Encoder(encoder_layers)
    decoder = Decoder(decoder_layers)
    projection_layer = ProjectionLayer(d_model,trg_vocab)

    transformer = Transformer(encoder,decoder,src_embed,trg_embed,src_pos,trg_pos,projection_layer)

    for p in transformer.parameters():
        if p.dim() > 1:
            nn.init.xavier_uniform_(p)
    
    return transformer
