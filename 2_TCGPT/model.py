"""
References:
(1) nanoGPT
https://github.com/karpathy/nanoGPT
(2) blog about GPT implementation
https://devshahs.medium.com/build-gpt-with-me-implementing-gpt-from-scratch-step-by-step-b2efe4e2f7e0
(3) annotated transformer
https://nlp.seas.harvard.edu/annotated-transformer/
"""

import torch
from torch import nn
from torch.nn import functional as F
import numpy as np
import pickle
from tqdm import tqdm

device = 'cuda' if torch.cuda.is_available() else 'cpu'

with open('./dictionary/stoi_05.pkl', 'rb') as f:
    stoi = pickle.load(f)
with open('./dictionary/itos_05.pkl', 'rb') as f:
    itos = pickle.load(f)

max_len = 128 # maximum length of the track
state_size = len(stoi) # size of the state space
d_model = 512 # embedding size
d_k = 64
n_layers = 6
n_heads = 8
dropout = 0.2

def get_attn_pad_mask(inputs):
    """Find masked location in the input sequence

    Args:
        inputs (tensor): sequences in a batch (B, T)

    Returns:
        tensor: mask matrix with True and False (B, T, T)
    """

    batch_size, seq_len = inputs.size()
    # zero is the PAD token
    pad_attn_mask = inputs.data.eq(0).unsqueeze(1)  # (B, 1, T) True is masked
    return pad_attn_mask.expand(batch_size, seq_len, seq_len)  # (B, T, T)

def get_attn_subsequence_mask(seq):
    """Generate upper triangular mask matrix because decoder should not see the future

    Args:
        seq (tensor): sequences in a batch (B, T)

    Returns:
        tensor: mask matrix with 1 and 0 (B, T, T)
    """

    attn_shape = [seq.size(0), seq.size(1), seq.size(1)] # (B, T, T)
    subsequence_mask = np.triu(np.ones(attn_shape), k=1) # upper triangular matrix
    subsequence_mask = torch.from_numpy(subsequence_mask).byte()
    subsequence_mask = subsequence_mask.to(device)
    return subsequence_mask # (B, T, T)

# class ScaledDotProductAttention(nn.Module):
#     def __init__(self):
#         super().__init__()

#     def forward(self, Q, K, V, attn_mask):
#         """
#             Calculate attention score

#         Args:
#             Q (tensor): query for multi heads (B, nh, T, d_k)
#             K (tensor): key for multi heads   (B, nh, T, d_k)
#             V (tensor): value for multi heads (B, nh, T, d_k)
#             attn_mask (tensor): mask matrix   (B, nh, T, T)

#         Returns:
#             tensor: attention score
#         """

#         scores = Q @ K.transpose(-1, -2) / np.sqrt(d_k)  # (B, nh, T, T)
#         scores.masked_fill_(attn_mask, float('-inf'))  #  use -inf to fill True mask (B, nh, T, T)

#         attn = nn.Softmax(dim=-1)(scores)
#         context = attn @ V  # (B, nh, T, dk)
#         return context, attn

class MultiHeadAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.W_Q = nn.Linear(d_model, d_k * n_heads, bias=False)
        self.W_K = nn.Linear(d_model, d_k * n_heads, bias=False)
        self.W_V = nn.Linear(d_model, d_k * n_heads, bias=False)
        self.fc  = nn.Linear(n_heads * d_k, d_model, bias=False)
        self.attn_dropout = nn.Dropout(dropout)
        self.resi_dropout = nn.Dropout(dropout)

    def forward(self, input_Q, input_K, input_V, attn_mask):
        """Multi-head masked self-attention

        Args:
            input_Q (tensor): query (B, T, C)
            input_K (tensor): key (B, T, C)
            input_V (tensor): value (B, T, C)
            attn_mask (tensor): mask matrix (B, T, T)

        Returns:
            tensor: attention output (B, T, C)
        """

        batch_size = input_Q.size(0)
        # (B, T, C) -proj-> (B, T, nh*dk) -split-> (B, T, nh, dk) -trans-> (B, nh, T, dk)
        Q = self.W_Q(input_Q).view(batch_size, -1, n_heads, d_k).transpose(1, 2)  # (B, nh, T, dk)
        K = self.W_K(input_K).view(batch_size, -1, n_heads, d_k).transpose(1, 2)  # (B, nh, T, dk)
        V = self.W_V(input_V).view(batch_size, -1, n_heads, d_k).transpose(1, 2)  # (B, nh, T, dk)

        attn_mask = attn_mask.unsqueeze(1).repeat(1, n_heads, 1, 1)  # (B, nh, T, T)

        # calculate attention score
        scores = Q @ K.transpose(-1, -2) / np.sqrt(d_k)  # (B, nh, T, T)
        scores.masked_fill_(attn_mask, float('-inf'))  #  use -inf to fill True mask (B, nh, T, T)
        attn = nn.Softmax(dim=-1)(scores) # (B, nh, T, T)
        attn = self.attn_dropout(attn)
        context = attn @ V  # (B, nh, T, dk)
        
        context = context.transpose(1, 2).reshape(batch_size, -1, n_heads * d_k)  # (B, T, nh*dk)
        output = self.resi_dropout(self.fc(context))  # (B, T, C)
        return output, attn

class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(d_model, 4 * d_model, bias=False),
            nn.GELU(),
            nn.Linear(4 * d_model, d_model, bias=False),
            nn.Dropout(dropout)
        )
        
    def forward(self, inputs):
        """Feed forward net
        Args:
            inputs (tensor): (B, T, C)

        Returns:
            tensor: (B, T, C)
        """
        
        outputs = self.mlp(inputs)
        return outputs # (B, T, C)

class DecoderLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln_1 = nn.LayerNorm(d_model)
        self.dec_self_attn = MultiHeadAttention()
        self.ln_2 = nn.LayerNorm(d_model)
        self.mlp = MLP()

    def forward(self, dec_inputs, dec_self_attn_mask):
        """One decoder block: input -> layernorm -> attention -> layernorm -> MLP

        Args:
            dec_inputs (tensor): (B, T, C)
            dec_self_attn_mask (tensor): (B, T, T)

        Returns:
            tensor: (B, T, C), (B, nh, T, T)
        """
        
        residual = dec_inputs # update residual (B, T, C)
        dec_outputs = self.ln_1(dec_inputs) # layer normalization (B, T, C)
        dec_outputs, dec_self_attn = self.dec_self_attn(
            dec_outputs, dec_outputs, dec_outputs, dec_self_attn_mask
        ) # attention (B, T, C), (B, nh, T, T)
        dec_outputs = residual + dec_outputs # residual connection (B, T, C)

        residual = dec_outputs # update residual (B, T, C)
        dec_outputs = self.ln_2(dec_outputs) # layer normalization (B, T, C)
        dec_outputs = self.mlp(dec_outputs) # feed forward net (MLP) (B, T, C)
        dec_outputs = residual + dec_outputs # residual connection (B, T, C)
        return dec_outputs, dec_self_attn

class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.sta_emb = nn.Embedding(state_size, d_model)
        self.pos_emb = nn.Embedding(max_len, d_model)
        self.layers = nn.ModuleList([DecoderLayer() for _ in range(n_layers)])

    def forward(self, dec_inputs):
        """Stack up decoder layers. 

        Args:
            dec_inputs (tensor): (B, T)

        Returns:
            tensor: (B, T, C), (nl, B, nh, T, T)
        """
        
        seq_len = dec_inputs.size(1)
        pos = torch.arange(seq_len, dtype=torch.long, device=device) # [0, 1, 2 ... T-1] (1, T)
        pos = pos.unsqueeze(0).expand_as(dec_inputs)  # (B, T)

        dec_outputs = self.sta_emb(dec_inputs) + self.pos_emb(pos) # state embedding + position embedding (B, T, C)

        dec_self_attn_pad_mask = get_attn_pad_mask(dec_inputs) # pad mask (B, T, T)
        dec_self_attn_subsequence_mask = get_attn_subsequence_mask(dec_inputs)# upper triangular matrix (B, T, T)
        dec_self_attn_mask = torch.gt((dec_self_attn_pad_mask + dec_self_attn_subsequence_mask), 0) # (B, T, T)

        dec_self_attns = []
        for layer in self.layers:
            dec_outputs, dec_self_attn = layer(dec_outputs, dec_self_attn_mask) #（B, T, C), (B, nh, T, T)
            dec_self_attns.append(dec_self_attn) # (nl, B, nh, T, T)
        return dec_outputs, dec_self_attns

class GPT(nn.Module):
    def __init__(self):
        super().__init__()
        self.decoder = Decoder()
        self.proj = nn.Linear(d_model, state_size)

    def forward(self, dec_inputs):
        """Decoder + linear 

        Args:
            dec_inputs (tensor): (B, T)

        Returns:
            tensor: (B, T, state_size), (nl, B, nh, T, T)
        """

        dec_outputs, dec_self_attns = self.decoder(dec_inputs) # (B, T, C), (nl, B, nh, T, T)
        dec_logits = self.proj(dec_outputs) # (B, T, state_size)
        return dec_logits.view(-1, dec_logits.size(-1)), dec_self_attns

    # def greedy_decoder(self, dec_input):
    #     """Given the input find the most likely next token.

    #     Args:
    #         dec_input (tensor): (1, T)

    #     Returns:
    #         tensor: updated sequence ended with 1
    #     """

    #     terminal = False
    #     start_dec_len = len(dec_input[0])
       
    #     while not terminal :
    #         if len(dec_input[0]) - start_dec_len >= max_len-1:
    #             next_symbol = 1
    #             dec_input = torch.cat(
    #                 [dec_input.detach(), torch.tensor([[next_symbol]], dtype=dec_input.dtype)], -1
    #                 )
    #             break
    #         proj, _ = self(dec_input) # (B*T, state_size)
    #         prob = proj.squeeze(0).max(dim=-1, keepdim=False)[1]
    #         next_state = prob.data[-1]
    #         next_symbol = next_state
    #         if next_symbol == 1:
    #             terminal = True

    #         dec_input = torch.cat(
    #             [dec_input.detach(), torch.tensor([[next_symbol]], dtype=dec_input.dtype, device=device)], -1)

    #     return dec_input

    # def random_decoder(self, dec_input, top_k=3):
    #     terminal = False
    #     start_dec_len = len(dec_input[0])

    #     while not terminal:
    #         if len(dec_input[0]) - start_dec_len > 128:
    #             next_symbol = 1
    #             dec_input = torch.cat(
    #                 [dec_input.detach(), torch.tensor([[next_symbol]], dtype=dec_input.dtype, device=device)], -1)
    #             break
            
    #         with torch.no_grad():
    #             dec_outputs, _ = self.decoder(dec_input)
    #             projected = self.projection(dec_outputs)
            
    #         a = projected.to(device)
    #         b = a.squeeze(0)[-1]
    #         c, idx1 = torch.sort(b, descending=True)
    #         c = np.array((c[:top_k]))**2
    #         idx1 = np.array(idx1[:top_k])

    #         sum = 0
    #         for i in c:
    #             sum += i

    #         d = sum * random.uniform(0, 1)

    #         for i, j in enumerate(c):
    #             d -= j
    #             if d <= 0:
    #                 next_word = idx1[i]
    #                 break
            
    #         next_symbol = next_word
    #         if next_symbol == 1:
    #             terminal = True
            
    #         dec_input = torch.cat(
    #             [dec_input.detach(), torch.tensor([[next_symbol]], dtype=dec_input.dtype, device=device)], -1
    #         )

    #     return dec_input

    def generate(self, genesis):
        
        trackid = [stoi[genesis]]
        trackid = torch.tensor(trackid, dtype=torch.long, device=device).unsqueeze(0)
        
        terminal = False
        start_dec_len = len(trackid[0])
        while not terminal :
            if len(trackid[0]) - start_dec_len >= max_len-1:
                next_symbol = 1
                trackid = torch.cat(
                    [trackid.detach(), torch.tensor([[next_symbol]], dtype=track.dtype, device=device)], -1
                )
                break

            proj, _ = self(track) # (T, state_size)
            prob = proj.squeeze(0).max(dim=-1, keepdim=False)[1] # sequence of size T
            next_state = prob.data[-1]
            next_symbol = next_state
            trackid = torch.cat(
                [trackid.detach(), torch.tensor([[next_symbol]], dtype=track.dtype, device=device)], -1
            )
            
            if next_symbol == 1:
                terminal = True

        trackid = trackid.squeeze(0)
        track = [itos[int(id)] for id in trackid]
       
        return track
