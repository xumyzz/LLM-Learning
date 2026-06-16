import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import numpy as np


class PositionalEncoding(nn.Module):

    def __init__(self,d_model,max_len=5000,dropout=0.1):

        super().__init__()
        self.dropout = nn.Dropout(dropout)
        position =torch.arange(0,max_len).unsqueeze(1)

        div_term = torch.exp(
            torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model)
        )

        pe = torch.zeros(max_len,d_model)

        pe[:,0::2] = torch.sin(position*div_term)
        pe[:,1::2] = torch.cos(position*div_term)

        pe = pe.unsqueeze(0)

        self.register_buffer('pe',pe,persistent=False)

    def forward(self,x):

        x =x + self.pe[:,:x.size(1),:]
        return self.dropout(x)


class FeedForward(nn.Module):

    def __init__(self,d_model=512,d_ff=2048,dropout=0.1):

        super().__init__()
        self.linear1 = nn.Linear(d_model,d_ff)
        self.linear2 = nn.Linear(d_ff,d_model)
        self.dropout = nn.Dropout(dropout)


    def forward(self,x):
        return self.linear2(self.dropout(F.relu(self.linear1(x))))