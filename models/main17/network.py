"""Historical network class extracted without running the training module."""
import torch
from torch import nn

class TransformerModel(nn.Module):
    def __init__(self, input_dim, output_dim, dim_model, num_heads, num_layers, dropout=0.5):
        super(TransformerModel, self).__init__()
        self.transformer = nn.Transformer(
            d_model=dim_model, 
            nhead=num_heads, 
            num_encoder_layers=num_layers, 
            num_decoder_layers=num_layers, 
            dropout=dropout
        )
        self.fc_in = nn.Linear(input_dim, dim_model)
        self.fc_out = nn.Linear(dim_model, output_dim)

    def forward(self, src):
        src = self.fc_in(src)
        src = src.unsqueeze(1)  # Add sequence length dimension
        tgt = src.clone()
        output = self.transformer(src, tgt)
        output = self.fc_out(output.squeeze(1))
        return output
