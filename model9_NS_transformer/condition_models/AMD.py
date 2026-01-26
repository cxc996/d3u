from typing import Optional
import torch
from torch import nn
from torch import Tensor
from .common import RevIN, DDI, MDM
from .tsmoe import AMS

class Model(nn.Module):
    """
    AMD (Adaptive Multi-scale Decomposition) Model wrapper for D3U Framework
    
    This wrapper adapts the AMD architecture to work with D3U's condition model interface,
    supporting time series forecasting with adaptive multi-scale features and MoE routing.
    """
    
    def __init__(self, configs, **kwargs):
        super().__init__()
        
        # Load parameters from D3U configs
        c_in = configs.enc_in
        self.enc_in = configs.enc_in
        context_window = configs.seq_len
        target_window = configs.pred_len
        
        # AMD specific parameters (with fallback defaults)
        n_block = getattr(configs, 'amd_n_block', 4)
        dropout = getattr(configs, 'dropout', 0.1)
        patch = getattr(configs, 'amd_patch', 12)
        k = getattr(configs, 'amd_k', 3)
        c = getattr(configs, 'amd_c', 2)
        alpha = getattr(configs, 'amd_alpha', 0.0)
        norm = getattr(configs, 'amd_norm', True)
        layernorm = getattr(configs, 'amd_layernorm', True)
        
        # Target slice (None means use all features)
        self.target_slice = None
        self.norm = norm
        
        # Input shape: [seq_len, feature_num]
        input_shape = (context_window, c_in)
        
        # RevIN normalization
        if self.norm:
            self.rev_norm = RevIN(c_in)
        
        # Past mixing module (Multi-scale temporal encoding)
        self.pastmixing = MDM(input_shape, k=k, c=c, layernorm=layernorm)
        
        # DDI (Dynamic Decomposition & Integration) blocks
        self.fc_blocks = nn.ModuleList([
            DDI(input_shape, dropout=dropout, patch=patch, alpha=alpha, layernorm=layernorm)
            for _ in range(n_block)
        ])
        
        # Adaptive Mixture of Subspaces (MoE routing)
        self.moe = AMS(input_shape, target_window, ff_dim=2048, dropout=dropout, 
                       num_experts=8, top_k=2)
        
        # Store config for later use
        self.pred_len = target_window
        self.seq_len = context_window
        
    def forward(self, x, batch_x_mark=None, dec_inp=None, batch_y_mark=None):
        """
        Forward pass for AMD model
        
        Args:
            x: Input tensor [batch_size, seq_len, feature_num]
            batch_x_mark: Time stamps (not used in AMD, kept for interface compatibility)
            dec_inp: Decoder input (not used in AMD)
            batch_y_mark: Target time stamps (not used in AMD)
            
        Returns:
            x: Predictions [batch_size, pred_len, feature_num]
            moe_loss: MoE routing loss
            enc_out: Encoder output for conditioning [batch_size, feature_num, pred_len]
        """
        # Input shape: [batch_size, seq_len, feature_num]
        
        # Layer normalization
        if self.norm:
            x = self.rev_norm(x, 'norm')
        
        # Transpose for AMD processing: [batch_size, feature_num, seq_len]
        x = torch.transpose(x, 1, 2)
        
        # Extract multi-scale temporal embeddings
        time_embedding = self.pastmixing(x)
        
        # Process through DDI blocks
        for fc_block in self.fc_blocks:
            x = fc_block(x)
        
        # MoE routing: seq_len -> pred_len
        x, moe_loss = self.moe(x, time_embedding)
        
        # Store encoder output for conditioning (before denorm)
        # Shape: [batch_size, feature_num, pred_len]
        enc_out = x.clone()
        
        # Transpose back: [batch_size, pred_len, feature_num]
        x = torch.transpose(x, 1, 2)
        
        # Denormalization
        if self.norm:
            x = self.rev_norm(x, 'denorm', self.target_slice)
        
        # Apply target slice if specified
        if self.target_slice:
            x = x[:, :, self.target_slice]
        
        # Return format compatible with D3U:
        # - x: predictions [batch_size, pred_len, feature_num]
        # - moe_loss: auxiliary loss for MoE routing
        # - enc_out: encoder features for conditioning [batch_size, feature_num, pred_len]
        return x, moe_loss, enc_out
