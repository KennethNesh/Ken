"""
Attention Mechanisms for ECG Signal Analysis
Includes Multi-Head Self-Attention, Channel Attention, and Temporal Attention
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple

from config import AttentionConfig


class PositionalEncoding(nn.Module):
    """
    Sinusoidal Positional Encoding for temporal sequence data
    """
    
    def __init__(self, d_model: int, max_len: int = 5000, dropout: float = 0.1):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)
        
        # Create positional encoding matrix
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # (1, max_len, d_model)
        
        self.register_buffer('pe', pe)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Tensor of shape (batch, seq_len, d_model)
        """
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


class MultiHeadSelfAttention(nn.Module):
    """
    Multi-Head Self-Attention mechanism for capturing global dependencies
    """
    
    def __init__(self, 
                 d_model: int,
                 num_heads: int = 8,
                 dropout: float = 0.1,
                 bias: bool = True):
        super(MultiHeadSelfAttention, self).__init__()
        
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.scale = self.head_dim ** -0.5
        
        # Linear projections
        self.q_proj = nn.Linear(d_model, d_model, bias=bias)
        self.k_proj = nn.Linear(d_model, d_model, bias=bias)
        self.v_proj = nn.Linear(d_model, d_model, bias=bias)
        self.out_proj = nn.Linear(d_model, d_model, bias=bias)
        
        self.dropout = nn.Dropout(dropout)
        self.attention_weights = None
    
    def forward(self, 
                x: torch.Tensor, 
                mask: Optional[torch.Tensor] = None,
                return_attention: bool = False) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Args:
            x: Input tensor of shape (batch, seq_len, d_model)
            mask: Optional attention mask
            return_attention: Whether to return attention weights
            
        Returns:
            Output tensor and optionally attention weights
        """
        batch_size, seq_len, _ = x.shape
        
        # Linear projections and reshape for multi-head
        q = self.q_proj(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        
        # Scaled dot-product attention
        attn_scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        
        if mask is not None:
            attn_scores = attn_scores.masked_fill(mask == 0, float('-inf'))
        
        attn_weights = F.softmax(attn_scores, dim=-1)
        attn_weights = self.dropout(attn_weights)
        self.attention_weights = attn_weights
        
        # Apply attention to values
        attn_output = torch.matmul(attn_weights, v)
        
        # Reshape and project output
        attn_output = attn_output.transpose(1, 2).contiguous().view(
            batch_size, seq_len, self.d_model
        )
        output = self.out_proj(attn_output)
        
        if return_attention:
            return output, attn_weights
        return output, None


class ChannelAttention(nn.Module):
    """
    Channel Attention module for emphasizing important ECG leads
    Based on SE-Net style attention
    """
    
    def __init__(self, num_channels: int, reduction_ratio: int = 4):
        super(ChannelAttention, self).__init__()
        
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.max_pool = nn.AdaptiveMaxPool1d(1)
        
        # Shared MLP
        self.mlp = nn.Sequential(
            nn.Linear(num_channels, num_channels // reduction_ratio, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(num_channels // reduction_ratio, num_channels, bias=False)
        )
        
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input tensor of shape (batch, channels, seq_len)
            
        Returns:
            Channel attention refined tensor
        """
        batch_size, channels, _ = x.shape
        
        # Global average pooling
        avg_out = self.avg_pool(x).view(batch_size, channels)
        avg_out = self.mlp(avg_out)
        
        # Global max pooling
        max_out = self.max_pool(x).view(batch_size, channels)
        max_out = self.mlp(max_out)
        
        # Combine and apply attention
        attention = self.sigmoid(avg_out + max_out).unsqueeze(-1)
        
        return x * attention


class TemporalAttention(nn.Module):
    """
    Temporal Attention module for focusing on important time segments
    """
    
    def __init__(self, d_model: int, dropout: float = 0.1):
        super(TemporalAttention, self).__init__()
        
        self.attention = nn.Sequential(
            nn.Conv1d(d_model, d_model // 4, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv1d(d_model // 4, 1, kernel_size=1),
        )
        
        self.softmax = nn.Softmax(dim=-1)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: Input tensor of shape (batch, channels, seq_len)
            
        Returns:
            Attention weighted tensor and attention weights
        """
        # Compute attention scores
        attn_scores = self.attention(x)  # (batch, 1, seq_len)
        attn_weights = self.softmax(attn_scores)
        attn_weights = self.dropout(attn_weights)
        
        # Apply attention
        attended = x * attn_weights
        
        return attended, attn_weights.squeeze(1)


class SpatioTemporalAttention(nn.Module):
    """
    Combined Spatial (Channel) and Temporal Attention
    """
    
    def __init__(self, 
                 num_channels: int, 
                 d_model: int,
                 reduction_ratio: int = 4,
                 dropout: float = 0.1):
        super(SpatioTemporalAttention, self).__init__()
        
        self.channel_attention = ChannelAttention(num_channels, reduction_ratio)
        self.temporal_attention = TemporalAttention(d_model, dropout)
        
        # Learnable combination weights
        self.alpha = nn.Parameter(torch.tensor(0.5))
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, dict]:
        """
        Args:
            x: Input tensor of shape (batch, channels, seq_len)
            
        Returns:
            Attended tensor and attention information
        """
        # Channel attention
        channel_attended = self.channel_attention(x)
        
        # Temporal attention
        temporal_attended, temporal_weights = self.temporal_attention(x)
        
        # Combine with learnable weight
        alpha = torch.sigmoid(self.alpha)
        output = alpha * channel_attended + (1 - alpha) * temporal_attended
        
        attention_info = {
            'temporal_weights': temporal_weights,
            'alpha': alpha.item()
        }
        
        return output, attention_info


class ECGTransformerBlock(nn.Module):
    """
    Transformer block adapted for ECG signal processing
    """
    
    def __init__(self, 
                 d_model: int,
                 num_heads: int = 8,
                 ff_dim: int = None,
                 dropout: float = 0.1,
                 activation: str = 'gelu'):
        super(ECGTransformerBlock, self).__init__()
        
        ff_dim = ff_dim or d_model * 4
        
        # Multi-head self-attention
        self.self_attention = MultiHeadSelfAttention(
            d_model=d_model,
            num_heads=num_heads,
            dropout=dropout
        )
        
        # Feed-forward network
        self.ff_network = nn.Sequential(
            nn.Linear(d_model, ff_dim),
            nn.GELU() if activation == 'gelu' else nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(ff_dim, d_model),
            nn.Dropout(dropout)
        )
        
        # Layer normalization
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, 
                x: torch.Tensor, 
                mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            x: Input tensor of shape (batch, seq_len, d_model)
            mask: Optional attention mask
            
        Returns:
            Output tensor of same shape
        """
        # Self-attention with residual
        attn_output, _ = self.self_attention(x, mask)
        x = self.norm1(x + self.dropout(attn_output))
        
        # Feed-forward with residual
        ff_output = self.ff_network(x)
        x = self.norm2(x + ff_output)
        
        return x


class AttentionModule(nn.Module):
    """
    Complete Attention Module combining all attention mechanisms
    for ECG-based CAD detection
    """
    
    def __init__(self, config: AttentionConfig = None):
        super(AttentionModule, self).__init__()
        
        self.config = config or AttentionConfig()
        
        # Positional encoding
        self.use_positional = self.config.use_positional_encoding
        if self.use_positional:
            self.positional_encoding = PositionalEncoding(
                d_model=self.config.attention_dim,
                dropout=self.config.dropout_rate
            )
        
        # Multi-head self-attention layers
        self.attention_layers = nn.ModuleList([
            ECGTransformerBlock(
                d_model=self.config.attention_dim,
                num_heads=self.config.num_heads,
                dropout=self.config.dropout_rate
            )
            for _ in range(2)  # 2 transformer blocks
        ])
        
        # Spatio-temporal attention
        self.spatio_temporal = SpatioTemporalAttention(
            num_channels=self.config.attention_dim,
            d_model=self.config.attention_dim,
            dropout=self.config.dropout_rate
        )
        
        # Output projection
        self.output_proj = nn.Linear(
            self.config.attention_dim, 
            self.config.attention_dim
        )
    
    def forward(self, 
                x: torch.Tensor, 
                return_attention: bool = False) -> Tuple[torch.Tensor, Optional[dict]]:
        """
        Args:
            x: Input tensor of shape (batch, channels, seq_len)
            return_attention: Whether to return attention information
            
        Returns:
            Attended tensor and optionally attention information
        """
        batch_size, channels, seq_len = x.shape
        
        # Reshape for transformer: (batch, seq_len, channels)
        x_transformed = x.permute(0, 2, 1)
        
        # Apply positional encoding
        if self.use_positional:
            x_transformed = self.positional_encoding(x_transformed)
        
        # Apply transformer attention layers
        for layer in self.attention_layers:
            x_transformed = layer(x_transformed)
        
        # Reshape back: (batch, channels, seq_len)
        x_out = x_transformed.permute(0, 2, 1)
        
        # Apply spatio-temporal attention
        x_out, attention_info = self.spatio_temporal(x_out)
        
        if return_attention:
            return x_out, attention_info
        return x_out, None


class CrossLeadAttention(nn.Module):
    """
    Cross-Lead Attention for capturing relationships between different ECG leads
    Important for comprehensive cardiac analysis
    """
    
    def __init__(self, num_leads: int = 15, d_model: int = 64, num_heads: int = 3):
        super(CrossLeadAttention, self).__init__()
        
        self.num_leads = num_leads
        self.d_model = d_model
        
        # Lead embedding
        self.lead_embedding = nn.Parameter(torch.randn(num_leads, d_model))
        
        # Cross-lead attention
        self.cross_attention = MultiHeadSelfAttention(
            d_model=d_model,
            num_heads=num_heads,
            dropout=0.1
        )
        
        # Output projection
        self.proj = nn.Linear(d_model, d_model)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input tensor of shape (batch, num_leads, seq_len)
            
        Returns:
            Cross-lead attended tensor
        """
        batch_size, num_leads, seq_len = x.shape
        
        # Pool temporal dimension
        lead_features = F.adaptive_avg_pool1d(x, 1).squeeze(-1)  # (batch, num_leads)
        
        # Add lead embeddings
        lead_features = lead_features.unsqueeze(-1) * self.lead_embedding  # (batch, num_leads, d_model)
        
        # Apply cross-lead attention
        cross_attended, _ = self.cross_attention(lead_features)
        
        # Project and expand back
        lead_weights = self.proj(cross_attended).mean(dim=-1)  # (batch, num_leads)
        lead_weights = F.softmax(lead_weights, dim=-1).unsqueeze(-1)  # (batch, num_leads, 1)
        
        # Apply lead attention
        output = x * lead_weights
        
        return output


if __name__ == "__main__":
    # Test attention modules
    print("Testing Attention Modules...")
    
    config = AttentionConfig()
    batch_size = 4
    num_channels = 64
    seq_len = 500
    
    # Test input
    x = torch.randn(batch_size, num_channels, seq_len)
    
    # Test Multi-Head Self-Attention
    print("\n1. Multi-Head Self-Attention")
    mhsa = MultiHeadSelfAttention(d_model=num_channels, num_heads=8)
    x_seq = x.permute(0, 2, 1)  # (batch, seq, channels)
    out, attn = mhsa(x_seq, return_attention=True)
    print(f"   Input: {x_seq.shape} -> Output: {out.shape}")
    print(f"   Attention weights: {attn.shape}")
    
    # Test Channel Attention
    print("\n2. Channel Attention")
    ca = ChannelAttention(num_channels=num_channels)
    out = ca(x)
    print(f"   Input: {x.shape} -> Output: {out.shape}")
    
    # Test Temporal Attention
    print("\n3. Temporal Attention")
    ta = TemporalAttention(d_model=num_channels)
    out, weights = ta(x)
    print(f"   Input: {x.shape} -> Output: {out.shape}")
    print(f"   Temporal weights: {weights.shape}")
    
    # Test Spatio-Temporal Attention
    print("\n4. Spatio-Temporal Attention")
    sta = SpatioTemporalAttention(num_channels=num_channels, d_model=num_channels)
    out, info = sta(x)
    print(f"   Input: {x.shape} -> Output: {out.shape}")
    print(f"   Alpha: {info['alpha']:.4f}")
    
    # Test Complete Attention Module
    print("\n5. Complete Attention Module")
    attn_module = AttentionModule(config)
    out, info = attn_module(x, return_attention=True)
    print(f"   Input: {x.shape} -> Output: {out.shape}")
    
    # Test Cross-Lead Attention
    print("\n6. Cross-Lead Attention")
    x_leads = torch.randn(batch_size, 15, seq_len)
    cla = CrossLeadAttention(num_leads=15, d_model=64)
    out = cla(x_leads)
    print(f"   Input: {x_leads.shape} -> Output: {out.shape}")
    
    print("\nAll attention modules tested successfully!")
