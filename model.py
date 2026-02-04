"""
Federated Attention-Capsule CNN Model Architecture
Main model combining CNN backbone, Attention mechanisms, and Capsule Network
for Coronary Artery Disease Screening
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Dict, Optional

from config import (
    ModelConfig, CNNConfig, AttentionConfig, 
    CapsuleConfig, ECGConfig, get_config
)
from attention_module import (
    AttentionModule, ChannelAttention, 
    TemporalAttention, CrossLeadAttention
)
from capsule_layers import (
    PrimaryCapsule, DigitCapsule, 
    CapsuleLoss, ReconstructionNetwork, squash
)


class ResidualBlock1D(nn.Module):
    """
    1D Residual Block for ECG signal processing
    """
    
    def __init__(self, 
                 in_channels: int, 
                 out_channels: int,
                 kernel_size: int = 3,
                 stride: int = 1,
                 dropout: float = 0.3):
        super(ResidualBlock1D, self).__init__()
        
        padding = kernel_size // 2
        
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size, 
                               stride=stride, padding=padding, bias=False)
        self.bn1 = nn.BatchNorm1d(out_channels)
        
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size,
                               stride=1, padding=padding, bias=False)
        self.bn2 = nn.BatchNorm1d(out_channels)
        
        self.dropout = nn.Dropout(dropout)
        
        # Skip connection
        self.skip = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.skip = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, 1, stride=stride, bias=False),
                nn.BatchNorm1d(out_channels)
            )
        
        self.relu = nn.ReLU(inplace=True)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.skip(x)
        
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.dropout(out)
        
        out = self.conv2(out)
        out = self.bn2(out)
        
        out += identity
        out = self.relu(out)
        
        return out


class CNNBackbone(nn.Module):
    """
    CNN Backbone for feature extraction from ECG signals
    """
    
    def __init__(self, config: CNNConfig = None):
        super(CNNBackbone, self).__init__()
        
        self.config = config or CNNConfig()
        
        # Initial convolution
        self.initial_conv = nn.Sequential(
            nn.Conv1d(self.config.input_channels, self.config.conv_filters[0],
                      kernel_size=self.config.kernel_sizes[0], padding=3, bias=False),
            nn.BatchNorm1d(self.config.conv_filters[0]),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(self.config.pool_sizes[0])
        )
        
        # Residual blocks
        self.res_blocks = nn.ModuleList()
        in_channels = self.config.conv_filters[0]
        
        for i, (out_channels, kernel_size, pool_size) in enumerate(zip(
            self.config.conv_filters[1:],
            self.config.kernel_sizes[1:],
            self.config.pool_sizes[1:]
        )):
            self.res_blocks.append(
                ResidualBlock1D(
                    in_channels=in_channels,
                    out_channels=out_channels,
                    kernel_size=kernel_size,
                    stride=pool_size,
                    dropout=self.config.dropout_rate
                )
            )
            in_channels = out_channels
        
        self.output_channels = self.config.conv_filters[-1]
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input tensor of shape (batch, num_leads, seq_len)
            
        Returns:
            Feature tensor of shape (batch, channels, reduced_seq_len)
        """
        x = self.initial_conv(x)
        
        for block in self.res_blocks:
            x = block(x)
        
        return x
    
    def get_output_shape(self, input_shape: Tuple[int, int]) -> Tuple[int, int]:
        """Calculate output shape given input shape"""
        with torch.no_grad():
            dummy = torch.zeros(1, *input_shape)
            output = self.forward(dummy)
            return output.shape[1], output.shape[2]


class AttentionCapsuleCNN(nn.Module):
    """
    Complete Attention-Capsule CNN Architecture
    Combines CNN backbone, attention mechanisms, and capsule network
    """
    
    def __init__(self, config: ModelConfig = None):
        super(AttentionCapsuleCNN, self).__init__()
        
        self.config = config or get_config()
        
        # Cross-lead attention (applied to raw input)
        self.cross_lead_attention = CrossLeadAttention(
            num_leads=self.config.ecg.num_leads,
            d_model=64,
            num_heads=4  # Changed from 3 to 4 (64 must be divisible by num_heads)
        )
        
        # CNN Backbone
        self.cnn_backbone = CNNBackbone(self.config.cnn)
        
        # Get CNN output shape
        input_shape = (self.config.ecg.num_leads, self.config.ecg.segment_length)
        cnn_channels, cnn_seq_len = self.cnn_backbone.get_output_shape(input_shape)
        
        # Project CNN output to attention dimension
        self.feature_projection = nn.Sequential(
            nn.Conv1d(cnn_channels, self.config.attention.attention_dim, 1),
            nn.BatchNorm1d(self.config.attention.attention_dim),
            nn.ReLU(inplace=True)
        )
        
        # Channel attention
        self.channel_attention = ChannelAttention(
            num_channels=self.config.attention.attention_dim,
            reduction_ratio=4
        )
        
        # Temporal attention
        self.temporal_attention = TemporalAttention(
            d_model=self.config.attention.attention_dim,
            dropout=self.config.attention.dropout_rate
        )
        
        # Attention module (transformer-based)
        self.attention_module = AttentionModule(self.config.attention)
        
        # Primary Capsules
        # Calculate primary capsule output dimensions
        primary_seq_len = (cnn_seq_len - 9) // 2 + 1
        self.num_primary_capsules = self.config.capsule.primary_caps_channels * primary_seq_len
        
        self.primary_capsules = PrimaryCapsule(
            in_channels=self.config.attention.attention_dim,
            out_channels=self.config.capsule.primary_caps_channels,
            capsule_dim=self.config.capsule.primary_caps_dim,
            kernel_size=9,
            stride=2
        )
        
        # Digit Capsules
        self.digit_capsules = DigitCapsule(
            in_capsules=self.num_primary_capsules,
            in_dim=self.config.capsule.primary_caps_dim,
            out_capsules=self.config.capsule.num_classes,
            out_dim=self.config.capsule.digit_caps_dim,
            num_routing=self.config.capsule.num_routing_iterations
        )
        
        # Reconstruction network (for regularization during training)
        self.reconstruction_network = ReconstructionNetwork(
            input_dim=self.config.capsule.num_classes * self.config.capsule.digit_caps_dim,
            hidden_dims=[512, 1024],
            output_shape=(self.config.ecg.num_leads, self.config.ecg.segment_length)
        )
        
        # Additional classification head (auxiliary)
        self.aux_classifier = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(self.config.attention.attention_dim, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(128, self.config.capsule.num_classes)
        )
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        """Initialize model weights"""
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
    
    def forward(self, 
                x: torch.Tensor, 
                labels: Optional[torch.Tensor] = None,
                return_attention: bool = False,
                return_reconstruction: bool = False) -> Dict[str, torch.Tensor]:
        """
        Forward pass of the Attention-Capsule CNN
        
        Args:
            x: Input ECG signal (batch, num_leads, seq_len)
            labels: Ground truth labels (for reconstruction)
            return_attention: Whether to return attention weights
            return_reconstruction: Whether to compute reconstruction
            
        Returns:
            Dictionary containing:
                - 'caps_probs': Capsule probabilities (batch, num_classes)
                - 'digit_caps': Digit capsule vectors (batch, num_classes, caps_dim)
                - 'aux_logits': Auxiliary classifier logits
                - 'reconstruction': Reconstructed signal (if enabled)
                - 'attention_info': Attention information (if enabled)
        """
        batch_size = x.shape[0]
        outputs = {}
        
        # Cross-lead attention
        x = self.cross_lead_attention(x)
        
        # CNN feature extraction
        features = self.cnn_backbone(x)
        
        # Project to attention dimension
        features = self.feature_projection(features)
        
        # Channel attention
        features = self.channel_attention(features)
        
        # Temporal attention
        features, temporal_weights = self.temporal_attention(features)
        
        # Transformer attention
        features, attention_info = self.attention_module(features, return_attention=return_attention)
        
        if return_attention:
            outputs['attention_info'] = attention_info
            outputs['temporal_weights'] = temporal_weights
        
        # Auxiliary classification
        aux_logits = self.aux_classifier(features)
        outputs['aux_logits'] = aux_logits
        
        # Primary capsules
        primary_caps = self.primary_capsules(features)
        
        # Digit capsules
        digit_caps = self.digit_capsules(primary_caps)
        outputs['digit_caps'] = digit_caps
        
        # Capsule probabilities (length of capsule vectors)
        caps_probs = torch.sqrt((digit_caps ** 2).sum(dim=-1))
        outputs['caps_probs'] = caps_probs
        
        # Reconstruction (for training regularization)
        if return_reconstruction and labels is not None:
            reconstruction = self.reconstruction_network(digit_caps, labels)
            outputs['reconstruction'] = reconstruction
        
        return outputs
    
    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """
        Make predictions on input data
        
        Args:
            x: Input ECG signal
            
        Returns:
            Predicted class labels
        """
        outputs = self.forward(x)
        predictions = outputs['caps_probs'].argmax(dim=-1)
        return predictions
    
    def get_attention_maps(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Get attention maps for visualization
        
        Args:
            x: Input ECG signal
            
        Returns:
            Dictionary of attention maps
        """
        outputs = self.forward(x, return_attention=True)
        return {
            'attention_info': outputs.get('attention_info'),
            'temporal_weights': outputs.get('temporal_weights')
        }


class CombinedLoss(nn.Module):
    """
    Combined loss function for Attention-Capsule CNN
    Includes: Capsule Margin Loss + Cross-Entropy Loss + Reconstruction Loss
    """
    
    def __init__(self,
                 margin_weight: float = 1.0,
                 ce_weight: float = 0.5,
                 recon_weight: float = 0.0005,
                 m_pos: float = 0.9,
                 m_neg: float = 0.1):
        super(CombinedLoss, self).__init__()
        
        self.margin_weight = margin_weight
        self.ce_weight = ce_weight
        self.recon_weight = recon_weight
        
        self.capsule_loss = CapsuleLoss(m_pos=m_pos, m_neg=m_neg)
        self.ce_loss = nn.CrossEntropyLoss()
    
    def forward(self, 
                outputs: Dict[str, torch.Tensor],
                labels: torch.Tensor,
                inputs: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        """
        Calculate combined loss
        
        Args:
            outputs: Model outputs dictionary
            labels: Ground truth labels
            inputs: Original inputs (for reconstruction loss)
            
        Returns:
            Dictionary of loss components and total loss
        """
        losses = {}
        
        # Capsule margin loss
        caps_probs = outputs['caps_probs']
        margin_loss = self.capsule_loss.margin_loss(caps_probs, labels)
        losses['margin_loss'] = margin_loss
        
        # Cross-entropy loss from auxiliary classifier
        aux_logits = outputs['aux_logits']
        ce_loss = self.ce_loss(aux_logits, labels)
        losses['ce_loss'] = ce_loss
        
        # Reconstruction loss
        recon_loss = torch.tensor(0.0, device=caps_probs.device)
        if 'reconstruction' in outputs and inputs is not None:
            reconstruction = outputs['reconstruction']
            recon_loss = F.mse_loss(reconstruction, inputs)
        losses['recon_loss'] = recon_loss
        
        # Total loss
        total_loss = (
            self.margin_weight * margin_loss +
            self.ce_weight * ce_loss +
            self.recon_weight * recon_loss
        )
        losses['total_loss'] = total_loss
        
        return losses


class ModelFactory:
    """
    Factory for creating model instances with different configurations
    """
    
    @staticmethod
    def create_model(config: ModelConfig = None, 
                     pretrained: bool = False,
                     checkpoint_path: str = None) -> AttentionCapsuleCNN:
        """
        Create model instance
        
        Args:
            config: Model configuration
            pretrained: Whether to load pretrained weights
            checkpoint_path: Path to checkpoint file
            
        Returns:
            Model instance
        """
        config = config or get_config()
        model = AttentionCapsuleCNN(config)
        
        if pretrained and checkpoint_path:
            checkpoint = torch.load(checkpoint_path, map_location='cpu')
            model.load_state_dict(checkpoint['model_state_dict'])
            print(f"Loaded pretrained weights from {checkpoint_path}")
        
        return model
    
    @staticmethod
    def create_lightweight_model(config: ModelConfig = None) -> AttentionCapsuleCNN:
        """
        Create a lightweight model for resource-constrained devices
        """
        config = config or get_config()
        
        # Reduce model complexity
        config.cnn.conv_filters = [32, 64, 128, 256]
        config.attention.num_heads = 4
        config.attention.attention_dim = 32
        config.capsule.primary_caps_channels = 16
        config.capsule.primary_caps_dim = 4
        config.capsule.digit_caps_dim = 8
        
        return AttentionCapsuleCNN(config)
    
    @staticmethod
    def get_model_summary(model: nn.Module, input_shape: Tuple) -> str:
        """
        Get model summary including parameter count
        
        Args:
            model: Model instance
            input_shape: Input tensor shape
            
        Returns:
            Model summary string
        """
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        
        summary = []
        summary.append("=" * 60)
        summary.append("Attention-Capsule CNN Model Summary")
        summary.append("=" * 60)
        summary.append(f"Input Shape: {input_shape}")
        summary.append(f"Total Parameters: {total_params:,}")
        summary.append(f"Trainable Parameters: {trainable_params:,}")
        summary.append(f"Non-trainable Parameters: {total_params - trainable_params:,}")
        summary.append(f"Estimated Size: {total_params * 4 / (1024 ** 2):.2f} MB")
        summary.append("=" * 60)
        
        return "\n".join(summary)


if __name__ == "__main__":
    # Test the model
    print("Testing Attention-Capsule CNN Model...")
    
    config = get_config()
    
    # Create model
    model = AttentionCapsuleCNN(config)
    print(ModelFactory.get_model_summary(model, (config.ecg.num_leads, config.ecg.segment_length)))
    
    # Test forward pass
    batch_size = 4
    x = torch.randn(batch_size, config.ecg.num_leads, config.ecg.segment_length)
    labels = torch.randint(0, 2, (batch_size,))
    
    print("\nForward pass test:")
    outputs = model(x, labels=labels, return_attention=True, return_reconstruction=True)
    
    print(f"  Capsule Probabilities: {outputs['caps_probs'].shape}")
    print(f"  Digit Capsules: {outputs['digit_caps'].shape}")
    print(f"  Auxiliary Logits: {outputs['aux_logits'].shape}")
    print(f"  Reconstruction: {outputs['reconstruction'].shape}")
    
    # Test loss calculation
    print("\nLoss calculation test:")
    loss_fn = CombinedLoss()
    losses = loss_fn(outputs, labels, x)
    
    for name, value in losses.items():
        print(f"  {name}: {value.item():.4f}")
    
    # Test prediction
    print("\nPrediction test:")
    predictions = model.predict(x)
    print(f"  Predictions: {predictions}")
    
    print("\nModel test completed successfully!")
