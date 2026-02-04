"""
Capsule Network Layers for ECG-based CAD Detection
Implements Primary Capsules, Digit Capsules with Dynamic Routing
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional

from config import CapsuleConfig


def squash(tensor: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """
    Squash activation function for capsules
    Normalizes vectors while preserving direction
    
    Args:
        tensor: Input tensor
        dim: Dimension to squash along
        
    Returns:
        Squashed tensor
    """
    squared_norm = (tensor ** 2).sum(dim=dim, keepdim=True)
    scale = squared_norm / (1 + squared_norm)
    return scale * tensor / (torch.sqrt(squared_norm) + 1e-8)


class PrimaryCapsule(nn.Module):
    """
    Primary Capsule Layer
    Converts convolutional features into capsule representations
    """
    
    def __init__(self,
                 in_channels: int,
                 out_channels: int,
                 capsule_dim: int,
                 kernel_size: int = 9,
                 stride: int = 2,
                 padding: int = 0):
        super(PrimaryCapsule, self).__init__()
        
        self.capsule_dim = capsule_dim
        self.out_channels = out_channels
        
        # Convolutional layer to create capsules
        self.conv = nn.Conv1d(
            in_channels=in_channels,
            out_channels=out_channels * capsule_dim,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding
        )
        
        self.batch_norm = nn.BatchNorm1d(out_channels * capsule_dim)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input tensor of shape (batch, channels, seq_len)
            
        Returns:
            Primary capsules of shape (batch, num_capsules, capsule_dim)
        """
        # Convolutional transformation
        output = self.conv(x)
        output = self.batch_norm(output)
        
        batch_size = output.shape[0]
        
        # Reshape to capsule format
        # (batch, out_channels * capsule_dim, seq_len) -> 
        # (batch, num_capsules, capsule_dim)
        output = output.view(batch_size, self.out_channels, self.capsule_dim, -1)
        output = output.permute(0, 1, 3, 2).contiguous()
        output = output.view(batch_size, -1, self.capsule_dim)
        
        # Apply squash activation
        output = squash(output)
        
        return output


class DigitCapsule(nn.Module):
    """
    Digit (Class) Capsule Layer with Dynamic Routing
    Each capsule represents a class (CAD positive/negative)
    """
    
    def __init__(self,
                 in_capsules: int,
                 in_dim: int,
                 out_capsules: int,
                 out_dim: int,
                 num_routing: int = 3):
        super(DigitCapsule, self).__init__()
        
        self.in_capsules = in_capsules
        self.in_dim = in_dim
        self.out_capsules = out_capsules
        self.out_dim = out_dim
        self.num_routing = num_routing
        
        # Transformation weights
        # W_ij: transforms capsule i to capsule j
        self.W = nn.Parameter(
            torch.randn(1, in_capsules, out_capsules, out_dim, in_dim) * 0.01
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input tensor of shape (batch, in_capsules, in_dim)
            
        Returns:
            Output capsules of shape (batch, out_capsules, out_dim)
        """
        batch_size = x.shape[0]
        
        # Expand input for transformation
        # x: (batch, in_capsules, in_dim)
        # -> (batch, in_capsules, out_capsules, in_dim, 1)
        x = x.unsqueeze(2).unsqueeze(-1)
        x = x.expand(-1, -1, self.out_capsules, -1, -1)
        
        # Expand weights for batch processing
        W = self.W.expand(batch_size, -1, -1, -1, -1)
        
        # Transform input capsules
        # u_hat: (batch, in_capsules, out_capsules, out_dim)
        u_hat = torch.matmul(W, x).squeeze(-1)
        
        # Dynamic routing
        output = self.dynamic_routing(u_hat, batch_size)
        
        return output
    
    def dynamic_routing(self, 
                        u_hat: torch.Tensor, 
                        batch_size: int) -> torch.Tensor:
        """
        Dynamic routing algorithm by Sabour et al.
        
        Args:
            u_hat: Predicted capsule vectors (batch, in_caps, out_caps, out_dim)
            batch_size: Batch size
            
        Returns:
            Output capsules
        """
        # Initialize routing logits
        b_ij = torch.zeros(
            batch_size, self.in_capsules, self.out_capsules, 1,
            device=u_hat.device
        )
        
        for iteration in range(self.num_routing):
            # Coupling coefficients (softmax over out_capsules)
            c_ij = F.softmax(b_ij, dim=2)
            
            # Weighted sum of predictions
            # s_j: (batch, out_capsules, out_dim)
            s_j = (c_ij * u_hat).sum(dim=1)
            
            # Squash to get output capsules
            v_j = squash(s_j)
            
            # Update routing logits (except for last iteration)
            if iteration < self.num_routing - 1:
                # Agreement: dot product between prediction and output
                # (batch, in_capsules, out_capsules, out_dim) @ 
                # (batch, 1, out_capsules, out_dim, 1)
                v_j_expanded = v_j.unsqueeze(1).unsqueeze(-1)
                u_hat_expanded = u_hat.unsqueeze(-2)
                
                agreement = torch.matmul(u_hat_expanded, v_j_expanded).squeeze(-1).squeeze(-1)
                b_ij = b_ij + agreement.unsqueeze(-1)
        
        return v_j


class AttentionRouting(nn.Module):
    """
    Attention-based Routing as an alternative to dynamic routing
    More computationally efficient
    """
    
    def __init__(self,
                 in_capsules: int,
                 in_dim: int,
                 out_capsules: int,
                 out_dim: int):
        super(AttentionRouting, self).__init__()
        
        self.in_capsules = in_capsules
        self.in_dim = in_dim
        self.out_capsules = out_capsules
        self.out_dim = out_dim
        
        # Transformation weights
        self.W = nn.Parameter(
            torch.randn(1, in_capsules, out_capsules, out_dim, in_dim) * 0.01
        )
        
        # Attention mechanism
        self.attention = nn.Sequential(
            nn.Linear(out_dim, out_dim // 2),
            nn.ReLU(),
            nn.Linear(out_dim // 2, 1)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input tensor of shape (batch, in_capsules, in_dim)
            
        Returns:
            Output capsules of shape (batch, out_capsules, out_dim)
        """
        batch_size = x.shape[0]
        
        # Transform input capsules
        x = x.unsqueeze(2).unsqueeze(-1)
        x = x.expand(-1, -1, self.out_capsules, -1, -1)
        
        W = self.W.expand(batch_size, -1, -1, -1, -1)
        u_hat = torch.matmul(W, x).squeeze(-1)
        
        # Compute attention scores
        attn_scores = self.attention(u_hat).squeeze(-1)  # (batch, in_caps, out_caps)
        attn_weights = F.softmax(attn_scores, dim=1)  # Softmax over in_capsules
        
        # Weighted aggregation
        attn_weights = attn_weights.unsqueeze(-1)  # (batch, in_caps, out_caps, 1)
        s_j = (attn_weights * u_hat).sum(dim=1)  # (batch, out_caps, out_dim)
        
        # Squash activation
        v_j = squash(s_j)
        
        return v_j


class CapsuleLayer(nn.Module):
    """
    Complete Capsule Layer combining Primary and Digit Capsules
    """
    
    def __init__(self, config: CapsuleConfig = None):
        super(CapsuleLayer, self).__init__()
        
        self.config = config or CapsuleConfig()
        
        # Store for later calculation
        self.primary_caps_output_size = None
    
    def set_primary_caps_size(self, feature_dim: int, seq_len: int):
        """Set the primary capsule output size based on input dimensions"""
        # After primary capsule conv with kernel=9, stride=2
        primary_seq_len = (seq_len - 9) // 2 + 1
        self.primary_caps_output_size = self.config.primary_caps_channels * primary_seq_len
        return self.primary_caps_output_size
    
    def build_layers(self, in_channels: int, seq_len: int):
        """Build capsule layers with correct dimensions"""
        # Primary Capsules
        self.primary_capsules = PrimaryCapsule(
            in_channels=in_channels,
            out_channels=self.config.primary_caps_channels,
            capsule_dim=self.config.primary_caps_dim,
            kernel_size=9,
            stride=2
        )
        
        # Calculate primary capsule output size
        primary_seq_len = (seq_len - 9) // 2 + 1
        num_primary_capsules = self.config.primary_caps_channels * primary_seq_len
        
        # Digit Capsules
        self.digit_capsules = DigitCapsule(
            in_capsules=num_primary_capsules,
            in_dim=self.config.primary_caps_dim,
            out_capsules=self.config.num_classes,
            out_dim=self.config.digit_caps_dim,
            num_routing=self.config.num_routing_iterations
        )
        
        return self
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: Input tensor of shape (batch, channels, seq_len)
            
        Returns:
            digit_caps: Output capsules (batch, num_classes, digit_dim)
            caps_probs: Class probabilities (batch, num_classes)
        """
        # Primary capsules
        primary_caps = self.primary_capsules(x)
        
        # Digit capsules with dynamic routing
        digit_caps = self.digit_capsules(primary_caps)
        
        # Calculate capsule lengths as class probabilities
        caps_probs = torch.sqrt((digit_caps ** 2).sum(dim=-1))
        
        return digit_caps, caps_probs


class CapsuleLoss(nn.Module):
    """
    Capsule Network Loss: Margin Loss + Reconstruction Loss
    """
    
    def __init__(self,
                 m_pos: float = 0.9,
                 m_neg: float = 0.1,
                 lambda_recon: float = 0.0005,
                 use_reconstruction: bool = False):
        super(CapsuleLoss, self).__init__()
        
        self.m_pos = m_pos
        self.m_neg = m_neg
        self.lambda_recon = lambda_recon
        self.use_reconstruction = use_reconstruction
    
    def margin_loss(self, 
                    caps_probs: torch.Tensor, 
                    labels: torch.Tensor) -> torch.Tensor:
        """
        Margin loss for capsule networks
        
        Args:
            caps_probs: Capsule probabilities (batch, num_classes)
            labels: Ground truth labels (batch,)
            
        Returns:
            Margin loss value
        """
        # Convert labels to one-hot
        one_hot = F.one_hot(labels, num_classes=caps_probs.shape[1]).float()
        
        # Positive margin loss
        pos_loss = one_hot * F.relu(self.m_pos - caps_probs) ** 2
        
        # Negative margin loss
        neg_loss = 0.5 * (1 - one_hot) * F.relu(caps_probs - self.m_neg) ** 2
        
        # Total margin loss
        loss = (pos_loss + neg_loss).sum(dim=-1).mean()
        
        return loss
    
    def forward(self,
                caps_probs: torch.Tensor,
                labels: torch.Tensor,
                reconstructions: Optional[torch.Tensor] = None,
                inputs: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Combined capsule loss
        
        Args:
            caps_probs: Capsule probabilities
            labels: Ground truth labels
            reconstructions: Reconstructed signals (optional)
            inputs: Original inputs (optional)
            
        Returns:
            Total loss
        """
        # Margin loss
        m_loss = self.margin_loss(caps_probs, labels)
        
        # Reconstruction loss (optional)
        if self.use_reconstruction and reconstructions is not None and inputs is not None:
            r_loss = F.mse_loss(reconstructions, inputs)
            total_loss = m_loss + self.lambda_recon * r_loss
        else:
            total_loss = m_loss
        
        return total_loss


class ReconstructionNetwork(nn.Module):
    """
    Reconstruction Network for Capsule regularization
    Reconstructs input ECG signal from capsule representation
    """
    
    def __init__(self,
                 input_dim: int,
                 hidden_dims: list = None,
                 output_shape: Tuple[int, int] = (15, 5000)):
        super(ReconstructionNetwork, self).__init__()
        
        hidden_dims = hidden_dims or [512, 1024]
        output_size = output_shape[0] * output_shape[1]
        self.output_shape = output_shape
        
        # Reconstruction decoder
        layers = []
        prev_dim = input_dim
        
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.ReLU(inplace=True),
                nn.Dropout(0.2)
            ])
            prev_dim = hidden_dim
        
        layers.append(nn.Linear(prev_dim, output_size))
        layers.append(nn.Tanh())
        
        self.decoder = nn.Sequential(*layers)
    
    def forward(self, 
                digit_caps: torch.Tensor, 
                labels: torch.Tensor) -> torch.Tensor:
        """
        Reconstruct input from digit capsules
        
        Args:
            digit_caps: Digit capsules (batch, num_classes, caps_dim)
            labels: Ground truth labels
            
        Returns:
            Reconstructed signal
        """
        batch_size = digit_caps.shape[0]
        
        # Mask all capsules except the one for the true class
        mask = F.one_hot(labels, num_classes=digit_caps.shape[1]).float()
        mask = mask.unsqueeze(-1)
        
        # Extract the capsule for the true class
        masked_caps = (digit_caps * mask).view(batch_size, -1)
        
        # Reconstruct
        reconstruction = self.decoder(masked_caps)
        reconstruction = reconstruction.view(batch_size, *self.output_shape)
        
        return reconstruction


class EM_Capsule(nn.Module):
    """
    EM (Expectation-Maximization) Capsule Layer
    More advanced capsule routing using EM algorithm
    """
    
    def __init__(self,
                 in_capsules: int,
                 in_dim: int,
                 out_capsules: int,
                 out_dim: int,
                 num_routing: int = 3):
        super(EM_Capsule, self).__init__()
        
        self.in_capsules = in_capsules
        self.in_dim = in_dim
        self.out_capsules = out_capsules
        self.out_dim = out_dim
        self.num_routing = num_routing
        
        # Pose transformation
        self.W = nn.Parameter(
            torch.randn(1, in_capsules, out_capsules, out_dim, in_dim) * 0.01
        )
        
        # Activation parameters
        self.beta_a = nn.Parameter(torch.zeros(1, 1, out_capsules))
        self.beta_u = nn.Parameter(torch.zeros(1, 1, out_capsules))
        
    def forward(self, x: torch.Tensor, activation: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        EM Routing forward pass
        
        Args:
            x: Input poses (batch, in_capsules, in_dim)
            activation: Input activations (batch, in_capsules)
            
        Returns:
            Output poses and activations
        """
        batch_size = x.shape[0]
        
        # Transform poses
        x = x.unsqueeze(2).unsqueeze(-1)
        x = x.expand(-1, -1, self.out_capsules, -1, -1)
        
        W = self.W.expand(batch_size, -1, -1, -1, -1)
        votes = torch.matmul(W, x).squeeze(-1)
        
        # EM routing
        pose, activation_out = self.em_routing(votes, activation, batch_size)
        
        return pose, activation_out
    
    def em_routing(self, 
                   votes: torch.Tensor, 
                   activation: torch.Tensor,
                   batch_size: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """EM routing algorithm"""
        # Initialize routing assignments uniformly
        R = torch.ones(batch_size, self.in_capsules, self.out_capsules, 
                      device=votes.device) / self.out_capsules
        
        for _ in range(self.num_routing):
            # M-step: update pose and activation
            # Weighted average of votes
            R_weighted = R * activation.unsqueeze(-1)
            R_sum = R_weighted.sum(dim=1, keepdim=True) + 1e-8
            
            # Mean pose
            pose = (R_weighted.unsqueeze(-1) * votes).sum(dim=1) / R_sum.squeeze(1).unsqueeze(-1)
            
            # Variance
            diff = votes - pose.unsqueeze(1)
            var = (R_weighted.unsqueeze(-1) * diff ** 2).sum(dim=1) / R_sum.squeeze(1).unsqueeze(-1)
            var = var.mean(dim=-1) + 1e-8
            
            # Activation
            log_activation = self.beta_a - 0.5 * self.out_dim * (torch.log(var) + 1)
            activation_out = torch.sigmoid(log_activation.squeeze(1))
            
            # E-step: update routing
            log_R = -0.5 * ((diff ** 2).sum(dim=-1) / var.unsqueeze(1))
            log_R = log_R + torch.log(activation_out.unsqueeze(1) + 1e-8)
            R = F.softmax(log_R, dim=-1)
        
        return pose, activation_out


if __name__ == "__main__":
    # Test Capsule Network components
    print("Testing Capsule Network Layers...")
    
    config = CapsuleConfig()
    batch_size = 4
    in_channels = 256
    seq_len = 312  # After CNN backbone
    
    # Test input
    x = torch.randn(batch_size, in_channels, seq_len)
    
    # Test Primary Capsules
    print("\n1. Primary Capsules")
    primary_caps = PrimaryCapsule(
        in_channels=in_channels,
        out_channels=config.primary_caps_channels,
        capsule_dim=config.primary_caps_dim
    )
    primary_out = primary_caps(x)
    print(f"   Input: {x.shape} -> Primary Caps: {primary_out.shape}")
    
    # Test Digit Capsules
    print("\n2. Digit Capsules")
    num_primary = primary_out.shape[1]
    digit_caps = DigitCapsule(
        in_capsules=num_primary,
        in_dim=config.primary_caps_dim,
        out_capsules=config.num_classes,
        out_dim=config.digit_caps_dim,
        num_routing=config.num_routing_iterations
    )
    digit_out = digit_caps(primary_out)
    print(f"   Primary Caps: {primary_out.shape} -> Digit Caps: {digit_out.shape}")
    
    # Test capsule probabilities
    caps_probs = torch.sqrt((digit_out ** 2).sum(dim=-1))
    print(f"   Capsule Probabilities: {caps_probs.shape}")
    
    # Test Attention Routing
    print("\n3. Attention-based Routing")
    attn_routing = AttentionRouting(
        in_capsules=num_primary,
        in_dim=config.primary_caps_dim,
        out_capsules=config.num_classes,
        out_dim=config.digit_caps_dim
    )
    attn_out = attn_routing(primary_out)
    print(f"   Primary Caps: {primary_out.shape} -> Attention Caps: {attn_out.shape}")
    
    # Test Capsule Loss
    print("\n4. Capsule Loss")
    labels = torch.randint(0, 2, (batch_size,))
    caps_loss = CapsuleLoss()
    loss = caps_loss(caps_probs, labels)
    print(f"   Loss value: {loss.item():.4f}")
    
    # Test Reconstruction Network
    print("\n5. Reconstruction Network")
    recon_net = ReconstructionNetwork(
        input_dim=config.num_classes * config.digit_caps_dim,
        output_shape=(15, 500)  # Smaller for testing
    )
    reconstruction = recon_net(digit_out, labels)
    print(f"   Digit Caps: {digit_out.shape} -> Reconstruction: {reconstruction.shape}")
    
    print("\nAll Capsule Network layers tested successfully!")
