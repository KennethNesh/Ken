"""
Configuration file for Federated Attention-Capsule CNN with Bio-Inspired Optimization
for Coronary Artery Disease Screening Using Wearable IoT Sensors

Project Title: Federated Attention-Capsule CNN with Bio-Inspired Optimization 
               for Coronary Artery Disease Screening Using Wearable IoT Sensors
"""

import os
from dataclasses import dataclass, field
from typing import List, Tuple, Optional

# Base paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "PTB diagnostic ecg database csv files", "PTB diagnostic ecg database csv files")
MODEL_DIR = os.path.join(BASE_DIR, "models")
LOG_DIR = os.path.join(BASE_DIR, "logs")
RESULTS_DIR = os.path.join(BASE_DIR, "results")

# Create directories if they don't exist
for dir_path in [MODEL_DIR, LOG_DIR, RESULTS_DIR]:
    os.makedirs(dir_path, exist_ok=True)


@dataclass
class ECGConfig:
    """ECG Signal Configuration"""
    sampling_rate: int = 1000  # Hz (PTB database standard)
    num_leads: int = 15  # Number of ECG leads
    lead_names: List[str] = field(default_factory=lambda: [
        'i', 'ii', 'iii', 'avr', 'avl', 'avf', 
        'v1', 'v2', 'v3', 'v4', 'v5', 'v6', 
        'vx', 'vy', 'vz'
    ])
    segment_length: int = 5000  # Samples per segment (5 seconds at 1000 Hz)
    overlap: float = 0.5  # Overlap between segments
    

@dataclass
class AttentionConfig:
    """Attention Mechanism Configuration"""
    num_heads: int = 8  # Multi-head attention heads
    attention_dim: int = 64  # Dimension for attention
    dropout_rate: float = 0.1
    use_positional_encoding: bool = True
    

@dataclass
class CapsuleConfig:
    """Capsule Network Configuration"""
    primary_caps_dim: int = 8  # Dimension of primary capsules
    primary_caps_channels: int = 32  # Number of primary capsule channels
    digit_caps_dim: int = 16  # Dimension of digit/disease capsules
    num_routing_iterations: int = 3  # Dynamic routing iterations
    num_classes: int = 2  # CAD positive/negative
    

@dataclass
class CNNConfig:
    """CNN Backbone Configuration"""
    input_channels: int = 15  # Number of ECG leads
    conv_filters: List[int] = field(default_factory=lambda: [16, 32, 64, 128])  # Smaller for faster training
    kernel_sizes: List[int] = field(default_factory=lambda: [7, 5, 3, 3])
    pool_sizes: List[int] = field(default_factory=lambda: [2, 2, 2, 2])
    dropout_rate: float = 0.3
    use_batch_norm: bool = True
    

@dataclass
class BioOptimConfig:
    """Bio-Inspired Optimization Configuration"""
    # Particle Swarm Optimization (PSO) parameters
    pso_population_size: int = 15  # Reduced for faster training
    pso_inertia_weight: float = 0.7
    pso_cognitive_coeff: float = 1.5  # c1
    pso_social_coeff: float = 1.5  # c2
    pso_max_iterations: int = 30  # Reduced for faster training
    
    # Genetic Algorithm (GA) parameters
    ga_population_size: int = 20  # Reduced for faster training
    ga_mutation_rate: float = 0.1
    ga_crossover_rate: float = 0.8
    ga_elite_ratio: float = 0.1
    ga_max_generations: int = 30  # Reduced for faster training
    
    # Whale Optimization Algorithm (WOA) parameters
    woa_population_size: int = 15  # Reduced for faster training
    woa_max_iterations: int = 30  # Reduced for faster training
    woa_a_linear_coeff: float = 2.0
    woa_spiral_coeff: float = 1.0
    
    # Optimizer selection: 'pso', 'ga', 'woa', 'hybrid'
    optimizer_type: str = 'hybrid'
    

@dataclass
class FederatedConfig:
    """Federated Learning Configuration"""
    num_clients: int = 3  # Reduced for faster training
    rounds: int = 5  # Reduced for ~30 min training
    local_epochs: int = 1  # Reduced for faster training
    client_fraction: float = 1.0  # Use all clients each round
    aggregation_method: str = 'fedavg'  # 'fedavg', 'fedprox', 'scaffold'
    fedprox_mu: float = 0.01  # FedProx regularization parameter
    differential_privacy: bool = False  # Disabled for faster training
    dp_epsilon: float = 1.0
    dp_delta: float = 1e-5
    dp_max_grad_norm: float = 1.0
    

@dataclass
class TrainingConfig:
    """Training Configuration"""
    batch_size: int = 128  # Large batch for faster training
    learning_rate: float = 0.002  # Higher LR for larger batch
    weight_decay: float = 1e-4
    num_epochs: int = 10  # Reduced for ~30 min training
    early_stopping_patience: int = 5  # Reduced for faster training
    lr_scheduler: str = 'cosine'  # 'step', 'cosine', 'plateau'
    lr_decay_factor: float = 0.1
    lr_decay_steps: List[int] = field(default_factory=lambda: [30, 60, 90])
    warmup_epochs: int = 5
    gradient_clip_value: float = 1.0
    
    # Data split ratios
    train_ratio: float = 0.7
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    
    # Random seed for reproducibility
    seed: int = 42
    
    # Device configuration
    device: str = 'cuda'  # 'cuda' or 'cpu'
    num_workers: int = 0  # Set to 0 to avoid multiprocessing memory issues on Windows
    pin_memory: bool = False  # Disabled to reduce memory usage
    

@dataclass
class ModelConfig:
    """Complete Model Configuration"""
    ecg: ECGConfig = field(default_factory=ECGConfig)
    attention: AttentionConfig = field(default_factory=AttentionConfig)
    capsule: CapsuleConfig = field(default_factory=CapsuleConfig)
    cnn: CNNConfig = field(default_factory=CNNConfig)
    bio_optim: BioOptimConfig = field(default_factory=BioOptimConfig)
    federated: FederatedConfig = field(default_factory=FederatedConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)


# Default configuration instance
config = ModelConfig()


def get_config() -> ModelConfig:
    """Get the default configuration"""
    return config


def print_config(cfg: ModelConfig):
    """Print configuration details"""
    print("=" * 60)
    print("Federated Attention-Capsule CNN Configuration")
    print("=" * 60)
    
    print("\n[ECG Configuration]")
    print(f"  Sampling Rate: {cfg.ecg.sampling_rate} Hz")
    print(f"  Number of Leads: {cfg.ecg.num_leads}")
    print(f"  Segment Length: {cfg.ecg.segment_length} samples")
    
    print("\n[Attention Configuration]")
    print(f"  Number of Heads: {cfg.attention.num_heads}")
    print(f"  Attention Dimension: {cfg.attention.attention_dim}")
    
    print("\n[Capsule Configuration]")
    print(f"  Primary Capsule Dim: {cfg.capsule.primary_caps_dim}")
    print(f"  Digit Capsule Dim: {cfg.capsule.digit_caps_dim}")
    print(f"  Routing Iterations: {cfg.capsule.num_routing_iterations}")
    
    print("\n[CNN Configuration]")
    print(f"  Conv Filters: {cfg.cnn.conv_filters}")
    print(f"  Kernel Sizes: {cfg.cnn.kernel_sizes}")
    
    print("\n[Bio-Inspired Optimization]")
    print(f"  Optimizer Type: {cfg.bio_optim.optimizer_type}")
    
    print("\n[Federated Learning]")
    print(f"  Number of Clients: {cfg.federated.num_clients}")
    print(f"  Federation Rounds: {cfg.federated.rounds}")
    print(f"  Aggregation Method: {cfg.federated.aggregation_method}")
    
    print("\n[Training Configuration]")
    print(f"  Batch Size: {cfg.training.batch_size}")
    print(f"  Learning Rate: {cfg.training.learning_rate}")
    print(f"  Number of Epochs: {cfg.training.num_epochs}")
    print("=" * 60)


if __name__ == "__main__":
    print_config(config)
