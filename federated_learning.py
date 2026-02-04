"""
Federated Learning Framework for Distributed CAD Screening
Implements FedAvg, FedProx, and Differential Privacy mechanisms
"""

import copy
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from typing import List, Dict, Optional, Tuple, Callable
from collections import OrderedDict
import random

from config import FederatedConfig, get_config


class FederatedClient:
    """
    Federated Learning Client
    Represents a local device (wearable IoT sensor) with local data
    """
    
    def __init__(self,
                 client_id: int,
                 model: nn.Module,
                 train_loader: DataLoader,
                 local_epochs: int = 5,
                 learning_rate: float = 0.001,
                 device: str = 'cuda'):
        """
        Initialize federated client
        
        Args:
            client_id: Unique client identifier
            model: Local model copy
            train_loader: Local training data loader
            local_epochs: Number of local training epochs
            learning_rate: Local learning rate
            device: Computing device
        """
        self.client_id = client_id
        self.model = copy.deepcopy(model)
        self.train_loader = train_loader
        self.local_epochs = local_epochs
        self.learning_rate = learning_rate
        self.device = device if torch.cuda.is_available() else 'cpu'
        
        self.model.to(self.device)
        self.optimizer = torch.optim.Adam(
            self.model.parameters(), 
            lr=self.learning_rate
        )
        
        # Training history
        self.train_history = []
        self.num_samples = len(train_loader.dataset)
    
    def set_parameters(self, parameters: OrderedDict):
        """Set model parameters from global model"""
        self.model.load_state_dict(parameters)
    
    def get_parameters(self) -> OrderedDict:
        """Get model parameters"""
        return copy.deepcopy(self.model.state_dict())
    
    def train(self, 
              global_params: Optional[OrderedDict] = None,
              loss_fn: nn.Module = None,
              mu: float = 0.0) -> Dict:
        """
        Local training on client data
        
        Args:
            global_params: Global model parameters (for FedProx)
            loss_fn: Loss function
            mu: FedProx regularization parameter
            
        Returns:
            Training results dictionary
        """
        if global_params is not None:
            self.set_parameters(global_params)
        
        self.model.train()
        total_loss = 0.0
        correct = 0
        total = 0
        
        for epoch in range(self.local_epochs):
            epoch_loss = 0.0
            
            for batch_idx, (data, target) in enumerate(self.train_loader):
                data, target = data.to(self.device), target.to(self.device)
                
                self.optimizer.zero_grad()
                
                # Forward pass
                outputs = self.model(data)
                
                # Calculate loss
                if loss_fn is not None:
                    losses = loss_fn(outputs, target, data)
                    loss = losses['total_loss']
                else:
                    loss = nn.CrossEntropyLoss()(outputs['caps_probs'], target)
                
                # FedProx regularization
                if mu > 0 and global_params is not None:
                    proximal_term = 0.0
                    for name, param in self.model.named_parameters():
                        proximal_term += ((param - global_params[name].to(self.device)) ** 2).sum()
                    loss += (mu / 2) * proximal_term
                
                # Backward pass
                loss.backward()
                
                # Gradient clipping
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                
                self.optimizer.step()
                
                epoch_loss += loss.item()
                
                # Calculate accuracy
                caps_probs = outputs['caps_probs']
                _, predicted = caps_probs.max(1)
                total += target.size(0)
                correct += predicted.eq(target).sum().item()
            
            total_loss += epoch_loss / len(self.train_loader)
        
        avg_loss = total_loss / self.local_epochs
        accuracy = 100. * correct / total
        
        result = {
            'client_id': self.client_id,
            'loss': avg_loss,
            'accuracy': accuracy,
            'num_samples': self.num_samples,
            'parameters': self.get_parameters()
        }
        
        self.train_history.append({'loss': avg_loss, 'accuracy': accuracy})
        
        return result


class DifferentialPrivacy:
    """
    Differential Privacy mechanisms for federated learning
    """
    
    def __init__(self,
                 epsilon: float = 1.0,
                 delta: float = 1e-5,
                 max_grad_norm: float = 1.0,
                 noise_multiplier: float = None):
        """
        Initialize differential privacy
        
        Args:
            epsilon: Privacy budget
            delta: Privacy parameter
            max_grad_norm: Maximum gradient norm for clipping
            noise_multiplier: Gaussian noise multiplier (computed if None)
        """
        self.epsilon = epsilon
        self.delta = delta
        self.max_grad_norm = max_grad_norm
        
        if noise_multiplier is None:
            # Compute noise multiplier based on privacy budget
            self.noise_multiplier = self._compute_noise_multiplier()
        else:
            self.noise_multiplier = noise_multiplier
    
    def _compute_noise_multiplier(self) -> float:
        """Compute noise multiplier based on privacy parameters"""
        # Simplified calculation
        return np.sqrt(2 * np.log(1.25 / self.delta)) / self.epsilon
    
    def clip_gradients(self, model: nn.Module) -> float:
        """
        Clip gradients to bound sensitivity
        
        Args:
            model: Model with computed gradients
            
        Returns:
            Total gradient norm before clipping
        """
        total_norm = 0.0
        for param in model.parameters():
            if param.grad is not None:
                param_norm = param.grad.data.norm(2)
                total_norm += param_norm.item() ** 2
        total_norm = total_norm ** 0.5
        
        clip_coef = self.max_grad_norm / (total_norm + 1e-6)
        if clip_coef < 1:
            for param in model.parameters():
                if param.grad is not None:
                    param.grad.data.mul_(clip_coef)
        
        return total_norm
    
    def add_noise(self, parameters: OrderedDict) -> OrderedDict:
        """
        Add Gaussian noise to model parameters for differential privacy
        
        Args:
            parameters: Model parameters
            
        Returns:
            Noisy parameters
        """
        noisy_params = OrderedDict()
        
        for name, param in parameters.items():
            noise = torch.randn_like(param) * self.max_grad_norm * self.noise_multiplier
            noisy_params[name] = param + noise
        
        return noisy_params
    
    def get_privacy_spent(self, num_rounds: int, sample_rate: float) -> Tuple[float, float]:
        """
        Calculate privacy spent after training
        
        Args:
            num_rounds: Number of federation rounds
            sample_rate: Client sampling rate
            
        Returns:
            (epsilon, delta) tuple
        """
        # Simplified privacy accounting
        # In practice, use more sophisticated accounting (e.g., Rényi DP)
        epsilon_spent = self.epsilon * np.sqrt(num_rounds * sample_rate)
        return epsilon_spent, self.delta


class FederatedServer:
    """
    Federated Learning Server
    Coordinates training across multiple clients
    """
    
    def __init__(self,
                 model: nn.Module,
                 config: FederatedConfig = None,
                 loss_fn: nn.Module = None,
                 device: str = 'cuda'):
        """
        Initialize federated server
        
        Args:
            model: Global model
            config: Federated learning configuration
            loss_fn: Loss function
            device: Computing device
        """
        self.config = config or FederatedConfig()
        self.device = device if torch.cuda.is_available() else 'cpu'
        
        self.global_model = copy.deepcopy(model)
        self.global_model.to(self.device)
        
        self.loss_fn = loss_fn
        self.clients: List[FederatedClient] = []
        
        # Differential privacy
        if self.config.differential_privacy:
            self.dp = DifferentialPrivacy(
                epsilon=self.config.dp_epsilon,
                delta=self.config.dp_delta,
                max_grad_norm=self.config.dp_max_grad_norm
            )
        else:
            self.dp = None
        
        # Training history
        self.round_history = []
        self.global_accuracy_history = []
        self.global_loss_history = []
    
    def add_client(self, 
                   client_id: int, 
                   train_loader: DataLoader):
        """Add a client to the federation"""
        client = FederatedClient(
            client_id=client_id,
            model=self.global_model,
            train_loader=train_loader,
            local_epochs=self.config.local_epochs,
            device=self.device
        )
        self.clients.append(client)
    
    def select_clients(self) -> List[FederatedClient]:
        """Select clients for current round"""
        num_selected = max(1, int(len(self.clients) * self.config.client_fraction))
        selected = random.sample(self.clients, num_selected)
        return selected
    
    def aggregate_fedavg(self, client_results: List[Dict]) -> OrderedDict:
        """
        FedAvg aggregation: weighted average of client parameters
        
        Args:
            client_results: List of client training results
            
        Returns:
            Aggregated parameters
        """
        total_samples = sum(result['num_samples'] for result in client_results)
        
        # Initialize aggregated parameters
        aggregated_params = OrderedDict()
        
        for name, param in self.global_model.state_dict().items():
            # Use float for aggregation, will convert back later for Long tensors
            if param.dtype in [torch.long, torch.int, torch.int64, torch.int32]:
                aggregated_params[name] = torch.zeros_like(param, dtype=torch.float32)
            else:
                aggregated_params[name] = torch.zeros_like(param)
        
        # Weighted aggregation
        for result in client_results:
            weight = result['num_samples'] / total_samples
            client_params = result['parameters']
            
            for name in aggregated_params:
                client_param = client_params[name].to(self.device)
                if client_param.dtype in [torch.long, torch.int, torch.int64, torch.int32]:
                    client_param = client_param.float()
                aggregated_params[name] += weight * client_param
        
        # Convert Long tensors back to original dtype
        for name, param in self.global_model.state_dict().items():
            if param.dtype in [torch.long, torch.int, torch.int64, torch.int32]:
                aggregated_params[name] = aggregated_params[name].to(param.dtype)
        
        return aggregated_params
    
    def aggregate_scaffold(self, 
                           client_results: List[Dict],
                           client_controls: Dict,
                           server_control: OrderedDict) -> Tuple[OrderedDict, OrderedDict]:
        """
        SCAFFOLD aggregation with control variates
        
        Args:
            client_results: Client results
            client_controls: Client control variates
            server_control: Server control variate
            
        Returns:
            Aggregated parameters and updated server control
        """
        # FedAvg aggregation for parameters
        aggregated_params = self.aggregate_fedavg(client_results)
        
        # Update server control
        num_clients = len(client_results)
        new_server_control = OrderedDict()
        
        for name in server_control:
            delta_c = torch.zeros_like(server_control[name])
            
            for result in client_results:
                client_id = result['client_id']
                if client_id in client_controls:
                    delta_c += (client_controls[client_id][name] - server_control[name])
            
            new_server_control[name] = server_control[name] + delta_c / num_clients
        
        return aggregated_params, new_server_control
    
    def train_round(self, round_num: int) -> Dict:
        """
        Execute one round of federated training
        
        Args:
            round_num: Current round number
            
        Returns:
            Round results dictionary
        """
        # Select clients
        selected_clients = self.select_clients()
        
        # Get global parameters
        global_params = copy.deepcopy(self.global_model.state_dict())
        
        # Local training on selected clients
        client_results = []
        for client in selected_clients:
            # Determine FedProx mu
            mu = self.config.fedprox_mu if self.config.aggregation_method == 'fedprox' else 0.0
            
            result = client.train(
                global_params=global_params,
                loss_fn=self.loss_fn,
                mu=mu
            )
            
            # Apply differential privacy noise to client updates
            if self.dp is not None:
                result['parameters'] = self.dp.add_noise(result['parameters'])
            
            client_results.append(result)
        
        # Aggregate client updates
        if self.config.aggregation_method in ['fedavg', 'fedprox']:
            aggregated_params = self.aggregate_fedavg(client_results)
        else:
            aggregated_params = self.aggregate_fedavg(client_results)
        
        # Update global model
        self.global_model.load_state_dict(aggregated_params)
        
        # Calculate round statistics
        avg_loss = np.mean([r['loss'] for r in client_results])
        avg_accuracy = np.mean([r['accuracy'] for r in client_results])
        
        round_result = {
            'round': round_num,
            'avg_loss': avg_loss,
            'avg_accuracy': avg_accuracy,
            'num_clients': len(selected_clients),
            'client_results': client_results
        }
        
        self.round_history.append(round_result)
        
        return round_result
    
    def train(self, 
              num_rounds: int = None,
              val_loader: DataLoader = None,
              callback: Callable = None) -> Dict:
        """
        Full federated training
        
        Args:
            num_rounds: Number of federation rounds
            val_loader: Validation data loader
            callback: Optional callback function after each round
            
        Returns:
            Training results
        """
        num_rounds = num_rounds or self.config.rounds
        
        print(f"Starting Federated Training with {len(self.clients)} clients...")
        print(f"Aggregation Method: {self.config.aggregation_method}")
        print(f"Differential Privacy: {self.config.differential_privacy}")
        
        best_accuracy = 0.0
        best_model_state = None
        
        for round_num in range(num_rounds):
            # Train one round
            round_result = self.train_round(round_num)
            
            # Validate if validation loader provided
            if val_loader is not None:
                val_accuracy = self.evaluate(val_loader)
                round_result['val_accuracy'] = val_accuracy
                self.global_accuracy_history.append(val_accuracy)
                self.global_loss_history.append(round_result['avg_loss'])
                
                # Save best model
                if val_accuracy > best_accuracy:
                    best_accuracy = val_accuracy
                    best_model_state = copy.deepcopy(self.global_model.state_dict())
                
                # Save checkpoint after EVERY round with full results
                import os
                import json
                os.makedirs('C:\\CNN_Proj\\models', exist_ok=True)
                os.makedirs('C:\\CNN_Proj\\results', exist_ok=True)
                
                checkpoint = {
                    'round': round_num,
                    'model_state_dict': copy.deepcopy(self.global_model.state_dict()),
                    'best_model_state_dict': best_model_state,
                    'best_accuracy': best_accuracy,
                    'round_history': self.round_history.copy(),
                    'loss_history': self.global_loss_history.copy(),
                    'accuracy_history': self.global_accuracy_history.copy(),
                    'current_round_result': round_result
                }
                torch.save(checkpoint, 'C:\\CNN_Proj\\models\\checkpoint_latest.pth')
                
                # Also save results to JSON for easy viewing
                results_json = {
                    'current_round': round_num,
                    'total_rounds': num_rounds,
                    'best_accuracy': best_accuracy,
                    'round_history': [
                        {
                            'round': r['round'],
                            'loss': r['avg_loss'],
                            'train_acc': r['avg_accuracy'],
                            'val_acc': r.get('val_accuracy', None)
                        } for r in self.round_history
                    ],
                    'loss_history': self.global_loss_history,
                    'accuracy_history': self.global_accuracy_history
                }
                with open('C:\\CNN_Proj\\results\\training_progress.json', 'w') as f:
                    json.dump(results_json, f, indent=2)
                
                print(f"  -> Saved checkpoint & results (Round {round_num}, Best Val Acc: {best_accuracy:.2f}%)")
            
            # Print progress (every round now)
            msg = f"Round {round_num}: "
            msg += f"Loss={round_result['avg_loss']:.4f}, "
            msg += f"Train Acc={round_result['avg_accuracy']:.2f}%"
            if 'val_accuracy' in round_result:
                msg += f", Val Acc={round_result['val_accuracy']:.2f}%"
            print(msg)
            
            # Callback
            if callback is not None:
                callback(round_num, round_result)
        
        # Restore best model
        if best_model_state is not None:
            self.global_model.load_state_dict(best_model_state)
        
        # Privacy accounting
        if self.dp is not None:
            epsilon_spent, delta = self.dp.get_privacy_spent(
                num_rounds, 
                self.config.client_fraction
            )
            print(f"\nPrivacy spent: ε={epsilon_spent:.4f}, δ={delta}")
        
        return {
            'round_history': self.round_history,
            'best_accuracy': best_accuracy,
            'final_model': self.global_model
        }
    
    def evaluate(self, data_loader: DataLoader) -> float:
        """
        Evaluate global model on data
        
        Args:
            data_loader: Data loader for evaluation
            
        Returns:
            Accuracy percentage
        """
        self.global_model.eval()
        correct = 0
        total = 0
        
        with torch.no_grad():
            for data, target in data_loader:
                data, target = data.to(self.device), target.to(self.device)
                outputs = self.global_model(data)
                caps_probs = outputs['caps_probs']
                _, predicted = caps_probs.max(1)
                total += target.size(0)
                correct += predicted.eq(target).sum().item()
        
        accuracy = 100. * correct / total
        return accuracy
    
    def save_checkpoint(self, filepath: str):
        """Save training checkpoint"""
        checkpoint = {
            'global_model_state': self.global_model.state_dict(),
            'round_history': self.round_history,
            'config': self.config
        }
        torch.save(checkpoint, filepath)
    
    def load_checkpoint(self, filepath: str):
        """Load training checkpoint"""
        checkpoint = torch.load(filepath)
        self.global_model.load_state_dict(checkpoint['global_model_state'])
        self.round_history = checkpoint['round_history']


class SecureAggregation:
    """
    Secure Aggregation protocol for privacy-preserving federated learning
    Uses additive secret sharing
    """
    
    def __init__(self, num_clients: int, threshold: int = None):
        """
        Initialize secure aggregation
        
        Args:
            num_clients: Number of clients
            threshold: Minimum clients needed for reconstruction
        """
        self.num_clients = num_clients
        self.threshold = threshold or (num_clients // 2 + 1)
        
        # Prime field for secret sharing
        self.prime = 2**31 - 1
    
    def create_shares(self, 
                      secret: torch.Tensor, 
                      num_shares: int) -> List[torch.Tensor]:
        """
        Create additive secret shares
        
        Args:
            secret: Secret tensor to share
            num_shares: Number of shares to create
            
        Returns:
            List of share tensors
        """
        shares = []
        running_sum = torch.zeros_like(secret)
        
        for i in range(num_shares - 1):
            share = torch.randint_like(secret, low=-self.prime, high=self.prime)
            shares.append(share)
            running_sum += share
        
        # Last share ensures sum equals secret
        final_share = secret - running_sum
        shares.append(final_share)
        
        return shares
    
    def reconstruct_secret(self, shares: List[torch.Tensor]) -> torch.Tensor:
        """
        Reconstruct secret from shares
        
        Args:
            shares: List of share tensors
            
        Returns:
            Reconstructed secret
        """
        return sum(shares)
    
    def secure_aggregate(self, 
                         client_params: List[OrderedDict]) -> OrderedDict:
        """
        Securely aggregate client parameters
        
        Args:
            client_params: List of client parameter dictionaries
            
        Returns:
            Aggregated parameters
        """
        num_clients = len(client_params)
        
        # For simplicity, using basic aggregation
        # In practice, implement full secret sharing protocol
        
        aggregated = OrderedDict()
        
        for name in client_params[0]:
            param_sum = sum(params[name] for params in client_params)
            aggregated[name] = param_sum / num_clients
        
        return aggregated


def create_federated_training(model: nn.Module,
                              data_loaders: Dict,
                              config: FederatedConfig = None,
                              loss_fn: nn.Module = None) -> FederatedServer:
    """
    Factory function to set up federated training
    
    Args:
        model: Global model
        data_loaders: Dictionary containing federated data loaders
        config: Federated configuration
        loss_fn: Loss function
        
    Returns:
        Configured FederatedServer
    """
    config = config or FederatedConfig()
    
    server = FederatedServer(
        model=model,
        config=config,
        loss_fn=loss_fn
    )
    
    # Add clients
    if 'federated_loader' in data_loaders:
        fed_loader = data_loaders['federated_loader']
        for client_id in range(config.num_clients):
            client_dataloader = fed_loader.get_client_dataloader(
                client_id=client_id,
                batch_size=32
            )
            server.add_client(client_id, client_dataloader)
    
    return server


if __name__ == "__main__":
    # Test federated learning components
    print("Testing Federated Learning Framework...")
    
    # Create a simple model for testing
    class SimpleTestModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(10, 2)
        
        def forward(self, x):
            logits = self.fc(x)
            return {
                'caps_probs': torch.softmax(logits, dim=-1),
                'aux_logits': logits
            }
    
    # Create test data
    class DummyDataset(torch.utils.data.Dataset):
        def __init__(self, size=100):
            self.data = torch.randn(size, 10)
            self.labels = torch.randint(0, 2, (size,))
        
        def __len__(self):
            return len(self.data)
        
        def __getitem__(self, idx):
            return self.data[idx], self.labels[idx]
    
    # Test federated server
    print("\n1. Testing FederatedServer...")
    model = SimpleTestModel()
    config = FederatedConfig()
    config.num_clients = 3
    config.rounds = 5
    config.local_epochs = 2
    
    server = FederatedServer(model, config)
    
    # Add clients with dummy data
    for i in range(config.num_clients):
        dataset = DummyDataset(50)
        loader = DataLoader(dataset, batch_size=16)
        server.add_client(i, loader)
    
    print(f"   Added {len(server.clients)} clients")
    
    # Create validation loader
    val_dataset = DummyDataset(20)
    val_loader = DataLoader(val_dataset, batch_size=16)
    
    # Train
    print("\n2. Testing federated training...")
    results = server.train(num_rounds=3, val_loader=val_loader)
    print(f"   Best accuracy: {results['best_accuracy']:.2f}%")
    
    # Test differential privacy
    print("\n3. Testing Differential Privacy...")
    dp = DifferentialPrivacy(epsilon=1.0, delta=1e-5)
    
    test_params = OrderedDict([('weight', torch.randn(10, 10))])
    noisy_params = dp.add_noise(test_params)
    print(f"   Original mean: {test_params['weight'].mean():.4f}")
    print(f"   Noisy mean: {noisy_params['weight'].mean():.4f}")
    
    # Test secure aggregation
    print("\n4. Testing Secure Aggregation...")
    sa = SecureAggregation(num_clients=3)
    
    secret = torch.tensor([1.0, 2.0, 3.0])
    shares = sa.create_shares(secret, 3)
    reconstructed = sa.reconstruct_secret(shares)
    print(f"   Original: {secret}")
    print(f"   Reconstructed: {reconstructed}")
    print(f"   Match: {torch.allclose(secret, reconstructed)}")
    
    print("\nFederated Learning Framework tested successfully!")
