"""
Training Pipeline for Federated Attention-Capsule CNN
Complete training, validation, and evaluation pipeline
"""

import os
import time
import json
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR, StepLR, ReduceLROnPlateau
from typing import Dict, Optional, Callable, List
from tqdm import tqdm
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score, roc_curve
)

from config import get_config, ModelConfig, MODEL_DIR, LOG_DIR, RESULTS_DIR, DATA_DIR
from data_loader import create_data_loaders, PTBDataset
from model import AttentionCapsuleCNN, CombinedLoss, ModelFactory
from bio_optimizer import (
    create_bio_optimizer, BioInspiredLearningRateScheduler,
    HybridBioOptimizer
)
from federated_learning import FederatedServer, create_federated_training


class EarlyStopping:
    """Early stopping to prevent overfitting"""
    
    def __init__(self, patience: int = 10, min_delta: float = 0.001, mode: str = 'min'):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.best_model_state = None
    
    def __call__(self, score: float, model: nn.Module) -> bool:
        if self.mode == 'min':
            score = -score
        
        if self.best_score is None:
            self.best_score = score
            self.best_model_state = model.state_dict().copy()
        elif score < self.best_score + self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.best_model_state = model.state_dict().copy()
            self.counter = 0
        
        return self.early_stop


class MetricsTracker:
    """Track and log training metrics"""
    
    def __init__(self, log_dir: str = None):
        self.log_dir = log_dir or LOG_DIR
        os.makedirs(self.log_dir, exist_ok=True)
        
        self.train_losses = []
        self.train_accuracies = []
        self.val_losses = []
        self.val_accuracies = []
        self.learning_rates = []
        self.epoch_times = []
    
    def update(self, 
               train_loss: float, 
               train_acc: float,
               val_loss: float = None, 
               val_acc: float = None,
               lr: float = None,
               epoch_time: float = None):
        """Update metrics"""
        self.train_losses.append(train_loss)
        self.train_accuracies.append(train_acc)
        
        if val_loss is not None:
            self.val_losses.append(val_loss)
        if val_acc is not None:
            self.val_accuracies.append(val_acc)
        if lr is not None:
            self.learning_rates.append(lr)
        if epoch_time is not None:
            self.epoch_times.append(epoch_time)
    
    def save(self, filename: str = 'training_metrics.json'):
        """Save metrics to file"""
        metrics = {
            'train_losses': self.train_losses,
            'train_accuracies': self.train_accuracies,
            'val_losses': self.val_losses,
            'val_accuracies': self.val_accuracies,
            'learning_rates': self.learning_rates,
            'epoch_times': self.epoch_times
        }
        
        filepath = os.path.join(self.log_dir, filename)
        with open(filepath, 'w') as f:
            json.dump(metrics, f, indent=2)
    
    def plot(self, save_path: str = None):
        """Plot training curves"""
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        
        # Loss curves
        axes[0, 0].plot(self.train_losses, label='Train Loss', color='blue')
        if self.val_losses:
            axes[0, 0].plot(self.val_losses, label='Val Loss', color='red')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].set_title('Loss Curves')
        axes[0, 0].legend()
        axes[0, 0].grid(True)
        
        # Accuracy curves
        axes[0, 1].plot(self.train_accuracies, label='Train Acc', color='blue')
        if self.val_accuracies:
            axes[0, 1].plot(self.val_accuracies, label='Val Acc', color='red')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Accuracy (%)')
        axes[0, 1].set_title('Accuracy Curves')
        axes[0, 1].legend()
        axes[0, 1].grid(True)
        
        # Learning rate
        if self.learning_rates:
            axes[1, 0].plot(self.learning_rates, color='green')
            axes[1, 0].set_xlabel('Epoch')
            axes[1, 0].set_ylabel('Learning Rate')
            axes[1, 0].set_title('Learning Rate Schedule')
            axes[1, 0].grid(True)
        
        # Epoch times
        if self.epoch_times:
            axes[1, 1].bar(range(len(self.epoch_times)), self.epoch_times, color='purple')
            axes[1, 1].set_xlabel('Epoch')
            axes[1, 1].set_ylabel('Time (s)')
            axes[1, 1].set_title('Epoch Training Time')
            axes[1, 1].grid(True)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Training curves saved to {save_path}")
        
        plt.close()


class Trainer:
    """
    Main training class for Attention-Capsule CNN
    """
    
    def __init__(self,
                 model: nn.Module,
                 config: ModelConfig = None,
                 device: str = None):
        """
        Initialize trainer
        
        Args:
            model: Neural network model
            config: Training configuration
            device: Computing device
        """
        self.config = config or get_config()
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        
        self.model = model.to(self.device)
        
        # Loss function
        self.loss_fn = CombinedLoss(
            margin_weight=1.0,
            ce_weight=0.5,
            recon_weight=0.0005
        )
        
        # Optimizer
        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=self.config.training.learning_rate,
            weight_decay=self.config.training.weight_decay
        )
        
        # Learning rate scheduler
        self.scheduler = self._create_scheduler()
        
        # Early stopping
        self.early_stopping = EarlyStopping(
            patience=self.config.training.early_stopping_patience,
            mode='max'
        )
        
        # Metrics tracker
        self.metrics = MetricsTracker()
        
        # Best model state
        self.best_val_acc = 0.0
        self.best_model_state = None
    
    def _create_scheduler(self):
        """Create learning rate scheduler"""
        scheduler_type = self.config.training.lr_scheduler
        
        if scheduler_type == 'cosine':
            return CosineAnnealingLR(
                self.optimizer,
                T_max=self.config.training.num_epochs,
                eta_min=1e-6
            )
        elif scheduler_type == 'step':
            return StepLR(
                self.optimizer,
                step_size=30,
                gamma=self.config.training.lr_decay_factor
            )
        elif scheduler_type == 'plateau':
            return ReduceLROnPlateau(
                self.optimizer,
                mode='max',
                factor=self.config.training.lr_decay_factor,
                patience=5
            )
        else:
            return None
    
    def train_epoch(self, 
                    train_loader: DataLoader,
                    epoch: int) -> Dict[str, float]:
        """
        Train for one epoch
        
        Args:
            train_loader: Training data loader
            epoch: Current epoch number
            
        Returns:
            Dictionary of training metrics
        """
        self.model.train()
        total_loss = 0.0
        total_margin_loss = 0.0
        total_ce_loss = 0.0
        correct = 0
        total = 0
        
        pbar = tqdm(train_loader, desc=f'Epoch {epoch}', leave=False)
        
        for batch_idx, (data, target) in enumerate(pbar):
            data, target = data.to(self.device), target.to(self.device)
            
            self.optimizer.zero_grad()
            
            # Forward pass with reconstruction
            outputs = self.model(data, labels=target, return_reconstruction=True)
            
            # Calculate loss
            losses = self.loss_fn(outputs, target, data)
            loss = losses['total_loss']
            
            # Backward pass
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(), 
                self.config.training.gradient_clip_value
            )
            
            self.optimizer.step()
            
            # Track metrics
            total_loss += loss.item()
            total_margin_loss += losses['margin_loss'].item()
            total_ce_loss += losses['ce_loss'].item()
            
            # Calculate accuracy
            caps_probs = outputs['caps_probs']
            _, predicted = caps_probs.max(1)
            total += target.size(0)
            correct += predicted.eq(target).sum().item()
            
            # Update progress bar
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'acc': f'{100. * correct / total:.2f}%'
            })
        
        num_batches = len(train_loader)
        metrics = {
            'loss': total_loss / num_batches,
            'margin_loss': total_margin_loss / num_batches,
            'ce_loss': total_ce_loss / num_batches,
            'accuracy': 100. * correct / total
        }
        
        return metrics
    
    @torch.no_grad()
    def validate(self, val_loader: DataLoader) -> Dict[str, float]:
        """
        Validate model
        
        Args:
            val_loader: Validation data loader
            
        Returns:
            Dictionary of validation metrics
        """
        self.model.eval()
        total_loss = 0.0
        correct = 0
        total = 0
        
        all_predictions = []
        all_targets = []
        all_probs = []
        
        for data, target in val_loader:
            data, target = data.to(self.device), target.to(self.device)
            
            outputs = self.model(data)
            
            # Calculate loss
            losses = self.loss_fn(outputs, target)
            total_loss += losses['total_loss'].item()
            
            # Calculate accuracy
            caps_probs = outputs['caps_probs']
            _, predicted = caps_probs.max(1)
            total += target.size(0)
            correct += predicted.eq(target).sum().item()
            
            # Store for metrics calculation
            all_predictions.extend(predicted.cpu().numpy())
            all_targets.extend(target.cpu().numpy())
            all_probs.extend(caps_probs[:, 1].cpu().numpy())
        
        # Calculate additional metrics
        accuracy = 100. * correct / total
        precision = precision_score(all_targets, all_predictions, average='binary', zero_division=0)
        recall = recall_score(all_targets, all_predictions, average='binary', zero_division=0)
        f1 = f1_score(all_targets, all_predictions, average='binary', zero_division=0)
        
        try:
            auc = roc_auc_score(all_targets, all_probs)
        except:
            auc = 0.5
        
        metrics = {
            'loss': total_loss / len(val_loader),
            'accuracy': accuracy,
            'precision': precision * 100,
            'recall': recall * 100,
            'f1': f1 * 100,
            'auc': auc * 100
        }
        
        return metrics
    
    def train(self,
              train_loader: DataLoader,
              val_loader: DataLoader = None,
              num_epochs: int = None,
              save_best: bool = True) -> Dict:
        """
        Full training loop
        
        Args:
            train_loader: Training data loader
            val_loader: Validation data loader
            num_epochs: Number of epochs
            save_best: Whether to save best model
            
        Returns:
            Training results
        """
        num_epochs = num_epochs or self.config.training.num_epochs
        
        print(f"Starting training on {self.device}")
        print(f"Model parameters: {sum(p.numel() for p in self.model.parameters()):,}")
        
        for epoch in range(num_epochs):
            epoch_start = time.time()
            
            # Train
            train_metrics = self.train_epoch(train_loader, epoch)
            
            # Validate
            val_metrics = {}
            if val_loader is not None:
                val_metrics = self.validate(val_loader)
            
            epoch_time = time.time() - epoch_start
            
            # Update scheduler
            current_lr = self.optimizer.param_groups[0]['lr']
            if self.scheduler is not None:
                if isinstance(self.scheduler, ReduceLROnPlateau):
                    self.scheduler.step(val_metrics.get('accuracy', train_metrics['accuracy']))
                else:
                    self.scheduler.step()
            
            # Update metrics
            self.metrics.update(
                train_loss=train_metrics['loss'],
                train_acc=train_metrics['accuracy'],
                val_loss=val_metrics.get('loss'),
                val_acc=val_metrics.get('accuracy'),
                lr=current_lr,
                epoch_time=epoch_time
            )
            
            # Print progress
            msg = f"Epoch {epoch}/{num_epochs} - "
            msg += f"Train Loss: {train_metrics['loss']:.4f}, "
            msg += f"Train Acc: {train_metrics['accuracy']:.2f}%"
            if val_metrics:
                msg += f" | Val Loss: {val_metrics['loss']:.4f}, "
                msg += f"Val Acc: {val_metrics['accuracy']:.2f}%, "
                msg += f"F1: {val_metrics['f1']:.2f}%, "
                msg += f"AUC: {val_metrics['auc']:.2f}%"
            msg += f" | LR: {current_lr:.6f}"
            print(msg)
            
            # Save best model
            val_acc = val_metrics.get('accuracy', train_metrics['accuracy'])
            if val_acc > self.best_val_acc:
                self.best_val_acc = val_acc
                self.best_model_state = self.model.state_dict().copy()
                
                if save_best:
                    self.save_checkpoint(
                        os.path.join(MODEL_DIR, 'best_model.pth'),
                        epoch, val_metrics or train_metrics
                    )
            
            # Early stopping
            if val_loader is not None:
                if self.early_stopping(val_acc, self.model):
                    print(f"Early stopping triggered at epoch {epoch}")
                    break
        
        # Restore best model
        if self.best_model_state is not None:
            self.model.load_state_dict(self.best_model_state)
        
        # Save final metrics
        self.metrics.save()
        self.metrics.plot(os.path.join(RESULTS_DIR, 'training_curves.png'))
        
        return {
            'best_val_acc': self.best_val_acc,
            'metrics': self.metrics,
            'model': self.model
        }
    
    def save_checkpoint(self, 
                        filepath: str, 
                        epoch: int, 
                        metrics: Dict):
        """Save training checkpoint"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict() if self.scheduler else None,
            'metrics': metrics,
            'config': self.config
        }
        
        torch.save(checkpoint, filepath)
        print(f"Checkpoint saved to {filepath}")
    
    def load_checkpoint(self, filepath: str) -> Dict:
        """Load training checkpoint"""
        checkpoint = torch.load(filepath, map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        if self.scheduler and checkpoint['scheduler_state_dict']:
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        return checkpoint


@torch.no_grad()
def evaluate_model(model: nn.Module,
                   test_loader: DataLoader,
                   device: str = 'cuda',
                   save_results: bool = True) -> Dict:
    """
    Comprehensive model evaluation
    
    Args:
        model: Trained model
        test_loader: Test data loader
        device: Computing device
        save_results: Whether to save results
        
    Returns:
        Evaluation results dictionary
    """
    model.eval()
    device = device if torch.cuda.is_available() else 'cpu'
    model.to(device)
    
    all_predictions = []
    all_targets = []
    all_probs = []
    
    print("Evaluating model on test set...")
    
    for data, target in tqdm(test_loader, desc='Testing'):
        data, target = data.to(device), target.to(device)
        
        outputs = model(data)
        caps_probs = outputs['caps_probs']
        _, predicted = caps_probs.max(1)
        
        all_predictions.extend(predicted.cpu().numpy())
        all_targets.extend(target.cpu().numpy())
        all_probs.extend(caps_probs[:, 1].cpu().numpy())
    
    # Convert to numpy arrays
    all_predictions = np.array(all_predictions)
    all_targets = np.array(all_targets)
    all_probs = np.array(all_probs)
    
    # Calculate metrics
    accuracy = accuracy_score(all_targets, all_predictions) * 100
    precision = precision_score(all_targets, all_predictions, average='binary', zero_division=0) * 100
    recall = recall_score(all_targets, all_predictions, average='binary', zero_division=0) * 100
    f1 = f1_score(all_targets, all_predictions, average='binary', zero_division=0) * 100
    
    try:
        auc = roc_auc_score(all_targets, all_probs) * 100
    except:
        auc = 50.0
    
    # Confusion matrix
    cm = confusion_matrix(all_targets, all_predictions)
    
    # Calculate specificity
    tn, fp, fn, tp = cm.ravel()
    specificity = tn / (tn + fp) * 100 if (tn + fp) > 0 else 0
    sensitivity = recall  # Same as recall
    
    results = {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'sensitivity': sensitivity,
        'specificity': specificity,
        'f1_score': f1,
        'auc_roc': auc,
        'confusion_matrix': cm.tolist(),
        'true_negatives': int(tn),
        'false_positives': int(fp),
        'false_negatives': int(fn),
        'true_positives': int(tp)
    }
    
    # Print results
    print("\n" + "=" * 50)
    print("EVALUATION RESULTS")
    print("=" * 50)
    print(f"Accuracy:    {accuracy:.2f}%")
    print(f"Precision:   {precision:.2f}%")
    print(f"Recall:      {recall:.2f}%")
    print(f"Specificity: {specificity:.2f}%")
    print(f"F1 Score:    {f1:.2f}%")
    print(f"AUC-ROC:     {auc:.2f}%")
    print("\nConfusion Matrix:")
    print(f"  TN: {tn}, FP: {fp}")
    print(f"  FN: {fn}, TP: {tp}")
    print("=" * 50)
    
    # Save results
    if save_results:
        # Save metrics
        results_path = os.path.join(RESULTS_DIR, 'evaluation_results.json')
        with open(results_path, 'w') as f:
            json.dump(results, f, indent=2)
        
        # Plot ROC curve
        fpr, tpr, _ = roc_curve(all_targets, all_probs)
        
        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, color='blue', lw=2, 
                label=f'ROC curve (AUC = {auc:.2f}%)')
        plt.plot([0, 1], [0, 1], color='gray', linestyle='--')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('Receiver Operating Characteristic (ROC) Curve')
        plt.legend(loc='lower right')
        plt.grid(True)
        
        roc_path = os.path.join(RESULTS_DIR, 'roc_curve.png')
        plt.savefig(roc_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        # Plot confusion matrix
        plt.figure(figsize=(8, 6))
        plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
        plt.title('Confusion Matrix')
        plt.colorbar()
        
        classes = ['Normal', 'CAD']
        tick_marks = np.arange(len(classes))
        plt.xticks(tick_marks, classes)
        plt.yticks(tick_marks, classes)
        
        thresh = cm.max() / 2.
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                plt.text(j, i, format(cm[i, j], 'd'),
                        ha="center", va="center",
                        color="white" if cm[i, j] > thresh else "black")
        
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.tight_layout()
        
        cm_path = os.path.join(RESULTS_DIR, 'confusion_matrix.png')
        plt.savefig(cm_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"\nResults saved to {RESULTS_DIR}")
    
    return results


def main():
    """Main training script"""
    print("=" * 60)
    print("Federated Attention-Capsule CNN for CAD Screening")
    print("=" * 60)
    
    # Set random seeds
    config = get_config()
    torch.manual_seed(config.training.seed)
    np.random.seed(config.training.seed)
    
    # Check device
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"\nUsing device: {device}")
    
    if device == 'cuda':
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
    
    # Create data loaders
    print("\nLoading data...")
    try:
        data_loaders = create_data_loaders(
            data_dir=DATA_DIR,
            config=config,
            federated=True
        )
        
        print(f"Train samples: {len(data_loaders['train_indices'])}")
        print(f"Val samples: {len(data_loaders['val_indices'])}")
        print(f"Test samples: {len(data_loaders['test_indices'])}")
        
        if 'client_stats' in data_loaders:
            print("\nFederated client distribution:")
            for client_id, stats in data_loaders['client_stats'].items():
                print(f"  Client {client_id}: {stats['total_samples']} samples, "
                      f"CAD ratio: {stats['cad_ratio']:.2f}")
    except Exception as e:
        print(f"Error loading data: {e}")
        print("Creating synthetic data for testing...")
        
        # Create synthetic data for testing
        from torch.utils.data import TensorDataset
        
        num_samples = 500
        X = torch.randn(num_samples, config.ecg.num_leads, config.ecg.segment_length)
        y = torch.randint(0, 2, (num_samples,))
        
        dataset = TensorDataset(X, y)
        train_size = int(0.7 * num_samples)
        val_size = int(0.15 * num_samples)
        test_size = num_samples - train_size - val_size
        
        train_dataset, val_dataset, test_dataset = torch.utils.data.random_split(
            dataset, [train_size, val_size, test_size]
        )
        
        data_loaders = {
            'train_loader': DataLoader(train_dataset, batch_size=32, shuffle=True),
            'val_loader': DataLoader(val_dataset, batch_size=32),
            'test_loader': DataLoader(test_dataset, batch_size=32)
        }
    
    # Create model
    print("\nCreating model...")
    model = AttentionCapsuleCNN(config)
    print(ModelFactory.get_model_summary(model, (config.ecg.num_leads, config.ecg.segment_length)))
    
    # Choose training mode
    training_mode = config.federated.aggregation_method if hasattr(config, 'federated') else 'centralized'
    
    if training_mode in ['fedavg', 'fedprox'] and 'federated_loader' in data_loaders:
        # Federated training
        print("\n" + "=" * 60)
        print("FEDERATED TRAINING MODE")
        print("=" * 60)
        
        loss_fn = CombinedLoss()
        
        fed_server = create_federated_training(
            model=model,
            data_loaders=data_loaders,
            config=config.federated,
            loss_fn=loss_fn
        )
        
        results = fed_server.train(
            num_rounds=config.federated.rounds,
            val_loader=data_loaders['val_loader']
        )
        
        # Get final model
        final_model = results['final_model']
        
    else:
        # Centralized training
        print("\n" + "=" * 60)
        print("CENTRALIZED TRAINING MODE")
        print("=" * 60)
        
        trainer = Trainer(model, config, device)
        
        results = trainer.train(
            train_loader=data_loaders['train_loader'],
            val_loader=data_loaders['val_loader'],
            num_epochs=config.training.num_epochs
        )
        
        final_model = results['model']
    
    # Evaluate on test set
    print("\n" + "=" * 60)
    print("FINAL EVALUATION")
    print("=" * 60)
    
    test_results = evaluate_model(
        model=final_model,
        test_loader=data_loaders['test_loader'],
        device=device
    )
    
    # Save final model
    final_model_path = os.path.join(MODEL_DIR, 'final_model.pth')
    torch.save({
        'model_state_dict': final_model.state_dict(),
        'config': config,
        'test_results': test_results
    }, final_model_path)
    print(f"\nFinal model saved to {final_model_path}")
    
    print("\n" + "=" * 60)
    print("TRAINING COMPLETE")
    print("=" * 60)
    
    return final_model, test_results


if __name__ == "__main__":
    main()
