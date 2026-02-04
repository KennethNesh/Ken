"""
Utility Functions for Federated Attention-Capsule CNN
Includes visualization, IoT simulation, and model interpretation
"""

import os
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from typing import Dict, List, Tuple, Optional
from datetime import datetime
import json

from config import RESULTS_DIR, ECGConfig


class ECGVisualizer:
    """Visualization utilities for ECG signals and model outputs"""
    
    def __init__(self, config: ECGConfig = None):
        self.config = config or ECGConfig()
        self.lead_names = self.config.lead_names
    
    def plot_ecg_signal(self,
                        signal: np.ndarray,
                        title: str = "ECG Signal",
                        leads_to_plot: List[int] = None,
                        save_path: str = None):
        """
        Plot ECG signal with multiple leads
        
        Args:
            signal: ECG signal (leads x samples) or (samples x leads)
            title: Plot title
            leads_to_plot: Indices of leads to plot (default: all)
            save_path: Path to save figure
        """
        # Ensure shape is (leads, samples)
        if signal.shape[0] > signal.shape[1]:
            signal = signal.T
        
        num_leads = signal.shape[0]
        num_samples = signal.shape[1]
        
        if leads_to_plot is None:
            leads_to_plot = list(range(min(num_leads, 12)))
        
        num_plots = len(leads_to_plot)
        
        fig, axes = plt.subplots(num_plots, 1, figsize=(15, 2 * num_plots), sharex=True)
        if num_plots == 1:
            axes = [axes]
        
        time_axis = np.arange(num_samples) / self.config.sampling_rate
        
        for i, lead_idx in enumerate(leads_to_plot):
            axes[i].plot(time_axis, signal[lead_idx], color='blue', linewidth=0.5)
            lead_name = self.lead_names[lead_idx] if lead_idx < len(self.lead_names) else f'Lead {lead_idx}'
            axes[i].set_ylabel(lead_name)
            axes[i].grid(True, alpha=0.3)
            axes[i].axhline(y=0, color='gray', linestyle='--', alpha=0.5)
        
        axes[-1].set_xlabel('Time (s)')
        plt.suptitle(title)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        
        plt.show()
        plt.close()
    
    def plot_attention_weights(self,
                               attention_weights: np.ndarray,
                               signal: np.ndarray = None,
                               title: str = "Attention Weights",
                               save_path: str = None):
        """
        Plot attention weights overlaid on ECG signal
        
        Args:
            attention_weights: Attention weights (1D array)
            signal: Optional ECG signal to overlay
            title: Plot title
            save_path: Path to save figure
        """
        fig, axes = plt.subplots(2, 1, figsize=(15, 6))
        
        # Plot attention weights
        axes[0].bar(range(len(attention_weights)), attention_weights, 
                   color='red', alpha=0.7)
        axes[0].set_ylabel('Attention Weight')
        axes[0].set_title('Temporal Attention Distribution')
        axes[0].grid(True, alpha=0.3)
        
        # Plot signal with attention overlay if provided
        if signal is not None:
            if len(signal.shape) > 1:
                signal = signal.mean(axis=0) if signal.shape[0] < signal.shape[1] else signal.mean(axis=1)
            
            time_axis = np.arange(len(signal)) / self.config.sampling_rate
            
            # Resample attention weights to match signal length
            if len(attention_weights) != len(signal):
                from scipy.ndimage import zoom
                attention_resampled = zoom(attention_weights, len(signal) / len(attention_weights))
            else:
                attention_resampled = attention_weights
            
            axes[1].plot(time_axis, signal, color='blue', linewidth=0.5, label='ECG')
            
            # Create attention overlay
            ax2 = axes[1].twinx()
            ax2.fill_between(time_axis, 0, attention_resampled, 
                           color='red', alpha=0.3, label='Attention')
            ax2.set_ylabel('Attention', color='red')
            
            axes[1].set_xlabel('Time (s)')
            axes[1].set_ylabel('Amplitude', color='blue')
            axes[1].set_title('ECG Signal with Attention Overlay')
            axes[1].grid(True, alpha=0.3)
        
        plt.suptitle(title)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        
        plt.show()
        plt.close()
    
    def plot_capsule_activations(self,
                                 digit_caps: np.ndarray,
                                 class_names: List[str] = None,
                                 title: str = "Capsule Activations",
                                 save_path: str = None):
        """
        Plot capsule activation patterns
        
        Args:
            digit_caps: Digit capsule vectors (num_classes x capsule_dim)
            class_names: Names of classes
            title: Plot title
            save_path: Path to save figure
        """
        if class_names is None:
            class_names = ['Normal', 'CAD']
        
        num_classes, caps_dim = digit_caps.shape
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Plot capsule vectors as heatmap
        im = axes[0].imshow(digit_caps, cmap='viridis', aspect='auto')
        axes[0].set_yticks(range(num_classes))
        axes[0].set_yticklabels(class_names)
        axes[0].set_xlabel('Capsule Dimension')
        axes[0].set_title('Capsule Vector Representations')
        plt.colorbar(im, ax=axes[0])
        
        # Plot capsule lengths (probabilities)
        caps_lengths = np.linalg.norm(digit_caps, axis=1)
        bars = axes[1].bar(class_names, caps_lengths, color=['green', 'red'])
        axes[1].set_ylabel('Capsule Length (Probability)')
        axes[1].set_title('Class Probabilities')
        axes[1].set_ylim(0, 1)
        
        # Add value labels
        for bar, length in zip(bars, caps_lengths):
            axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                        f'{length:.3f}', ha='center', va='bottom')
        
        plt.suptitle(title)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        
        plt.show()
        plt.close()


class IoTSimulator:
    """
    Simulate wearable IoT sensor data acquisition and transmission
    """
    
    def __init__(self, 
                 num_devices: int = 5,
                 sampling_rate: int = 1000,
                 buffer_size: int = 5000):
        """
        Initialize IoT simulator
        
        Args:
            num_devices: Number of simulated IoT devices
            sampling_rate: ECG sampling rate
            buffer_size: Data buffer size per device
        """
        self.num_devices = num_devices
        self.sampling_rate = sampling_rate
        self.buffer_size = buffer_size
        
        self.device_buffers = {i: [] for i in range(num_devices)}
        self.device_status = {i: 'active' for i in range(num_devices)}
        self.transmission_log = []
    
    def simulate_data_acquisition(self, 
                                  device_id: int,
                                  duration_seconds: float = 5.0) -> np.ndarray:
        """
        Simulate ECG data acquisition from a device
        
        Args:
            device_id: Device identifier
            duration_seconds: Duration of acquisition
            
        Returns:
            Simulated ECG data
        """
        num_samples = int(duration_seconds * self.sampling_rate)
        
        # Generate synthetic ECG-like signal
        t = np.linspace(0, duration_seconds, num_samples)
        
        # Base heart rate (60-100 bpm)
        heart_rate = np.random.uniform(60, 100)
        period = 60.0 / heart_rate
        
        # Create ECG-like waveform components
        ecg = np.zeros(num_samples)
        
        for i in range(int(duration_seconds / period) + 1):
            beat_start = int(i * period * self.sampling_rate)
            if beat_start >= num_samples:
                break
            
            # P wave
            p_duration = int(0.08 * self.sampling_rate)
            p_end = min(beat_start + p_duration, num_samples)
            p_t = np.arange(p_end - beat_start) / self.sampling_rate
            ecg[beat_start:p_end] += 0.1 * np.sin(np.pi * p_t / 0.08)
            
            # QRS complex
            qrs_start = beat_start + int(0.12 * self.sampling_rate)
            qrs_duration = int(0.08 * self.sampling_rate)
            qrs_end = min(qrs_start + qrs_duration, num_samples)
            if qrs_start < num_samples:
                qrs_t = np.arange(qrs_end - qrs_start) / self.sampling_rate
                ecg[qrs_start:qrs_end] += np.sin(np.pi * qrs_t / 0.04) * 1.0
            
            # T wave
            t_start = beat_start + int(0.28 * self.sampling_rate)
            t_duration = int(0.16 * self.sampling_rate)
            t_end = min(t_start + t_duration, num_samples)
            if t_start < num_samples:
                t_t = np.arange(t_end - t_start) / self.sampling_rate
                ecg[t_start:t_end] += 0.2 * np.sin(np.pi * t_t / 0.16)
        
        # Add noise
        noise = np.random.normal(0, 0.02, num_samples)
        ecg += noise
        
        # Store in buffer
        self.device_buffers[device_id].append(ecg)
        
        return ecg
    
    def simulate_transmission(self, 
                              device_id: int,
                              latency_ms: float = None,
                              packet_loss_rate: float = 0.01) -> Dict:
        """
        Simulate data transmission from device to server
        
        Args:
            device_id: Device identifier
            latency_ms: Network latency (random if None)
            packet_loss_rate: Probability of packet loss
            
        Returns:
            Transmission result
        """
        if latency_ms is None:
            latency_ms = np.random.uniform(10, 100)
        
        # Simulate packet loss
        if np.random.rand() < packet_loss_rate:
            result = {
                'device_id': device_id,
                'status': 'failed',
                'latency_ms': latency_ms,
                'timestamp': datetime.now().isoformat(),
                'error': 'packet_loss'
            }
        else:
            result = {
                'device_id': device_id,
                'status': 'success',
                'latency_ms': latency_ms,
                'timestamp': datetime.now().isoformat(),
                'data_size_bytes': len(self.device_buffers[device_id][-1]) * 4 if self.device_buffers[device_id] else 0
            }
        
        self.transmission_log.append(result)
        return result
    
    def get_network_statistics(self) -> Dict:
        """Get network transmission statistics"""
        if not self.transmission_log:
            return {'total_transmissions': 0}
        
        successful = [t for t in self.transmission_log if t['status'] == 'success']
        failed = [t for t in self.transmission_log if t['status'] == 'failed']
        
        stats = {
            'total_transmissions': len(self.transmission_log),
            'successful': len(successful),
            'failed': len(failed),
            'success_rate': len(successful) / len(self.transmission_log) * 100,
            'avg_latency_ms': np.mean([t['latency_ms'] for t in successful]) if successful else 0,
            'total_data_bytes': sum(t.get('data_size_bytes', 0) for t in successful)
        }
        
        return stats


class ModelInterpreter:
    """
    Model interpretation and explainability utilities
    """
    
    def __init__(self, model: nn.Module, device: str = 'cuda'):
        self.model = model
        self.device = device if torch.cuda.is_available() else 'cpu'
        self.model.to(self.device)
        self.model.eval()
    
    def get_attention_maps(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Extract attention maps from model
        
        Args:
            x: Input tensor
            
        Returns:
            Dictionary of attention maps
        """
        x = x.to(self.device)
        
        with torch.no_grad():
            outputs = self.model(x, return_attention=True)
        
        return {
            'attention_info': outputs.get('attention_info'),
            'temporal_weights': outputs.get('temporal_weights'),
            'caps_probs': outputs.get('caps_probs'),
            'digit_caps': outputs.get('digit_caps')
        }
    
    def gradient_based_importance(self,
                                  x: torch.Tensor,
                                  target_class: int = None) -> np.ndarray:
        """
        Calculate gradient-based feature importance
        
        Args:
            x: Input tensor
            target_class: Target class for gradient calculation
            
        Returns:
            Importance scores
        """
        x = x.to(self.device)
        x.requires_grad = True
        
        outputs = self.model(x)
        caps_probs = outputs['caps_probs']
        
        if target_class is None:
            target_class = caps_probs.argmax(dim=-1).item()
        
        # Backward pass
        self.model.zero_grad()
        caps_probs[0, target_class].backward()
        
        # Get gradients
        gradients = x.grad.abs().squeeze().cpu().numpy()
        
        # Aggregate across leads
        importance = gradients.mean(axis=0) if len(gradients.shape) > 1 else gradients
        
        return importance
    
    def integrated_gradients(self,
                             x: torch.Tensor,
                             baseline: torch.Tensor = None,
                             steps: int = 50,
                             target_class: int = None) -> np.ndarray:
        """
        Calculate Integrated Gradients attribution
        
        Args:
            x: Input tensor
            baseline: Baseline input (zeros if None)
            steps: Number of interpolation steps
            target_class: Target class
            
        Returns:
            Attribution scores
        """
        x = x.to(self.device)
        
        if baseline is None:
            baseline = torch.zeros_like(x)
        else:
            baseline = baseline.to(self.device)
        
        # Get target class
        with torch.no_grad():
            outputs = self.model(x)
            if target_class is None:
                target_class = outputs['caps_probs'].argmax(dim=-1).item()
        
        # Interpolate between baseline and input
        scaled_inputs = [baseline + (float(i) / steps) * (x - baseline) 
                        for i in range(steps + 1)]
        
        # Calculate gradients for each scaled input
        gradients = []
        for scaled_input in scaled_inputs:
            scaled_input.requires_grad = True
            
            output = self.model(scaled_input)
            caps_probs = output['caps_probs']
            
            self.model.zero_grad()
            caps_probs[0, target_class].backward()
            
            gradients.append(scaled_input.grad.clone())
        
        # Average gradients
        avg_gradients = torch.stack(gradients).mean(dim=0)
        
        # Integrated gradients
        integrated_grads = (x - baseline) * avg_gradients
        attribution = integrated_grads.abs().squeeze().cpu().numpy()
        
        return attribution
    
    def generate_report(self,
                        x: torch.Tensor,
                        patient_id: str = "Unknown",
                        save_dir: str = None) -> Dict:
        """
        Generate comprehensive interpretation report
        
        Args:
            x: Input ECG signal
            patient_id: Patient identifier
            save_dir: Directory to save report
            
        Returns:
            Report dictionary
        """
        save_dir = save_dir or RESULTS_DIR
        os.makedirs(save_dir, exist_ok=True)
        
        x = x.to(self.device)
        
        with torch.no_grad():
            outputs = self.model(x, return_attention=True)
        
        caps_probs = outputs['caps_probs'].cpu().numpy()[0]
        digit_caps = outputs['digit_caps'].cpu().numpy()[0]
        
        # Prediction
        prediction = 'CAD Positive' if caps_probs.argmax() == 1 else 'Normal'
        confidence = caps_probs.max() * 100
        
        # Create report
        report = {
            'patient_id': patient_id,
            'timestamp': datetime.now().isoformat(),
            'prediction': prediction,
            'confidence': float(confidence),
            'probabilities': {
                'normal': float(caps_probs[0] * 100),
                'cad': float(caps_probs[1] * 100)
            },
            'capsule_lengths': {
                'normal': float(np.linalg.norm(digit_caps[0])),
                'cad': float(np.linalg.norm(digit_caps[1]))
            }
        }
        
        # Save report
        report_path = os.path.join(save_dir, f'report_{patient_id}_{datetime.now().strftime("%Y%m%d_%H%M%S")}.json')
        with open(report_path, 'w') as f:
            json.dump(report, f, indent=2)
        
        # Print report
        print("\n" + "=" * 50)
        print(f"CAD SCREENING REPORT - Patient: {patient_id}")
        print("=" * 50)
        print(f"Prediction: {prediction}")
        print(f"Confidence: {confidence:.1f}%")
        print(f"Normal Probability: {caps_probs[0]*100:.1f}%")
        print(f"CAD Probability: {caps_probs[1]*100:.1f}%")
        print("=" * 50)
        
        return report


def set_seed(seed: int = 42):
    """Set random seeds for reproducibility"""
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def count_parameters(model: nn.Module) -> Dict[str, int]:
    """Count model parameters"""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    return {
        'total': total,
        'trainable': trainable,
        'non_trainable': total - trainable
    }


def get_device_info() -> Dict:
    """Get computing device information"""
    info = {
        'cuda_available': torch.cuda.is_available(),
        'device_count': torch.cuda.device_count() if torch.cuda.is_available() else 0,
        'device': 'cuda' if torch.cuda.is_available() else 'cpu'
    }
    
    if torch.cuda.is_available():
        info['gpu_name'] = torch.cuda.get_device_name(0)
        info['gpu_memory_gb'] = torch.cuda.get_device_properties(0).total_memory / 1e9
    
    return info


if __name__ == "__main__":
    # Test utilities
    print("Testing Utility Functions...")
    
    # Test IoT Simulator
    print("\n1. Testing IoT Simulator...")
    iot = IoTSimulator(num_devices=3)
    
    for device_id in range(3):
        ecg = iot.simulate_data_acquisition(device_id, duration_seconds=5.0)
        result = iot.simulate_transmission(device_id)
        print(f"   Device {device_id}: {result['status']}, latency={result['latency_ms']:.1f}ms")
    
    stats = iot.get_network_statistics()
    print(f"   Network stats: {stats}")
    
    # Test ECG Visualizer
    print("\n2. Testing ECG Visualizer...")
    visualizer = ECGVisualizer()
    
    # Create test signal
    test_signal = np.random.randn(15, 5000) * 0.5
    print("   ECG visualizer initialized successfully")
    
    # Test device info
    print("\n3. Device Information:")
    device_info = get_device_info()
    for key, value in device_info.items():
        print(f"   {key}: {value}")
    
    print("\nUtility tests completed!")
