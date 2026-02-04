"""
Data Loading and Preprocessing Utilities for ECG Data
Handles PTB Diagnostic ECG Database for CAD Screening
"""

import os
import glob
import numpy as np
import pandas as pd
from typing import List, Tuple, Optional, Dict
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler
import torch
from torch.utils.data import Dataset, DataLoader, Subset
import warnings
warnings.filterwarnings('ignore')

from config import ECGConfig, TrainingConfig, get_config


class ECGPreprocessor:
    """ECG Signal Preprocessing Class"""
    
    def __init__(self, config: ECGConfig = None):
        self.config = config or ECGConfig()
        self.scaler = StandardScaler()
        self.is_fitted = False
        
    def remove_baseline_wander(self, signal: np.ndarray, 
                                cutoff_freq: float = 0.5) -> np.ndarray:
        """
        Remove baseline wander using high-pass filter
        
        Args:
            signal: Input ECG signal (samples x leads)
            cutoff_freq: Cutoff frequency for high-pass filter
        """
        from scipy.signal import butter, filtfilt
        
        nyquist = self.config.sampling_rate / 2
        normalized_cutoff = cutoff_freq / nyquist
        b, a = butter(2, normalized_cutoff, btype='high')
        
        filtered_signal = np.zeros_like(signal)
        for i in range(signal.shape[1]):
            filtered_signal[:, i] = filtfilt(b, a, signal[:, i])
        
        return filtered_signal
    
    def remove_powerline_noise(self, signal: np.ndarray, 
                                powerline_freq: float = 50.0) -> np.ndarray:
        """
        Remove powerline interference (50/60 Hz) using notch filter
        
        Args:
            signal: Input ECG signal
            powerline_freq: Powerline frequency (50 Hz or 60 Hz)
        """
        from scipy.signal import iirnotch, filtfilt
        
        nyquist = self.config.sampling_rate / 2
        normalized_freq = powerline_freq / nyquist
        quality_factor = 30.0
        
        b, a = iirnotch(normalized_freq, quality_factor)
        
        filtered_signal = np.zeros_like(signal)
        for i in range(signal.shape[1]):
            filtered_signal[:, i] = filtfilt(b, a, signal[:, i])
        
        return filtered_signal
    
    def bandpass_filter(self, signal: np.ndarray, 
                        lowcut: float = 0.5, 
                        highcut: float = 100.0) -> np.ndarray:
        """
        Apply bandpass filter to ECG signal
        
        Args:
            signal: Input ECG signal
            lowcut: Low cutoff frequency
            highcut: High cutoff frequency
        """
        from scipy.signal import butter, filtfilt
        
        nyquist = self.config.sampling_rate / 2
        low = lowcut / nyquist
        high = highcut / nyquist
        b, a = butter(4, [low, high], btype='band')
        
        filtered_signal = np.zeros_like(signal)
        for i in range(signal.shape[1]):
            filtered_signal[:, i] = filtfilt(b, a, signal[:, i])
        
        return filtered_signal
    
    def normalize(self, signal: np.ndarray, method: str = 'standard') -> np.ndarray:
        """
        Normalize ECG signal
        
        Args:
            signal: Input ECG signal
            method: 'standard' (z-score) or 'minmax'
        """
        if method == 'standard':
            if not self.is_fitted:
                self.scaler.fit(signal)
                self.is_fitted = True
            return self.scaler.transform(signal)
        elif method == 'minmax':
            scaler = MinMaxScaler()
            return scaler.fit_transform(signal)
        else:
            raise ValueError(f"Unknown normalization method: {method}")
    
    def segment_signal(self, signal: np.ndarray) -> np.ndarray:
        """
        Segment continuous ECG signal into fixed-length segments
        
        Args:
            signal: Input ECG signal (samples x leads)
            
        Returns:
            Segmented signal (num_segments x segment_length x leads)
        """
        segment_length = self.config.segment_length
        overlap = self.config.overlap
        step = int(segment_length * (1 - overlap))
        
        num_samples = signal.shape[0]
        num_segments = max(1, (num_samples - segment_length) // step + 1)
        
        segments = []
        for i in range(num_segments):
            start = i * step
            end = start + segment_length
            if end <= num_samples:
                segments.append(signal[start:end, :])
        
        return np.array(segments)
    
    def preprocess(self, signal: np.ndarray, 
                   remove_baseline: bool = True,
                   remove_powerline: bool = True,
                   apply_bandpass: bool = True,
                   normalize: bool = True,
                   segment: bool = True) -> np.ndarray:
        """
        Full preprocessing pipeline
        
        Args:
            signal: Raw ECG signal
            remove_baseline: Whether to remove baseline wander
            remove_powerline: Whether to remove powerline noise
            apply_bandpass: Whether to apply bandpass filter
            normalize: Whether to normalize the signal
            segment: Whether to segment the signal
            
        Returns:
            Preprocessed ECG signal
        """
        processed = signal.copy()
        
        if remove_baseline:
            processed = self.remove_baseline_wander(processed)
        
        if remove_powerline:
            processed = self.remove_powerline_noise(processed)
        
        if apply_bandpass:
            processed = self.bandpass_filter(processed)
        
        if normalize:
            processed = self.normalize(processed)
        
        if segment:
            processed = self.segment_signal(processed)
        
        return processed


class PTBDataset(Dataset):
    """
    PyTorch Dataset for PTB Diagnostic ECG Database
    Simulates CAD labels based on file naming conventions
    """
    
    def __init__(self, 
                 data_dir: str,
                 config: ECGConfig = None,
                 transform=None,
                 preprocess: bool = True,
                 segment: bool = True):
        """
        Initialize PTB Dataset
        
        Args:
            data_dir: Path to CSV files directory
            config: ECG configuration
            transform: Optional transforms to apply
            preprocess: Whether to preprocess signals
            segment: Whether to segment signals
        """
        self.data_dir = data_dir
        self.config = config or ECGConfig()
        self.transform = transform
        self.preprocess = preprocess
        self.segment = segment
        
        self.preprocessor = ECGPreprocessor(self.config)
        
        # Load file list
        self.file_list = self._get_file_list()
        
        # Load and preprocess all data
        self.data, self.labels = self._load_all_data()
        
        print(f"Dataset loaded: {len(self.data)} samples")
        print(f"Class distribution: CAD={sum(self.labels)}, Normal={len(self.labels)-sum(self.labels)}")
    
    def _get_file_list(self) -> List[str]:
        """Get list of all CSV files"""
        pattern = os.path.join(self.data_dir, "*.csv")
        files = glob.glob(pattern)
        return sorted(files)
    
    def _get_label_from_filename(self, filename: str) -> int:
        """
        Extract CAD label from filename
        This is a simulation - in real scenario, labels come from clinical data
        
        Convention:
        - Files with 'l' suffix (e.g., s0014lre.csv) - CAD positive (1)
        - Files with '_' suffix (e.g., s0001_re.csv) - Normal (0)
        - Files with 'a/b/c' suffix - based on majority in dataset
        """
        basename = os.path.basename(filename)
        
        # Extract the pattern before 're.csv'
        name_part = basename.replace('re.csv', '')
        
        # Simple heuristic for label assignment
        # In real application, use actual clinical labels
        if 'l' in name_part[-2:]:  # Contains 'l' near the end
            return 1  # CAD
        elif 'a' in name_part or 'b' in name_part or 'c' in name_part:
            return 1  # CAD (multiple recordings usually indicate disease)
        else:
            return 0  # Normal
    
    def _load_single_file(self, filepath: str) -> Tuple[np.ndarray, int]:
        """Load a single CSV file"""
        try:
            df = pd.read_csv(filepath)
            signal = df.values.astype(np.float32)
            label = self._get_label_from_filename(filepath)
            return signal, label
        except Exception as e:
            print(f"Error loading {filepath}: {e}")
            return None, None
    
    def _load_all_data(self) -> Tuple[List[np.ndarray], List[int]]:
        """Load and preprocess all data"""
        all_segments = []
        all_labels = []
        
        for filepath in self.file_list:
            signal, label = self._load_single_file(filepath)
            
            if signal is None:
                continue
            
            if self.preprocess:
                try:
                    # Preprocess without segmentation first
                    processed = self.preprocessor.preprocess(
                        signal, 
                        segment=False
                    )
                    
                    if self.segment:
                        # Segment the signal
                        segments = self.preprocessor.segment_signal(processed)
                        
                        # Add each segment with the same label
                        for seg in segments:
                            all_segments.append(seg)
                            all_labels.append(label)
                    else:
                        # Pad or truncate to fixed length
                        if len(processed) >= self.config.segment_length:
                            processed = processed[:self.config.segment_length]
                        else:
                            pad_length = self.config.segment_length - len(processed)
                            processed = np.pad(processed, 
                                             ((0, pad_length), (0, 0)), 
                                             mode='constant')
                        all_segments.append(processed)
                        all_labels.append(label)
                        
                except Exception as e:
                    print(f"Error preprocessing {filepath}: {e}")
                    continue
            else:
                all_segments.append(signal)
                all_labels.append(label)
        
        return all_segments, all_labels
    
    def __len__(self) -> int:
        return len(self.data)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Get a single sample"""
        signal = self.data[idx]
        label = self.labels[idx]
        
        # Convert to tensor: (channels, sequence_length)
        signal_tensor = torch.FloatTensor(signal).permute(1, 0)
        label_tensor = torch.LongTensor([label])
        
        if self.transform:
            signal_tensor = self.transform(signal_tensor)
        
        return signal_tensor, label_tensor.squeeze()


class FederatedDataLoader:
    """
    Data loader for Federated Learning
    Splits data across multiple clients (simulating IoT devices)
    """
    
    def __init__(self, 
                 dataset: PTBDataset,
                 num_clients: int = 5,
                 iid: bool = False,
                 alpha: float = 0.5):
        """
        Initialize Federated Data Loader
        
        Args:
            dataset: PTB Dataset instance
            num_clients: Number of federated clients
            iid: If True, data is IID across clients; else non-IID
            alpha: Dirichlet distribution parameter for non-IID split
        """
        self.dataset = dataset
        self.num_clients = num_clients
        self.iid = iid
        self.alpha = alpha
        
        self.client_indices = self._split_data()
    
    def _split_data(self) -> Dict[int, List[int]]:
        """Split data across clients"""
        num_samples = len(self.dataset)
        indices = np.arange(num_samples)
        labels = np.array(self.dataset.labels)
        
        client_indices = {i: [] for i in range(self.num_clients)}
        
        if self.iid:
            # IID split: randomly distribute samples
            np.random.shuffle(indices)
            splits = np.array_split(indices, self.num_clients)
            for i, split in enumerate(splits):
                client_indices[i] = split.tolist()
        else:
            # Non-IID split using Dirichlet distribution
            num_classes = len(np.unique(labels))
            
            for class_idx in range(num_classes):
                class_indices = indices[labels == class_idx]
                np.random.shuffle(class_indices)
                
                # Dirichlet distribution for this class
                proportions = np.random.dirichlet(
                    np.repeat(self.alpha, self.num_clients)
                )
                
                # Distribute samples according to proportions
                proportions = (proportions * len(class_indices)).astype(int)
                proportions[-1] = len(class_indices) - proportions[:-1].sum()
                
                split_indices = np.split(
                    class_indices, 
                    np.cumsum(proportions)[:-1]
                )
                
                for client_id, client_class_indices in enumerate(split_indices):
                    client_indices[client_id].extend(client_class_indices.tolist())
        
        return client_indices
    
    def get_client_dataloader(self, 
                              client_id: int, 
                              batch_size: int = 32,
                              shuffle: bool = True) -> DataLoader:
        """Get DataLoader for a specific client"""
        indices = self.client_indices[client_id]
        subset = Subset(self.dataset, indices)
        
        return DataLoader(
            subset,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=0,
            pin_memory=True
        )
    
    def get_client_data_stats(self) -> Dict:
        """Get statistics about data distribution across clients"""
        stats = {}
        labels = np.array(self.dataset.labels)
        
        for client_id, indices in self.client_indices.items():
            client_labels = labels[indices]
            stats[client_id] = {
                'total_samples': len(indices),
                'cad_positive': int(np.sum(client_labels == 1)),
                'cad_negative': int(np.sum(client_labels == 0)),
                'cad_ratio': float(np.mean(client_labels))
            }
        
        return stats


def create_data_loaders(data_dir: str,
                        config = None,
                        federated: bool = False) -> Dict:
    """
    Create data loaders for training, validation, and testing
    
    Args:
        data_dir: Path to data directory
        config: Model configuration
        federated: Whether to create federated data loaders
        
    Returns:
        Dictionary containing data loaders
    """
    config = config or get_config()
    
    # Create dataset
    dataset = PTBDataset(
        data_dir=data_dir,
        config=config.ecg,
        preprocess=True,
        segment=True
    )
    
    # Get indices for train/val/test split
    num_samples = len(dataset)
    indices = np.arange(num_samples)
    labels = dataset.labels
    
    # Stratified split
    train_idx, temp_idx = train_test_split(
        indices, 
        test_size=(config.training.val_ratio + config.training.test_ratio),
        stratify=labels,
        random_state=config.training.seed
    )
    
    temp_labels = [labels[i] for i in temp_idx]
    val_ratio_adjusted = config.training.val_ratio / (config.training.val_ratio + config.training.test_ratio)
    
    val_idx, test_idx = train_test_split(
        temp_idx,
        test_size=(1 - val_ratio_adjusted),
        stratify=temp_labels,
        random_state=config.training.seed
    )
    
    # Create subsets
    train_subset = Subset(dataset, train_idx)
    val_subset = Subset(dataset, val_idx)
    test_subset = Subset(dataset, test_idx)
    
    result = {
        'dataset': dataset,
        'train_indices': train_idx,
        'val_indices': val_idx,
        'test_indices': test_idx
    }
    
    if federated:
        # Create federated data loaders
        train_dataset = PTBDataset(
            data_dir=data_dir,
            config=config.ecg,
            preprocess=True,
            segment=True
        )
        # Filter to only training indices
        train_dataset.data = [train_dataset.data[i] for i in train_idx]
        train_dataset.labels = [train_dataset.labels[i] for i in train_idx]
        
        fed_loader = FederatedDataLoader(
            dataset=train_dataset,
            num_clients=config.federated.num_clients,
            iid=False,
            alpha=0.5
        )
        
        result['federated_loader'] = fed_loader
        result['client_stats'] = fed_loader.get_client_data_stats()
    
    # Standard data loaders
    result['train_loader'] = DataLoader(
        train_subset,
        batch_size=config.training.batch_size,
        shuffle=True,
        num_workers=config.training.num_workers,
        pin_memory=config.training.pin_memory
    )
    
    result['val_loader'] = DataLoader(
        val_subset,
        batch_size=config.training.batch_size,
        shuffle=False,
        num_workers=config.training.num_workers,
        pin_memory=config.training.pin_memory
    )
    
    result['test_loader'] = DataLoader(
        test_subset,
        batch_size=config.training.batch_size,
        shuffle=False,
        num_workers=config.training.num_workers,
        pin_memory=config.training.pin_memory
    )
    
    return result


# Data augmentation for ECG signals
class ECGAugmentation:
    """Data augmentation techniques for ECG signals"""
    
    @staticmethod
    def add_gaussian_noise(signal: torch.Tensor, std: float = 0.01) -> torch.Tensor:
        """Add Gaussian noise to signal"""
        noise = torch.randn_like(signal) * std
        return signal + noise
    
    @staticmethod
    def random_scaling(signal: torch.Tensor, 
                       scale_range: Tuple[float, float] = (0.9, 1.1)) -> torch.Tensor:
        """Apply random scaling"""
        scale = torch.empty(1).uniform_(*scale_range)
        return signal * scale
    
    @staticmethod
    def time_shift(signal: torch.Tensor, max_shift: int = 100) -> torch.Tensor:
        """Apply random time shift"""
        shift = torch.randint(-max_shift, max_shift + 1, (1,)).item()
        return torch.roll(signal, shifts=shift, dims=-1)
    
    @staticmethod
    def random_crop(signal: torch.Tensor, crop_length: int = 4500) -> torch.Tensor:
        """Random crop of the signal"""
        _, total_length = signal.shape
        if total_length <= crop_length:
            return signal
        
        start = torch.randint(0, total_length - crop_length, (1,)).item()
        return signal[:, start:start + crop_length]
    
    @staticmethod
    def mixup(signal1: torch.Tensor, signal2: torch.Tensor, 
              label1: torch.Tensor, label2: torch.Tensor,
              alpha: float = 0.2) -> Tuple[torch.Tensor, torch.Tensor]:
        """Mixup augmentation"""
        lam = torch.distributions.Beta(alpha, alpha).sample()
        mixed_signal = lam * signal1 + (1 - lam) * signal2
        mixed_label = lam * label1 + (1 - lam) * label2
        return mixed_signal, mixed_label


if __name__ == "__main__":
    # Test data loading
    from config import get_config, DATA_DIR
    
    config = get_config()
    
    print("Testing data loading...")
    print(f"Data directory: {DATA_DIR}")
    
    # Create data loaders
    loaders = create_data_loaders(DATA_DIR, config, federated=True)
    
    print(f"\nTrain samples: {len(loaders['train_indices'])}")
    print(f"Val samples: {len(loaders['val_indices'])}")
    print(f"Test samples: {len(loaders['test_indices'])}")
    
    # Test federated data distribution
    if 'client_stats' in loaders:
        print("\nFederated Client Statistics:")
        for client_id, stats in loaders['client_stats'].items():
            print(f"  Client {client_id}: {stats}")
    
    # Test batch loading
    for batch_signal, batch_label in loaders['train_loader']:
        print(f"\nBatch shape: {batch_signal.shape}")
        print(f"Label shape: {batch_label.shape}")
        print(f"Labels: {batch_label[:5]}")
        break
