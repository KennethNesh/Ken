# Federated Attention-Capsule CNN with Bio-Inspired Optimization for Coronary Artery Disease Screening Using Wearable IoT Sensors

## Project Overview

This project implements a novel deep learning architecture for **Coronary Artery Disease (CAD) screening** using ECG signals from wearable IoT sensors. The system combines:

1. **Federated Learning** - Privacy-preserving distributed training across multiple IoT devices
2. **Attention Mechanisms** - Multi-head self-attention, channel attention, and temporal attention
3. **Capsule Networks** - Dynamic routing for capturing spatial hierarchies
4. **Bio-Inspired Optimization** - PSO, Genetic Algorithm, and Whale Optimization
5. **CNN Backbone** - Residual convolutional blocks for feature extraction

## Architecture

```
ECG Signal (15 leads × 5000 samples)
        │
        ▼
┌───────────────────────┐
│  Cross-Lead Attention │
└───────────────────────┘
        │
        ▼
┌───────────────────────┐
│    CNN Backbone       │
│  (Residual Blocks)    │
└───────────────────────┘
        │
        ▼
┌───────────────────────┐
│  Channel Attention    │
└───────────────────────┘
        │
        ▼
┌───────────────────────┐
│  Temporal Attention   │
└───────────────────────┘
        │
        ▼
┌───────────────────────┐
│  Transformer Blocks   │
│  (Multi-Head Attn)    │
└───────────────────────┘
        │
        ▼
┌───────────────────────┐
│  Primary Capsules     │
└───────────────────────┘
        │
        ▼
┌───────────────────────┐
│   Digit Capsules      │
│  (Dynamic Routing)    │
└───────────────────────┘
        │
        ▼
    CAD / Normal
```

## Project Structure

```
CNN_Proj/
├── config.py              # Configuration settings
├── data_loader.py         # Data loading and preprocessing
├── attention_module.py    # Attention mechanisms
├── capsule_layers.py      # Capsule network components
├── model.py               # Main model architecture
├── bio_optimizer.py       # Bio-inspired optimizers
├── federated_learning.py  # Federated learning framework
├── train.py               # Training pipeline
├── utils.py               # Utility functions
├── main.py                # Main entry point
├── requirements.txt       # Dependencies
└── PTB diagnostic ecg database csv files/
    └── [ECG CSV files]
```

## Installation

1. **Clone or download the project**

2. **Create a virtual environment** (recommended):
```bash
python -m venv venv
venv\Scripts\activate  # Windows
source venv/bin/activate  # Linux/Mac
```

3. **Install dependencies**:
```bash
pip install -r requirements.txt
```

4. **Install PyTorch with CUDA** (for GPU support):
```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

## Usage

### Display System Information
```bash
python main.py --mode info
```

### Train the Model

**Centralized Training:**
```bash
python main.py --mode train --epochs 100 --batch-size 32 --lr 0.001
```

**Federated Learning:**
```bash
python main.py --mode train --federated --num-clients 5 --fed-rounds 50
```

**With Bio-Inspired Optimization:**
```bash
python main.py --mode train --bio-optim hybrid
```

### Evaluate a Trained Model
```bash
python main.py --mode evaluate --model-path models/best_model.pth
```

### Run Inference
```bash
python main.py --mode inference --model-path models/final_model.pth --data-dir path/to/ecg.csv
```

## Configuration

Key configuration parameters in `config.py`:

### ECG Configuration
- `sampling_rate`: 1000 Hz
- `num_leads`: 15 ECG leads
- `segment_length`: 5000 samples (5 seconds)

### Model Configuration
- `conv_filters`: [64, 128, 256, 512]
- `attention_heads`: 8
- `capsule_dim`: 16
- `num_classes`: 2 (Normal/CAD)

### Federated Learning
- `num_clients`: 5
- `rounds`: 50
- `local_epochs`: 5
- `aggregation_method`: 'fedavg' or 'fedprox'
- `differential_privacy`: True

### Bio-Inspired Optimization
- `optimizer_type`: 'pso', 'ga', 'woa', or 'hybrid'
- `population_size`: 30
- `max_iterations`: 100

## Data Format

The system expects ECG data in CSV format with 15 columns:
- Standard 12-lead ECG: I, II, III, aVR, aVL, aVF, V1-V6
- Frank leads: VX, VY, VZ

Example CSV structure:
```csv
i,ii,iii,avr,avl,avf,v1,v2,v3,v4,v5,v6,vx,vy,vz
-0.2805,-0.067,0.2135,0.174,-0.247,0.073,-0.0645,-0.1105,-0.096,-0.2385,-0.1585,-0.13,-0.023,0.084,0.0725
...
```

## Model Components

### 1. Attention Module (`attention_module.py`)
- **Multi-Head Self-Attention**: Captures global temporal dependencies
- **Channel Attention**: Emphasizes important ECG leads
- **Temporal Attention**: Focuses on significant time segments
- **Cross-Lead Attention**: Models inter-lead relationships

### 2. Capsule Network (`capsule_layers.py`)
- **Primary Capsules**: Convert CNN features to capsule representations
- **Digit Capsules**: Class-specific capsules with dynamic routing
- **Margin Loss**: Capsule-specific loss function

### 3. Bio-Inspired Optimizers (`bio_optimizer.py`)
- **PSO**: Particle Swarm Optimization
- **GA**: Genetic Algorithm
- **WOA**: Whale Optimization Algorithm
- **Hybrid**: Adaptive combination of all three

### 4. Federated Learning (`federated_learning.py`)
- **FedAvg**: Federated Averaging
- **FedProx**: Federated Proximal
- **Differential Privacy**: Privacy-preserving aggregation
- **Secure Aggregation**: Cryptographic protection

## Training Output

The training process generates:
- `models/best_model.pth` - Best performing model
- `models/final_model.pth` - Final trained model
- `logs/training_metrics.json` - Training history
- `results/training_curves.png` - Loss/accuracy plots
- `results/roc_curve.png` - ROC curve
- `results/confusion_matrix.png` - Confusion matrix
- `results/evaluation_results.json` - Test metrics

## Performance Metrics

The system evaluates:
- **Accuracy**: Overall classification accuracy
- **Precision**: Positive predictive value
- **Recall (Sensitivity)**: True positive rate
- **Specificity**: True negative rate
- **F1 Score**: Harmonic mean of precision and recall
- **AUC-ROC**: Area under ROC curve

## References

1. Sabour, S., Frosst, N., & Hinton, G. E. (2017). Dynamic Routing Between Capsules.
2. Vaswani, A., et al. (2017). Attention Is All You Need.
3. McMahan, B., et al. (2017). Communication-Efficient Learning of Deep Networks from Decentralized Data.
4. Kennedy, J., & Eberhart, R. (1995). Particle Swarm Optimization.
5. Mirjalili, S., & Lewis, A. (2016). The Whale Optimization Algorithm.

## License

This project is for educational and research purposes.

## Citation

If you use this code in your research, please cite:
```
@article{federated_attention_capsule_cnn,
  title={Federated Attention-Capsule CNN with Bio-Inspired Optimization for Coronary Artery Disease Screening Using Wearable IoT Sensors},
  year={2026}
}
```

## Contact

For questions or issues, please open an issue in the repository.
