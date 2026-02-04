"""
Federated Attention-Capsule CNN with Bio-Inspired Optimization
for Coronary Artery Disease Screening Using Wearable IoT Sensors

Main Entry Point
"""

import argparse
import sys
import os

# Add project root and local libs to path
project_root = os.path.dirname(os.path.abspath(__file__))
libs_path = os.path.join(project_root, 'libs')
sys.path.insert(0, libs_path)
sys.path.insert(0, project_root)

from config import get_config, print_config
from train import main as train_main, evaluate_model
from model import AttentionCapsuleCNN, ModelFactory
from utils import set_seed, get_device_info


def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(
        description='Federated Attention-Capsule CNN for CAD Screening',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    # Mode selection
    parser.add_argument('--mode', type=str, default='train',
                        choices=['train', 'evaluate', 'inference', 'info'],
                        help='Operation mode')
    
    # Training parameters
    parser.add_argument('--epochs', type=int, default=100,
                        help='Number of training epochs')
    parser.add_argument('--batch-size', type=int, default=32,
                        help='Batch size')
    parser.add_argument('--lr', type=float, default=0.001,
                        help='Learning rate')
    
    # Federated learning
    parser.add_argument('--federated', action='store_true',
                        help='Enable federated learning')
    parser.add_argument('--num-clients', type=int, default=5,
                        help='Number of federated clients')
    parser.add_argument('--fed-rounds', type=int, default=50,
                        help='Number of federation rounds')
    
    # Bio-inspired optimization
    parser.add_argument('--bio-optim', type=str, default='none',
                        choices=['none', 'pso', 'ga', 'woa', 'hybrid'],
                        help='Bio-inspired optimizer type')
    
    # Model
    parser.add_argument('--model-path', type=str, default=None,
                        help='Path to saved model')
    
    # Data
    parser.add_argument('--data-dir', type=str, default=None,
                        help='Data directory path')
    
    # Device
    parser.add_argument('--device', type=str, default='auto',
                        choices=['auto', 'cuda', 'cpu'],
                        help='Computing device')
    
    # Seed
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')
    
    return parser.parse_args()


def show_info():
    """Display system and configuration information"""
    print("=" * 60)
    print("FEDERATED ATTENTION-CAPSULE CNN FOR CAD SCREENING")
    print("=" * 60)
    
    # Device info
    print("\n[Device Information]")
    device_info = get_device_info()
    for key, value in device_info.items():
        print(f"  {key}: {value}")
    
    # Configuration
    print("\n[Default Configuration]")
    config = get_config()
    print_config(config)
    
    # Model info
    print("\n[Model Architecture]")
    model = AttentionCapsuleCNN(config)
    summary = ModelFactory.get_model_summary(
        model, 
        (config.ecg.num_leads, config.ecg.segment_length)
    )
    print(summary)


def run_inference(model_path: str, data_path: str):
    """Run inference on ECG data"""
    import torch
    from data_loader import PTBDataset
    from utils import ModelInterpreter
    
    # Load model
    config = get_config()
    model = AttentionCapsuleCNN(config)
    
    checkpoint = torch.load(model_path, map_location='cpu')
    model.load_state_dict(checkpoint['model_state_dict'])
    
    # Create interpreter
    interpreter = ModelInterpreter(model)
    
    # Load data
    if os.path.isfile(data_path):
        import pandas as pd
        data = pd.read_csv(data_path).values
        x = torch.FloatTensor(data).T.unsqueeze(0)
    else:
        print(f"Error: Data file not found: {data_path}")
        return
    
    # Generate report
    patient_id = os.path.basename(data_path).replace('.csv', '')
    report = interpreter.generate_report(x, patient_id=patient_id)
    
    return report


def main():
    """Main entry point"""
    args = parse_args()
    
    # Set seed
    set_seed(args.seed)
    
    # Get configuration
    config = get_config()
    
    # Override config with command line arguments
    if args.epochs:
        config.training.num_epochs = args.epochs
    if args.batch_size:
        config.training.batch_size = args.batch_size
    if args.lr:
        config.training.learning_rate = args.lr
    if args.num_clients:
        config.federated.num_clients = args.num_clients
    if args.fed_rounds:
        config.federated.rounds = args.fed_rounds
    if args.federated:
        config.federated.aggregation_method = 'fedavg'
    if args.bio_optim != 'none':
        config.bio_optim.optimizer_type = args.bio_optim
    
    # Execute based on mode
    if args.mode == 'info':
        show_info()
    
    elif args.mode == 'train':
        print("Starting training...")
        train_main()
    
    elif args.mode == 'evaluate':
        if args.model_path is None:
            print("Error: --model-path required for evaluation")
            return
        
        import torch
        from data_loader import create_data_loaders
        from config import DATA_DIR
        
        # Load model
        model = AttentionCapsuleCNN(config)
        checkpoint = torch.load(args.model_path, map_location='cpu')
        model.load_state_dict(checkpoint['model_state_dict'])
        
        # Load data
        data_dir = args.data_dir or DATA_DIR
        loaders = create_data_loaders(data_dir, config)
        
        # Evaluate
        device = args.device if args.device != 'auto' else ('cuda' if torch.cuda.is_available() else 'cpu')
        results = evaluate_model(model, loaders['test_loader'], device=device)
        
    elif args.mode == 'inference':
        if args.model_path is None or args.data_dir is None:
            print("Error: --model-path and --data-dir required for inference")
            return
        
        run_inference(args.model_path, args.data_dir)
    
    else:
        print(f"Unknown mode: {args.mode}")


if __name__ == "__main__":
    main()
