import os
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
from tqdm import tqdm
import numpy as np

from model import create_model
from dataset import create_dataloaders
from train import train_epoch, validate, save_checkpoint, load_checkpoint


def setup_differential_learning_rates(model, backbone_lr, head_lr):
    """
    Set up differential learning rates for backbone and regression head.
    
    Args:
        model: The model
        backbone_lr: Learning rate for ResNet backbone
        head_lr: Learning rate for regression head
    
    Returns:
        Optimizer with parameter groups
    """
    # Separate parameters into backbone and head
    backbone_params = []
    head_params = []
    
    for name, param in model.named_parameters():
        if 'backbone' in name:
            backbone_params.append(param)
        else:
            head_params.append(param)
    
    optimizer = optim.Adam([
        {'params': backbone_params, 'lr': backbone_lr},
        {'params': head_params, 'lr': head_lr}
    ], weight_decay=1e-4)
    
    print(f"Backbone learning rate: {backbone_lr}")
    print(f"Head learning rate: {head_lr}")
    print(f"Backbone parameters: {sum(p.numel() for p in backbone_params):,}")
    print(f"Head parameters: {sum(p.numel() for p in head_params):,}")
    
    return optimizer


def finetune(
    checkpoint_path: str,
    csv_file: str,
    image_dir: str,
    epochs: int = 30,
    batch_size: int = 32,
    learning_rate: float = 0.0001,
    backbone_lr: float = None,
    head_lr: float = None,
    train_split: float = 0.8,
    num_workers: int = 4,
    image_size: int = 224,
    unfreeze_backbone: bool = True,
    save_dir: str = "models",
    save_prefix: str = "finetuned",
    random_seed: int = 42
):
    """
    Fine-tune the banana freshness model.
    
    Args:
        checkpoint_path: Path to checkpoint to fine-tune from
        csv_file: Path to CSV file with image filenames and labels
        image_dir: Directory containing images
        epochs: Number of fine-tuning epochs
        batch_size: Batch size for training
        learning_rate: Learning rate (used if backbone_lr/head_lr not specified)
        backbone_lr: Learning rate for backbone (if None, uses learning_rate)
        head_lr: Learning rate for head (if None, uses learning_rate)
        train_split: Fraction of data for training
        num_workers: Number of data loading workers
        image_size: Image size for resizing
        unfreeze_backbone: Whether to unfreeze the backbone
        save_dir: Directory to save checkpoints
        save_prefix: Prefix for saved checkpoints
        random_seed: Random seed for reproducibility
    """
    # Set random seeds for reproducibility
    torch.manual_seed(random_seed)
    np.random.seed(random_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(random_seed)
        torch.cuda.manual_seed_all(random_seed)
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Create save directory
    os.makedirs(save_dir, exist_ok=True)
    
    # Load model from checkpoint
    print(f"\nLoading model from {checkpoint_path}...")
    model = create_model(pretrained=False, freeze_backbone=False, device=device)
    
    # Load model weights (but not optimizer state for fresh fine-tuning)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    best_val_loss = checkpoint.get('loss', float('inf'))
    start_epoch = checkpoint.get('epoch', 0)
    print(f"Loaded model from epoch {start_epoch} with loss {best_val_loss:.4f}")
    
    # Unfreeze backbone if requested
    if unfreeze_backbone:
        print("\nUnfreezing backbone for fine-tuning...")
        model.unfreeze_backbone()
    else:
        print("\nKeeping backbone frozen...")
        model.freeze_backbone()
    
    # Count trainable parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    # Create dataloaders (using same split as original training)
    print("\nCreating dataloaders...")
    train_loader, val_loader = create_dataloaders(
        csv_file=csv_file,
        image_dir=image_dir,
        train_split=train_split,
        batch_size=batch_size,
        num_workers=num_workers,
        image_size=image_size,
        random_seed=random_seed
    )
    
    print(f"Train batches: {len(train_loader)}")
    print(f"Validation batches: {len(val_loader)}")
    
    # Setup optimizer with differential learning rates if specified
    if backbone_lr is not None and head_lr is not None:
        print("\nUsing differential learning rates...")
        optimizer = setup_differential_learning_rates(model, backbone_lr, head_lr)
    else:
        print(f"\nUsing uniform learning rate: {learning_rate}")
        optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    
    # Loss function and scheduler
    criterion = nn.MSELoss()
    scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)
    
    # Training loop
    print("\nStarting fine-tuning...")
    print("=" * 80)
    
    for epoch in range(epochs):
        print(f"\nFine-tuning Epoch {epoch + 1}/{epochs}")
        print("-" * 80)
        
        # Train
        train_loss, train_mae = train_epoch(model, train_loader, criterion, optimizer, device)
        
        # Validate
        val_loss, val_mae, val_rmse = validate(model, val_loader, criterion, device)
        
        # Learning rate scheduling
        scheduler.step(val_loss)
        
        # Print metrics
        print(f"\nTrain Loss: {train_loss:.4f} | Train MAE: {train_mae:.4f}")
        print(f"Val Loss: {val_loss:.4f} | Val MAE: {val_mae:.4f} | Val RMSE: {val_rmse:.4f}")
        
        # Print learning rates
        if backbone_lr is not None and head_lr is not None:
            print(f"Backbone LR: {optimizer.param_groups[0]['lr']:.6f} | "
                  f"Head LR: {optimizer.param_groups[1]['lr']:.6f}")
        else:
            print(f"Learning Rate: {optimizer.param_groups[0]['lr']:.6f}")
        
        # Save checkpoint
        checkpoint_path_epoch = os.path.join(save_dir, f"{save_prefix}_epoch_{epoch + 1}.pth")
        save_checkpoint(model, optimizer, epoch + 1, val_loss, checkpoint_path_epoch)
        
        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model_path = os.path.join(save_dir, f"{save_prefix}_best.pth")
            save_checkpoint(model, optimizer, epoch + 1, val_loss, best_model_path)
            print(f"✓ New best model saved! (Val Loss: {val_loss:.4f})")
    
    print("\n" + "=" * 80)
    print("Fine-tuning completed!")
    print(f"Best validation loss: {best_val_loss:.4f}")
    print(f"Models saved in: {save_dir}")
    print(f"Best model: {save_dir}/{save_prefix}_best.pth")


def main():
    parser = argparse.ArgumentParser(description='Fine-tune banana freshness model')
    
    # Checkpoint argument
    parser.add_argument('--checkpoint', type=str, default='models/best_model.pth',
                       help='Path to checkpoint to fine-tune from')
    
    # Data arguments
    parser.add_argument('--csv_file', type=str,
                       default='../data/banana_days_471_synced_with_id.csv',
                       help='Path to CSV file')
    parser.add_argument('--image_dir', type=str,
                       default='../data/banana_images_jpg',
                       help='Directory containing images')
    parser.add_argument('--train_split', type=float, default=0.8,
                       help='Fraction of data for training')
    
    # Training arguments
    parser.add_argument('--epochs', type=int, default=30,
                       help='Number of fine-tuning epochs')
    parser.add_argument('--batch_size', type=int, default=32,
                       help='Batch size')
    parser.add_argument('--learning_rate', type=float, default=0.0001,
                       help='Learning rate (used if backbone_lr/head_lr not specified)')
    parser.add_argument('--backbone_lr', type=float, default=None,
                       help='Learning rate for backbone (for differential LR)')
    parser.add_argument('--head_lr', type=float, default=None,
                       help='Learning rate for head (for differential LR)')
    parser.add_argument('--num_workers', type=int, default=4,
                       help='Number of data loading workers')
    
    # Model arguments
    parser.add_argument('--image_size', type=int, default=224,
                       help='Image size for resizing')
    parser.add_argument('--unfreeze_backbone', action='store_true', default=True,
                       help='Unfreeze ResNet backbone for fine-tuning')
    parser.add_argument('--freeze_backbone', dest='unfreeze_backbone', action='store_false',
                       help='Keep backbone frozen')
    
    # Other arguments
    parser.add_argument('--save_dir', type=str, default='models',
                       help='Directory to save checkpoints')
    parser.add_argument('--save_prefix', type=str, default='finetuned',
                       help='Prefix for saved checkpoints')
    parser.add_argument('--random_seed', type=int, default=42,
                       help='Random seed for reproducibility')
    
    args = parser.parse_args()
    
    # Convert relative paths to absolute paths
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)
    
    checkpoint_path = args.checkpoint
    csv_file = args.csv_file
    image_dir = args.image_dir
    
    if not os.path.isabs(checkpoint_path):
        checkpoint_path = os.path.join(project_root, checkpoint_path)
    if not os.path.isabs(csv_file):
        csv_file = os.path.join(project_root, csv_file.lstrip('../'))
    if not os.path.isabs(image_dir):
        image_dir = os.path.join(project_root, image_dir.lstrip('../'))
    
    # Run fine-tuning
    finetune(
        checkpoint_path=checkpoint_path,
        csv_file=csv_file,
        image_dir=image_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        backbone_lr=args.backbone_lr,
        head_lr=args.head_lr,
        train_split=args.train_split,
        num_workers=args.num_workers,
        image_size=args.image_size,
        unfreeze_backbone=args.unfreeze_backbone,
        save_dir=args.save_dir,
        save_prefix=args.save_prefix,
        random_seed=args.random_seed
    )


if __name__ == "__main__":
    main()

