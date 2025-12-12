import os
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
from tqdm import tqdm
import numpy as np
from datetime import datetime

from model import create_model
from dataset import create_dataloaders


def train_epoch(model, train_loader, criterion, optimizer, device):
    """Train for one epoch."""
    model.train()
    running_loss = 0.0
    running_mae = 0.0
    
    for images, labels in tqdm(train_loader, desc="Training"):
        images = images.to(device)
        labels = labels.to(device)
        
        # Forward pass
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        
        # Backward pass
        loss.backward()
        optimizer.step()
        
        # Statistics
        running_loss += loss.item()
        mae = torch.mean(torch.abs(outputs - labels))
        running_mae += mae.item()
    
    epoch_loss = running_loss / len(train_loader)
    epoch_mae = running_mae / len(train_loader)
    
    return epoch_loss, epoch_mae


def validate(model, val_loader, criterion, device):
    """Validate the model."""
    model.eval()
    running_loss = 0.0
    running_mae = 0.0
    all_predictions = []
    all_labels = []
    
    with torch.no_grad():
        for images, labels in tqdm(val_loader, desc="Validating"):
            images = images.to(device)
            labels = labels.to(device)
            
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            running_loss += loss.item()
            mae = torch.mean(torch.abs(outputs - labels))
            running_mae += mae.item()
            
            all_predictions.extend(outputs.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    epoch_loss = running_loss / len(val_loader)
    epoch_mae = running_mae / len(val_loader)
    
    # Calculate additional metrics
    predictions = np.array(all_predictions)
    labels = np.array(all_labels)
    rmse = np.sqrt(np.mean((predictions - labels) ** 2))
    
    return epoch_loss, epoch_mae, rmse


def save_checkpoint(model, optimizer, epoch, loss, filepath):
    """Save model checkpoint."""
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': loss,
    }
    torch.save(checkpoint, filepath)
    print(f"Checkpoint saved to {filepath}")


def load_checkpoint(model, optimizer, filepath, device):
    """Load model checkpoint."""
    checkpoint = torch.load(filepath, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    epoch = checkpoint['epoch']
    loss = checkpoint['loss']
    print(f"Checkpoint loaded from {filepath}")
    return epoch, loss


def train(
    csv_file: str,
    image_dir: str,
    epochs: int = 50,
    batch_size: int = 32,
    learning_rate: float = 0.001,
    train_split: float = 0.8,
    num_workers: int = 4,
    image_size: int = 224,
    pretrained: bool = True,
    freeze_backbone: bool = False,
    save_dir: str = "models",
    resume_from: str = None,
    random_seed: int = 42
):
    """
    Train the banana freshness model.
    
    Args:
        csv_file: Path to CSV file with image filenames and labels
        image_dir: Directory containing images
        epochs: Number of training epochs
        batch_size: Batch size for training
        learning_rate: Initial learning rate
        train_split: Fraction of data for training
        num_workers: Number of data loading workers
        image_size: Image size for resizing
        pretrained: Use pre-trained ResNet weights
        freeze_backbone: Freeze ResNet backbone
        save_dir: Directory to save checkpoints
        resume_from: Path to checkpoint to resume from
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
    
    # Create dataloaders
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
    
    # Create model
    print("\nCreating model...")
    model = create_model(
        pretrained=pretrained,
        freeze_backbone=freeze_backbone,
        device=device
    )
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    # Loss function and optimizer
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)
    
    # Resume from checkpoint if provided
    start_epoch = 0
    best_val_loss = float('inf')
    
    if resume_from and os.path.exists(resume_from):
        print(f"\nResuming from checkpoint: {resume_from}")
        start_epoch, _ = load_checkpoint(model, optimizer, resume_from, device)
    
    # Training loop
    print("\nStarting training...")
    print("=" * 80)
    
    for epoch in range(start_epoch, epochs):
        print(f"\nEpoch {epoch + 1}/{epochs}")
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
        print(f"Learning Rate: {optimizer.param_groups[0]['lr']:.6f}")
        
        # Save checkpoint
        checkpoint_path = os.path.join(save_dir, f"checkpoint_epoch_{epoch + 1}.pth")
        save_checkpoint(model, optimizer, epoch + 1, val_loss, checkpoint_path)
        
        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model_path = os.path.join(save_dir, "best_model.pth")
            save_checkpoint(model, optimizer, epoch + 1, val_loss, best_model_path)
            print(f"✓ New best model saved! (Val Loss: {val_loss:.4f})")
    
    print("\n" + "=" * 80)
    print("Training completed!")
    print(f"Best validation loss: {best_val_loss:.4f}")
    print(f"Models saved in: {save_dir}")


def main():
    parser = argparse.ArgumentParser(description='Train banana freshness model')
    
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
    parser.add_argument('--epochs', type=int, default=50,
                       help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=32,
                       help='Batch size')
    parser.add_argument('--learning_rate', type=float, default=0.001,
                       help='Initial learning rate')
    parser.add_argument('--num_workers', type=int, default=4,
                       help='Number of data loading workers')
    
    # Model arguments
    parser.add_argument('--image_size', type=int, default=224,
                       help='Image size for resizing')
    parser.add_argument('--pretrained', action='store_true', default=True,
                       help='Use pre-trained weights')
    parser.add_argument('--no_pretrained', dest='pretrained', action='store_false',
                       help='Do not use pre-trained weights')
    parser.add_argument('--freeze_backbone', action='store_true',
                       help='Freeze ResNet backbone')
    
    # Other arguments
    parser.add_argument('--save_dir', type=str, default='models',
                       help='Directory to save checkpoints')
    parser.add_argument('--resume_from', type=str, default=None,
                       help='Path to checkpoint to resume from')
    parser.add_argument('--random_seed', type=int, default=42,
                       help='Random seed for reproducibility')
    
    args = parser.parse_args()
    
    # Convert relative paths to absolute paths
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)
    
    csv_file = args.csv_file
    image_dir = args.image_dir
    
    if not os.path.isabs(csv_file):
        csv_file = os.path.join(project_root, csv_file.lstrip('../'))
    if not os.path.isabs(image_dir):
        image_dir = os.path.join(project_root, image_dir.lstrip('../'))
    
    # Run training
    train(
        csv_file=csv_file,
        image_dir=image_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        train_split=args.train_split,
        num_workers=args.num_workers,
        image_size=args.image_size,
        pretrained=args.pretrained,
        freeze_backbone=args.freeze_backbone,
        save_dir=args.save_dir,
        resume_from=args.resume_from,
        random_seed=args.random_seed
    )


if __name__ == "__main__":
    main()

