import os
import pandas as pd
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from typing import Optional, Callable


class BananaFreshnessDataset(Dataset):
    """
    PyTorch Dataset for banana freshness classification/regression.
    
    Args:
        csv_file: Path to the CSV file containing image filenames and labels
        image_dir: Directory containing the banana images
        transform: Optional transform to be applied on images
        target_transform: Optional transform to be applied on labels
    """
    
    def __init__(
        self,
        csv_file: str,
        image_dir: str,
        transform: Optional[Callable] = None,
        target_transform: Optional[Callable] = None
    ):
        self.data_frame = pd.read_csv(csv_file)
        self.image_dir = image_dir
        self.transform = transform
        self.target_transform = target_transform
        
    def __len__(self):
        return len(self.data_frame)
    
    def __getitem__(self, idx):
        if torch.is_tensor(idx):
            idx = idx.tolist()
        
        # Get image filename and label
        img_name = self.data_frame.iloc[idx]['image_filename']
        label = self.data_frame.iloc[idx]['days_left']
        
        # Load image
        img_path = os.path.join(self.image_dir, img_name)
        try:
            image = Image.open(img_path).convert('RGB')
        except Exception as e:
            raise RuntimeError(f"Error loading image {img_path}: {e}")
        
        # Apply transforms
        if self.transform:
            image = self.transform(image)
        
        if self.target_transform:
            label = self.target_transform(label)
        else:
            # Convert label to tensor if not already transformed
            label = torch.tensor(label, dtype=torch.float32)
        
        return image, label


def get_default_transforms(image_size: int = 224, is_training: bool = True):
    """
    Get default transforms for training and validation.
    
    Args:
        image_size: Target image size (default: 224)
        is_training: If True, returns training transforms with augmentation
    
    Returns:
        Compose transform object
    """
    if is_training:
        return transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    else:
        return transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])


def create_dataloaders(
    csv_file: str,
    image_dir: str,
    train_split: float = 0.8,
    batch_size: int = 32,
    num_workers: int = 4,
    image_size: int = 224,
    shuffle_train: bool = True,
    random_seed: int = 42
):
    """
    Create train and validation dataloaders from the dataset.
    Splits by banana_id to ensure all images of the same banana stay in the same split.
    
    Args:
        csv_file: Path to the CSV file (must contain 'banana_id' column)
        image_dir: Directory containing images
        train_split: Fraction of banana_ids to use for training (default: 0.8)
        batch_size: Batch size for DataLoader (default: 32)
        num_workers: Number of worker processes for data loading (default: 4)
        image_size: Target image size (default: 224)
        shuffle_train: Whether to shuffle training data (default: True)
        random_seed: Random seed for reproducibility (default: 42)
    
    Returns:
        Tuple of (train_loader, val_loader)
    """
    # Set random seed for reproducibility
    torch.manual_seed(random_seed)
    np.random.seed(random_seed)
    
    # Read the full dataset
    full_dataset = pd.read_csv(csv_file)
    
    # Split by banana_id to ensure all images of the same banana stay together
    unique_banana_ids = full_dataset['banana_id'].unique()
    
    # Shuffle banana_ids
    np.random.shuffle(unique_banana_ids)
    
    # Split banana_ids into train and validation
    train_size = int(train_split * len(unique_banana_ids))
    train_banana_ids = set(unique_banana_ids[:train_size])
    val_banana_ids = set(unique_banana_ids[train_size:])
    
    # Assign rows to train/val based on banana_id
    train_df = full_dataset[full_dataset['banana_id'].isin(train_banana_ids)].copy()
    val_df = full_dataset[full_dataset['banana_id'].isin(val_banana_ids)].copy()
    
    # Shuffle within each split
    train_df = train_df.sample(frac=1, random_state=random_seed).reset_index(drop=True)
    val_df = val_df.sample(frac=1, random_state=random_seed).reset_index(drop=True)
    
    # Save temporary CSV files for train/val splits
    train_csv = csv_file.replace('.csv', '_train.csv')
    val_csv = csv_file.replace('.csv', '_val.csv')
    train_df.to_csv(train_csv, index=False)
    val_df.to_csv(val_csv, index=False)
    
    # Create datasets
    train_dataset = BananaFreshnessDataset(
        csv_file=train_csv,
        image_dir=image_dir,
        transform=get_default_transforms(image_size, is_training=True)
    )
    
    val_dataset = BananaFreshnessDataset(
        csv_file=val_csv,
        image_dir=image_dir,
        transform=get_default_transforms(image_size, is_training=False)
    )
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=shuffle_train,
        num_workers=num_workers,
        pin_memory=True if torch.cuda.is_available() else False
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True if torch.cuda.is_available() else False
    )
    
    return train_loader, val_loader


# Example usage
if __name__ == "__main__":
    # Get the project root directory (parent of src)
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)
    
    # Example 1: Create a single dataset
    csv_file = os.path.join(project_root, "data", "banana_days_471_synced_with_id.csv")
    image_dir = os.path.join(project_root, "data", "banana_images_jpg")
    
    dataset = BananaFreshnessDataset(
        csv_file=csv_file,
        image_dir=image_dir,
        transform=get_default_transforms(image_size=224, is_training=False)
    )
    
    print(f"Dataset size: {len(dataset)}")
    print(f"Sample: {dataset[0]}")
    
    # Example 2: Create train/val dataloaders
    train_loader, val_loader = create_dataloaders(
        csv_file=csv_file,
        image_dir=image_dir,
        train_split=0.8,
        batch_size=16,
        num_workers=2
    )
    
    print(f"\nTrain batches: {len(train_loader)}")
    print(f"Val batches: {len(val_loader)}")
    
    # Example 3: Iterate through a batch
    for images, labels in train_loader:
        print(f"\nBatch shape: {images.shape}")
        print(f"Labels shape: {labels.shape}")
        print(f"Labels: {labels[:5]}")  # Show first 5 labels
        break

