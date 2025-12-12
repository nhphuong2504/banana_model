import torch
import torch.nn as nn
import torchvision.models as models
from torchvision.models import ResNet18_Weights
from typing import Optional


class BananaFreshnessModel(nn.Module):
    """
    ResNet18-based model for banana freshness regression.
    Predicts days_left (continuous value) from banana images.
    
    Args:
        pretrained: Whether to use pre-trained weights (default: True)
        freeze_backbone: Whether to freeze ResNet backbone (default: False)
        num_features: Number of features in the final layer (default: 512)
    """
    
    def __init__(
        self,
        pretrained: bool = True,
        freeze_backbone: bool = False,
        num_features: int = 512
    ):
        super(BananaFreshnessModel, self).__init__()
        
        # Load pre-trained ResNet18
        weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        self.backbone = models.resnet18(weights=weights)
        
        # Get the number of features from the last layer
        # ResNet18's fc layer has 1000 outputs (ImageNet classes)
        # We'll replace it with our regression head
        in_features = self.backbone.fc.in_features
        
        # Remove the original classification layer
        self.backbone.fc = nn.Identity()
        
        # Add regression head
        self.regressor = nn.Sequential(
            nn.Linear(in_features, num_features),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(num_features, num_features // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(num_features // 2, 1)  # Single output for regression
        )
        
        # Freeze backbone if requested
        if freeze_backbone:
            self.freeze_backbone()
    
    def forward(self, x):
        """
        Forward pass.
        
        Args:
            x: Input tensor of shape (batch_size, 3, height, width)
        
        Returns:
            Tensor of shape (batch_size, 1) - predicted days_left
        """
        # Extract features using ResNet backbone
        features = self.backbone(x)
        
        # Pass through regression head
        output = self.regressor(features)
        
        return output.squeeze(-1)  # Remove last dimension if batch_size > 1
    
    def freeze_backbone(self):
        """Freeze all parameters in the ResNet backbone."""
        for param in self.backbone.parameters():
            param.requires_grad = False
    
    def unfreeze_backbone(self):
        """Unfreeze all parameters in the ResNet backbone."""
        for param in self.backbone.parameters():
            param.requires_grad = True
    
    def freeze_layers(self, num_layers: int):
        """
        Freeze the first num_layers of the ResNet backbone.
        
        Args:
            num_layers: Number of layers to freeze (0-4 for ResNet18)
        """
        layers = [
            self.backbone.conv1,
            self.backbone.bn1,
            self.backbone.layer1,
            self.backbone.layer2,
            self.backbone.layer3,
            self.backbone.layer4
        ]
        
        for i in range(min(num_layers, len(layers))):
            for param in layers[i].parameters():
                param.requires_grad = False


def create_model(
    pretrained: bool = True,
    freeze_backbone: bool = False,
    device: Optional[torch.device] = None
) -> BananaFreshnessModel:
    """
    Create and initialize a BananaFreshnessModel.
    
    Args:
        pretrained: Whether to use pre-trained weights (default: True)
        freeze_backbone: Whether to freeze ResNet backbone (default: False)
        device: Device to move model to (default: None, uses CUDA if available)
    
    Returns:
        Initialized BananaFreshnessModel
    """
    model = BananaFreshnessModel(
        pretrained=pretrained,
        freeze_backbone=freeze_backbone
    )
    
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    model = model.to(device)
    
    return model


# Example usage
if __name__ == "__main__":
    # Create model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    model = create_model(pretrained=True, freeze_backbone=False, device=device)
    
    # Print model architecture
    print("\nModel Architecture:")
    print(model)
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nTotal parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    # Test forward pass
    print("\nTesting forward pass...")
    dummy_input = torch.randn(2, 3, 224, 224).to(device)  # Batch of 2 images
    output = model(dummy_input)
    print(f"Input shape: {dummy_input.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Sample predictions: {output}")
    
    # Test with frozen backbone
    print("\n" + "="*50)
    print("Testing with frozen backbone...")
    model_frozen = create_model(pretrained=True, freeze_backbone=True, device=device)
    trainable_params_frozen = sum(p.numel() for p in model_frozen.parameters() if p.requires_grad)
    print(f"Trainable parameters (frozen backbone): {trainable_params_frozen:,}")

