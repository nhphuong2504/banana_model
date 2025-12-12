import os
import argparse
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from tqdm import tqdm
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

from model import create_model
from dataset import BananaFreshnessDataset, get_default_transforms, create_dataloaders


def load_model(checkpoint_path, device):
    """Load model from checkpoint."""
    model = create_model(pretrained=False, freeze_backbone=False, device=device)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    print(f"Loaded model from epoch {checkpoint['epoch']} with loss {checkpoint['loss']:.4f}")
    return model, checkpoint


def evaluate_model(model, dataloader, device, dataset_name="Dataset"):
    """Evaluate model and return predictions and metrics."""
    model.eval()
    all_predictions = []
    all_labels = []
    all_filenames = []
    all_banana_ids = []
    
    batch_idx = 0
    with torch.no_grad():
        for images, labels in tqdm(dataloader, desc=f"Evaluating {dataset_name}"):
            images = images.to(device)
            labels = labels.to(device)
            
            outputs = model(images)
            
            batch_size = len(outputs)
            all_predictions.extend(outputs.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            
            # Get filenames and banana_ids from dataset
            start_idx = batch_idx * dataloader.batch_size
            end_idx = start_idx + batch_size
            batch_df = dataloader.dataset.data_frame.iloc[start_idx:end_idx]
            
            all_filenames.extend(batch_df['image_filename'].tolist())
            all_banana_ids.extend(batch_df['banana_id'].tolist())
            
            batch_idx += 1
    
    predictions = np.array(all_predictions)
    labels = np.array(all_labels)
    
    # Calculate metrics
    mse = mean_squared_error(labels, predictions)
    mae = mean_absolute_error(labels, predictions)
    rmse = np.sqrt(mse)
    r2 = r2_score(labels, predictions)
    
    # Calculate mean absolute percentage error
    mape = np.mean(np.abs((labels - predictions) / (labels + 1e-8))) * 100
    
    metrics = {
        'MSE': mse,
        'MAE': mae,
        'RMSE': rmse,
        'R²': r2,
        'MAPE': mape
    }
    
    results_df = pd.DataFrame({
        'image_filename': all_filenames,
        'banana_id': all_banana_ids,
        'actual': labels,
        'predicted': predictions,
        'error': predictions - labels,
        'abs_error': np.abs(predictions - labels)
    })
    
    return results_df, metrics


def plot_results(train_results, val_results, save_dir):
    """Create visualization plots."""
    os.makedirs(save_dir, exist_ok=True)
    
    # 1. Predictions vs Actual (Scatter Plot)
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    for ax, results, title in zip(axes, [train_results, val_results], ['Training Set', 'Validation Set']):
        ax.scatter(results['actual'], results['predicted'], alpha=0.5, s=20)
        min_val = min(results['actual'].min(), results['predicted'].min())
        max_val = max(results['actual'].max(), results['predicted'].max())
        ax.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='Perfect Prediction')
        ax.set_xlabel('Actual Days Left')
        ax.set_ylabel('Predicted Days Left')
        ax.set_title(f'{title}\nR² = {r2_score(results["actual"], results["predicted"]):.4f}')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'predictions_vs_actual.png'), dpi=150, bbox_inches='tight')
    plt.close()
    
    # 2. Error Distribution
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    for ax, results, title in zip(axes, [train_results, val_results], ['Training Set', 'Validation Set']):
        ax.hist(results['error'], bins=30, alpha=0.7, edgecolor='black')
        ax.axvline(x=0, color='r', linestyle='--', linewidth=2, label='Zero Error')
        ax.axvline(x=results['error'].mean(), color='g', linestyle='--', linewidth=2, 
                   label=f'Mean: {results["error"].mean():.3f}')
        ax.set_xlabel('Prediction Error (Predicted - Actual)')
        ax.set_ylabel('Frequency')
        ax.set_title(f'{title} - Error Distribution')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'error_distribution.png'), dpi=150, bbox_inches='tight')
    plt.close()
    
    # 3. Absolute Error by Actual Days Left
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    for ax, results, title in zip(axes, [train_results, val_results], ['Training Set', 'Validation Set']):
        # Group by actual days_left and calculate mean absolute error
        grouped = results.groupby('actual')['abs_error'].agg(['mean', 'std', 'count'])
        ax.errorbar(grouped.index, grouped['mean'], yerr=grouped['std'], 
                   fmt='o-', capsize=5, capthick=2, alpha=0.7)
        ax.set_xlabel('Actual Days Left')
        ax.set_ylabel('Mean Absolute Error')
        ax.set_title(f'{title} - Error by Days Left')
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'error_by_days_left.png'), dpi=150, bbox_inches='tight')
    plt.close()
    
    # 4. Per-Banana Analysis (Validation only)
    if len(val_results) > 0:
        banana_stats = val_results.groupby('banana_id').agg({
            'actual': ['mean', 'std'],
            'predicted': ['mean', 'std'],
            'abs_error': 'mean'
        }).round(3)
        
        fig, ax = plt.subplots(figsize=(12, 6))
        banana_ids = banana_stats.index
        x = np.arange(len(banana_ids))
        width = 0.35
        
        ax.bar(x - width/2, banana_stats[('actual', 'mean')], width, 
               label='Actual Mean', alpha=0.7)
        ax.bar(x + width/2, banana_stats[('predicted', 'mean')], width, 
               label='Predicted Mean', alpha=0.7)
        ax.set_xlabel('Banana ID')
        ax.set_ylabel('Days Left')
        ax.set_title('Per-Banana Analysis (Validation Set)')
        ax.set_xticks(x)
        ax.set_xticklabels(banana_ids, rotation=45, ha='right')
        ax.legend()
        ax.grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, 'per_banana_analysis.png'), dpi=150, bbox_inches='tight')
        plt.close()
    
    print(f"\nPlots saved to {save_dir}/")


def print_metrics(metrics, dataset_name):
    """Print formatted metrics."""
    print(f"\n{'='*60}")
    print(f"{dataset_name} Metrics:")
    print(f"{'='*60}")
    print(f"MSE (Mean Squared Error):     {metrics['MSE']:.4f}")
    print(f"MAE (Mean Absolute Error):     {metrics['MAE']:.4f}")
    print(f"RMSE (Root Mean Squared Error): {metrics['RMSE']:.4f}")
    print(f"R² (Coefficient of Determination): {metrics['R²']:.4f}")
    print(f"MAPE (Mean Absolute % Error):  {metrics['MAPE']:.2f}%")
    print(f"{'='*60}")


def print_detailed_analysis(train_results, val_results):
    """Print detailed analysis."""
    print("\n" + "="*60)
    print("DETAILED ANALYSIS")
    print("="*60)
    
    # Overall statistics
    print("\n1. Overall Statistics:")
    print(f"   Training samples: {len(train_results)}")
    print(f"   Validation samples: {len(val_results)}")
    print(f"   Actual days_left range: {train_results['actual'].min():.1f} - {train_results['actual'].max():.1f}")
    
    # Error statistics
    print("\n2. Error Statistics (Validation):")
    print(f"   Mean error: {val_results['error'].mean():.3f}")
    print(f"   Std error: {val_results['error'].std():.3f}")
    print(f"   Median abs error: {val_results['abs_error'].median():.3f}")
    print(f"   95th percentile abs error: {val_results['abs_error'].quantile(0.95):.3f}")
    
    # Best and worst predictions
    print("\n3. Best Predictions (Validation - Top 5):")
    best = val_results.nsmallest(5, 'abs_error')
    for idx, row in best.iterrows():
        print(f"   {row['image_filename']}: Actual={row['actual']:.1f}, "
              f"Predicted={row['predicted']:.2f}, Error={row['error']:.2f}")
    
    print("\n4. Worst Predictions (Validation - Top 5):")
    worst = val_results.nlargest(5, 'abs_error')
    for idx, row in worst.iterrows():
        print(f"   {row['image_filename']}: Actual={row['actual']:.1f}, "
              f"Predicted={row['predicted']:.2f}, Error={row['error']:.2f}")
    
    # Per-banana statistics
    print("\n5. Per-Banana Statistics (Validation):")
    banana_stats = val_results.groupby('banana_id').agg({
        'abs_error': ['mean', 'std', 'count']
    }).round(3)
    banana_stats.columns = ['Mean_Error', 'Std_Error', 'Count']
    print(banana_stats.head(10))
    
    # Error by days_left range
    print("\n6. Error by Days Left Range (Validation):")
    val_results['days_range'] = pd.cut(val_results['actual'], 
                                       bins=[0, 2, 4, 6, 8, 10], 
                                       labels=['1-2', '3-4', '5-6', '7-8', '8+'])
    range_stats = val_results.groupby('days_range')['abs_error'].agg(['mean', 'std', 'count']).round(3)
    print(range_stats)


def evaluate(
    checkpoint_path: str,
    csv_file: str,
    image_dir: str,
    batch_size: int = 32,
    num_workers: int = 4,
    image_size: int = 224,
    train_split: float = 0.8,
    random_seed: int = 42,
    save_dir: str = "evaluation_results"
):
    """Main evaluation function."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load model
    print(f"\nLoading model from {checkpoint_path}...")
    model, checkpoint = load_model(checkpoint_path, device)
    
    # Create dataloaders (using same split as training)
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
    
    # Evaluate on both sets
    print("\nEvaluating model...")
    train_results, train_metrics = evaluate_model(model, train_loader, device, "Training")
    val_results, val_metrics = evaluate_model(model, val_loader, device, "Validation")
    
    # Print metrics
    print_metrics(train_metrics, "TRAINING SET")
    print_metrics(val_metrics, "VALIDATION SET")
    
    # Detailed analysis
    print_detailed_analysis(train_results, val_results)
    
    # Create visualizations
    print("\nGenerating visualizations...")
    plot_results(train_results, val_results, save_dir)
    
    # Save results to CSV
    os.makedirs(save_dir, exist_ok=True)
    train_results.to_csv(os.path.join(save_dir, 'train_predictions.csv'), index=False)
    val_results.to_csv(os.path.join(save_dir, 'val_predictions.csv'), index=False)
    
    # Save metrics summary
    metrics_summary = pd.DataFrame({
        'Dataset': ['Training', 'Validation'],
        'MSE': [train_metrics['MSE'], val_metrics['MSE']],
        'MAE': [train_metrics['MAE'], val_metrics['MAE']],
        'RMSE': [train_metrics['RMSE'], val_metrics['RMSE']],
        'R²': [train_metrics['R²'], val_metrics['R²']],
        'MAPE': [train_metrics['MAPE'], val_metrics['MAPE']]
    })
    metrics_summary.to_csv(os.path.join(save_dir, 'metrics_summary.csv'), index=False)
    
    print(f"\n✓ Results saved to {save_dir}/")
    print(f"  - train_predictions.csv")
    print(f"  - val_predictions.csv")
    print(f"  - metrics_summary.csv")
    print(f"  - *.png (visualization plots)")


def main():
    parser = argparse.ArgumentParser(description='Evaluate banana freshness model')
    
    parser.add_argument('--checkpoint', type=str, default='models/best_model.pth',
                       help='Path to model checkpoint')
    parser.add_argument('--csv_file', type=str,
                       default='../data/banana_days_471_synced_with_id.csv',
                       help='Path to CSV file')
    parser.add_argument('--image_dir', type=str,
                       default='../data/banana_images_jpg',
                       help='Directory containing images')
    parser.add_argument('--batch_size', type=int, default=32,
                       help='Batch size')
    parser.add_argument('--num_workers', type=int, default=4,
                       help='Number of data loading workers')
    parser.add_argument('--image_size', type=int, default=224,
                       help='Image size')
    parser.add_argument('--train_split', type=float, default=0.8,
                       help='Train/val split ratio (must match training)')
    parser.add_argument('--random_seed', type=int, default=42,
                       help='Random seed (must match training)')
    parser.add_argument('--save_dir', type=str, default='evaluation_results',
                       help='Directory to save evaluation results')
    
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
    
    evaluate(
        checkpoint_path=checkpoint_path,
        csv_file=csv_file,
        image_dir=image_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        image_size=args.image_size,
        train_split=args.train_split,
        random_seed=args.random_seed,
        save_dir=args.save_dir
    )


if __name__ == "__main__":
    main()

