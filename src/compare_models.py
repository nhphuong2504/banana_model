import os
import argparse
import glob
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from tqdm import tqdm
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

from model import create_model
from dataset import create_dataloaders


def load_model(checkpoint_path, device):
    """Load model from checkpoint."""
    model = create_model(pretrained=False, freeze_backbone=False, device=device)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    epoch = checkpoint.get('epoch', 'unknown')
    loss = checkpoint.get('loss', 'unknown')
    return model, epoch, loss


def evaluate_model(model, dataloader, device, model_name="Model"):
    """Evaluate model and return predictions and metrics."""
    model.eval()
    all_predictions = []
    all_labels = []
    
    with torch.no_grad():
        for images, labels in tqdm(dataloader, desc=f"Evaluating {model_name}"):
            images = images.to(device)
            labels = labels.to(device)
            
            outputs = model(images)
            
            all_predictions.extend(outputs.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    predictions = np.array(all_predictions)
    labels = np.array(all_labels)
    
    # Calculate metrics
    mse = mean_squared_error(labels, predictions)
    mae = mean_absolute_error(labels, predictions)
    rmse = np.sqrt(mse)
    r2 = r2_score(labels, predictions)
    
    # Calculate mean absolute percentage error
    mape = np.mean(np.abs((labels - predictions) / (labels + 1e-8))) * 100
    
    # Calculate error statistics
    errors = predictions - labels
    mean_error = np.mean(errors)
    std_error = np.std(errors)
    median_abs_error = np.median(np.abs(errors))
    p95_abs_error = np.percentile(np.abs(errors), 95)
    
    metrics = {
        'MSE': mse,
        'MAE': mae,
        'RMSE': rmse,
        'R²': r2,
        'MAPE': mape,
        'Mean Error': mean_error,
        'Std Error': std_error,
        'Median Abs Error': median_abs_error,
        '95th Percentile Abs Error': p95_abs_error
    }
    
    return predictions, labels, metrics


def compare_models(
    original_checkpoint: str,
    finetuned_checkpoints: list,
    csv_file: str,
    image_dir: str,
    batch_size: int = 32,
    num_workers: int = 4,
    image_size: int = 224,
    train_split: float = 0.8,
    random_seed: int = 42,
    save_dir: str = "model_comparison"
):
    """Compare original model with fine-tuned models."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Create dataloaders (validation set only for comparison)
    print("\nCreating dataloaders...")
    _, val_loader = create_dataloaders(
        csv_file=csv_file,
        image_dir=image_dir,
        train_split=train_split,
        batch_size=batch_size,
        num_workers=num_workers,
        image_size=image_size,
        random_seed=random_seed
    )
    
    print(f"Validation batches: {len(val_loader)}")
    
    # Load and evaluate original model
    print(f"\n{'='*80}")
    print("Loading and evaluating ORIGINAL model...")
    print(f"{'='*80}")
    original_model, orig_epoch, orig_loss = load_model(original_checkpoint, device)
    orig_predictions, orig_labels, orig_metrics = evaluate_model(
        original_model, val_loader, device, "Original Model"
    )
    
    # Load and evaluate fine-tuned models
    finetuned_results = []
    for i, checkpoint_path in enumerate(finetuned_checkpoints):
        print(f"\n{'='*80}")
        print(f"Loading and evaluating FINE-TUNED MODEL {i+1}...")
        print(f"{'='*80}")
        finetuned_model, ft_epoch, ft_loss = load_model(checkpoint_path, device)
        ft_predictions, ft_labels, ft_metrics = evaluate_model(
            finetuned_model, val_loader, device, f"Fine-tuned Model {i+1}"
        )
        
        finetuned_results.append({
            'checkpoint': checkpoint_path,
            'epoch': ft_epoch,
            'loss': ft_loss,
            'predictions': ft_predictions,
            'labels': ft_labels,
            'metrics': ft_metrics,
            'name': f"Fine-tuned {i+1}"
        })
    
    # Print comparison table
    print("\n" + "="*80)
    print("MODEL COMPARISON - VALIDATION SET METRICS")
    print("="*80)
    
    # Create comparison DataFrame
    comparison_data = []
    
    # Original model
    orig_row = {'Model': 'Original (Best)'}
    orig_row.update(orig_metrics)
    comparison_data.append(orig_row)
    
    # Fine-tuned models
    for i, result in enumerate(finetuned_results):
        ft_row = {'Model': result['name']}
        ft_row.update(result['metrics'])
        comparison_data.append(ft_row)
    
    comparison_df = pd.DataFrame(comparison_data)
    print("\n" + comparison_df.to_string(index=False))
    
    # Calculate improvements
    print("\n" + "="*80)
    print("IMPROVEMENT ANALYSIS")
    print("="*80)
    
    for i, result in enumerate(finetuned_results):
        print(f"\n{result['name']} vs Original:")
        print("-" * 60)
        for metric in ['MSE', 'MAE', 'RMSE', 'MAPE']:
            orig_val = orig_metrics[metric]
            ft_val = result['metrics'][metric]
            improvement = ((orig_val - ft_val) / orig_val) * 100
            direction = "✓ Improved" if improvement > 0 else "✗ Worse"
            print(f"  {metric:20s}: {orig_val:.4f} → {ft_val:.4f} "
                  f"({improvement:+.2f}%) {direction}")
        
        # R² improvement (higher is better)
        orig_r2 = orig_metrics['R²']
        ft_r2 = result['metrics']['R²']
        r2_improvement = ((ft_r2 - orig_r2) / abs(orig_r2)) * 100 if orig_r2 != 0 else 0
        direction = "✓ Improved" if r2_improvement > 0 else "✗ Worse"
        print(f"  {'R²':20s}: {orig_r2:.4f} → {ft_r2:.4f} "
              f"({r2_improvement:+.2f}%) {direction}")
    
    # Create visualizations
    print("\nGenerating comparison visualizations...")
    os.makedirs(save_dir, exist_ok=True)
    
    # 1. Side-by-side predictions vs actual
    n_models = len(finetuned_results) + 1
    fig, axes = plt.subplots(1, n_models, figsize=(6*n_models, 6))
    if n_models == 1:
        axes = [axes]
    
    # Original model
    ax = axes[0]
    ax.scatter(orig_labels, orig_predictions, alpha=0.5, s=20)
    min_val = min(orig_labels.min(), orig_predictions.min())
    max_val = max(orig_labels.max(), orig_predictions.max())
    ax.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='Perfect')
    ax.set_xlabel('Actual Days Left')
    ax.set_ylabel('Predicted Days Left')
    ax.set_title(f'Original Model\nR² = {orig_metrics["R²"]:.4f}, MAE = {orig_metrics["MAE"]:.4f}')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Fine-tuned models
    for i, result in enumerate(finetuned_results):
        ax = axes[i + 1]
        ax.scatter(result['labels'], result['predictions'], alpha=0.5, s=20)
        min_val = min(result['labels'].min(), result['predictions'].min())
        max_val = max(result['labels'].max(), result['predictions'].max())
        ax.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='Perfect')
        ax.set_xlabel('Actual Days Left')
        ax.set_ylabel('Predicted Days Left')
        ax.set_title(f'{result["name"]}\nR² = {result["metrics"]["R²"]:.4f}, '
                    f'MAE = {result["metrics"]["MAE"]:.4f}')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'predictions_comparison.png'), dpi=150, bbox_inches='tight')
    plt.close()
    
    # 2. Metrics comparison bar chart
    metrics_to_plot = ['MAE', 'RMSE', 'MAPE']
    fig, axes = plt.subplots(1, len(metrics_to_plot), figsize=(6*len(metrics_to_plot), 6))
    if len(metrics_to_plot) == 1:
        axes = [axes]
    
    model_names = ['Original'] + [r['name'] for r in finetuned_results]
    
    for idx, metric in enumerate(metrics_to_plot):
        ax = axes[idx]
        values = [orig_metrics[metric]] + [r['metrics'][metric] for r in finetuned_results]
        colors = ['blue'] + ['green' if r['metrics'][metric] < orig_metrics[metric] else 'red' 
                             for r in finetuned_results]
        bars = ax.bar(model_names, values, color=colors, alpha=0.7, edgecolor='black')
        ax.set_ylabel(metric)
        ax.set_title(f'{metric} Comparison')
        ax.grid(True, alpha=0.3, axis='y')
        
        # Add value labels on bars
        for bar, val in zip(bars, values):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{val:.4f}', ha='center', va='bottom', fontsize=9)
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'metrics_comparison.png'), dpi=150, bbox_inches='tight')
    plt.close()
    
    # 3. Error distribution comparison
    fig, axes = plt.subplots(1, n_models, figsize=(6*n_models, 6))
    if n_models == 1:
        axes = [axes]
    
    # Original
    ax = axes[0]
    orig_errors = orig_predictions - orig_labels
    ax.hist(orig_errors, bins=30, alpha=0.7, edgecolor='black', label='Original')
    ax.axvline(x=0, color='r', linestyle='--', linewidth=2)
    ax.axvline(x=orig_errors.mean(), color='g', linestyle='--', linewidth=2,
               label=f'Mean: {orig_errors.mean():.3f}')
    ax.set_xlabel('Prediction Error')
    ax.set_ylabel('Frequency')
    ax.set_title('Original Model - Error Distribution')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Fine-tuned
    for i, result in enumerate(finetuned_results):
        ax = axes[i + 1]
        ft_errors = result['predictions'] - result['labels']
        ax.hist(ft_errors, bins=30, alpha=0.7, edgecolor='black', label=result['name'])
        ax.axvline(x=0, color='r', linestyle='--', linewidth=2)
        ax.axvline(x=ft_errors.mean(), color='g', linestyle='--', linewidth=2,
                   label=f'Mean: {ft_errors.mean():.3f}')
        ax.set_xlabel('Prediction Error')
        ax.set_ylabel('Frequency')
        ax.set_title(f'{result["name"]} - Error Distribution')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'error_distribution_comparison.png'), dpi=150, bbox_inches='tight')
    plt.close()
    
    # 4. R² comparison
    fig, ax = plt.subplots(figsize=(8, 6))
    r2_values = [orig_metrics['R²']] + [r['metrics']['R²'] for r in finetuned_results]
    colors = ['blue'] + ['green' if r['metrics']['R²'] > orig_metrics['R²'] else 'red' 
                        for r in finetuned_results]
    bars = ax.bar(model_names, r2_values, color=colors, alpha=0.7, edgecolor='black')
    ax.set_ylabel('R² Score')
    ax.set_title('R² Comparison (Higher is Better)')
    ax.grid(True, alpha=0.3, axis='y')
    ax.set_ylim([min(r2_values) - 0.1, max(r2_values) + 0.1])
    
    for bar, val in zip(bars, r2_values):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
               f'{val:.4f}', ha='center', va='bottom', fontsize=10)
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'r2_comparison.png'), dpi=150, bbox_inches='tight')
    plt.close()
    
    # Save comparison table
    comparison_df.to_csv(os.path.join(save_dir, 'comparison_table.csv'), index=False)
    
    # Save detailed predictions
    results_dict = {
        'actual': orig_labels,
        'original_predicted': orig_predictions,
        'original_error': orig_predictions - orig_labels
    }
    for i, result in enumerate(finetuned_results):
        results_dict[f'{result["name"]}_predicted'] = result['predictions']
        results_dict[f'{result["name"]}_error'] = result['predictions'] - result['labels']
    
    results_df = pd.DataFrame(results_dict)
    results_df.to_csv(os.path.join(save_dir, 'detailed_predictions.csv'), index=False)
    
    print(f"\n✓ Comparison results saved to {save_dir}/")
    print(f"  - comparison_table.csv")
    print(f"  - detailed_predictions.csv")
    print(f"  - *.png (visualization plots)")
    
    # Find best model
    print("\n" + "="*80)
    print("BEST MODEL SUMMARY")
    print("="*80)
    
    all_models = [('Original', orig_metrics)] + [(r['name'], r['metrics']) for r in finetuned_results]
    best_mae = min(all_models, key=lambda x: x[1]['MAE'])
    best_rmse = min(all_models, key=lambda x: x[1]['RMSE'])
    best_r2 = max(all_models, key=lambda x: x[1]['R²'])
    
    print(f"\nBest MAE:  {best_mae[0]} (MAE = {best_mae[1]['MAE']:.4f})")
    print(f"Best RMSE: {best_rmse[0]} (RMSE = {best_rmse[1]['RMSE']:.4f})")
    print(f"Best R²:   {best_r2[0]} (R² = {best_r2[1]['R²']:.4f})")


def main():
    parser = argparse.ArgumentParser(description='Compare original and fine-tuned models')
    
    parser.add_argument('--original', type=str, default='models/best_model.pth',
                       help='Path to original best model checkpoint')
    parser.add_argument('--finetuned', type=str, nargs='+', default=None,
                       help='Path(s) to fine-tuned model checkpoint(s). If not provided, will search for finetuned_*.pth in models directory')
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
                       help='Train/val split ratio')
    parser.add_argument('--random_seed', type=int, default=42,
                       help='Random seed')
    parser.add_argument('--save_dir', type=str, default='model_comparison',
                       help='Directory to save comparison results')
    
    args = parser.parse_args()
    
    # Convert relative paths to absolute paths
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)
    
    original_checkpoint = args.original
    csv_file = args.csv_file
    image_dir = args.image_dir
    
    if not os.path.isabs(original_checkpoint):
        original_checkpoint = os.path.join(project_root, original_checkpoint)
    
    # Auto-detect fine-tuned models if not provided
    if args.finetuned is None or len(args.finetuned) == 0:
        models_dir = os.path.join(project_root, 'models')
        if os.path.exists(models_dir):
            finetuned_checkpoints = glob.glob(os.path.join(models_dir, 'finetuned_*.pth'))
            if len(finetuned_checkpoints) == 0:
                print("Warning: No fine-tuned models found. Looking for files matching 'finetuned_*.pth' in models directory.")
                print("Please run fine-tuning first or specify --finetuned argument.")
                return
            finetuned_checkpoints.sort()  # Sort for consistent ordering
            print(f"Auto-detected {len(finetuned_checkpoints)} fine-tuned model(s):")
            for cp in finetuned_checkpoints:
                print(f"  - {os.path.basename(cp)}")
        else:
            print("Error: Models directory not found. Please specify --finetuned argument.")
            return
    else:
        finetuned_checkpoints = args.finetuned
        finetuned_checkpoints = [os.path.join(project_root, cp) if not os.path.isabs(cp) 
                                else cp for cp in finetuned_checkpoints]
    if not os.path.isabs(csv_file):
        csv_file = os.path.join(project_root, csv_file.lstrip('../'))
    if not os.path.isabs(image_dir):
        image_dir = os.path.join(project_root, image_dir.lstrip('../'))
    
    compare_models(
        original_checkpoint=original_checkpoint,
        finetuned_checkpoints=finetuned_checkpoints,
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

