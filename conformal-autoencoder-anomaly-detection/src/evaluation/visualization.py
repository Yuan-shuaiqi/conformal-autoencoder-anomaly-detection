import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
from matplotlib.colors import LinearSegmentedColormap
from typing import Dict, Optional, Tuple, List
import matplotlib.patches as mpatches


class PlotGenerator:
    """Generate various plots for anomaly detection analysis."""

    def __init__(self):
        """Initialize plot generator with publication-quality settings."""
        self._setup_plot_style()

    def _setup_plot_style(self):
        """Set up publication-quality plot style."""
        plt.rcParams['font.family'] = 'serif'
        plt.rcParams['font.serif'] = ['Times New Roman', 'DejaVu Serif', 'Times', 'Computer Modern Roman']
        plt.rcParams['font.size'] = 11
        plt.rcParams['axes.linewidth'] = 0.8
        plt.rcParams['xtick.major.width'] = 0.8
        plt.rcParams['ytick.major.width'] = 0.8
        plt.rcParams['axes.grid'] = False
        plt.rcParams['text.usetex'] = False

    def plot_confusion_matrix(
            self,
            y_true: np.ndarray,
            y_pred: np.ndarray,
            save_path: str = 'confusion_matrix.pdf',
            min_display_percent: float = 0.03
    ) -> Dict[str, float]:

        # Compute confusion matrix and metrics
        cm = confusion_matrix(y_true, y_pred)
        tn, fp, fn, tp = cm.ravel()
        total = np.sum(cm)

        # Calculate percentages and metrics
        percentages = cm / total * 100
        accuracy = (tp + tn) / (tp + tn + fp + fn)
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0

        # Create a professional colormap
        colors = ["#ffffff", "#4a6fe3"]  # White to blue
        cmap = LinearSegmentedColormap.from_list("publication_cmap", colors, N=100)

        # Create figure
        fig, ax = plt.subplots(figsize=(4, 3.5), dpi=300)

        # Create heatmap
        sns.heatmap(cm, annot=True, fmt='d', cmap=cmap,
                    xticklabels=['Normal', 'Anomaly'],
                    yticklabels=['Normal', 'Anomaly'],
                    cbar=False, ax=ax, annot_kws={"size": 12, "weight": "bold"})

        # Add percentage annotations
        for i in range(2):
            for j in range(2):
                pct_value = percentages[i, j]
                if 0 < pct_value < 0.1:
                    pct_display = f'({min_display_percent:.2f}%)'
                else:
                    pct_display = f'({pct_value:.1f}%)'

                text_color = 'white' if cm[i, j] > cm.max() / 2 else 'black'
                ax.text(j + 0.5, i + 0.7, pct_display,
                        ha='center', va='center', color=text_color,
                        fontsize=10)

        # Add labels
        plt.xlabel('Predicted Label', fontsize=12, fontweight='bold', labelpad=10)
        plt.ylabel('True Label', fontsize=12, fontweight='bold', labelpad=10)
        plt.title('Confusion Matrix', fontsize=14, fontweight='bold', pad=10)

        # Clean up the plot
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_color('black')
            spine.set_linewidth(0.5)

        plt.tight_layout()

        # Save in both PDF and PNG formats
        plt.savefig(save_path, bbox_inches='tight', dpi=600)
        plt.savefig(save_path.replace('.pdf', '.png'), bbox_inches='tight', dpi=600)

        plt.show()

        # Return metrics
        return {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'specificity': specificity,
            'false_alarm_rate': fpr
        }

    def plot_far_comparison(
            self,
            methods_data: Dict[str, List[float]],
            save_path: str = 'far_comparison.png'
    ) -> None:

        # Create figure
        fig, ax = plt.subplots(figsize=(14, 8))

        # Prepare data
        methods = list(methods_data.keys())
        far_values = list(methods_data.values())

        # Define colors
        colors = ['#e74c3c' if far > 0.05 else '#2ecc71' for far in far_values]

        # Create bar plot
        bars = ax.bar(range(len(methods)), far_values, color=colors,
                      edgecolor='black', linewidth=1.5, alpha=0.8)

        # Add horizontal line for guarantee level
        ax.axhline(y=0.05, color='#3498db', linestyle='--', linewidth=2,
                   label='FAR Guarantee Level (α=0.05)')

        # Customize plot
        ax.set_xlabel('Methods', fontsize=14, fontweight='bold')
        ax.set_ylabel('False Alarm Rate (FAR)', fontsize=14, fontweight='bold')
        ax.set_title('False Alarm Rates Comparison', fontsize=16, fontweight='bold')
        ax.grid(axis='y', linestyle='--', alpha=0.3)

        # Set x-ticks
        ax.set_xticks(range(len(methods)))
        ax.set_xticklabels(methods, fontsize=11, rotation=45, ha='right')

        # Add values on bars
        for bar, value in zip(bars, far_values):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2., height + 0.002,
                    f'{value:.4f}', ha='center', va='bottom', fontsize=10, fontweight='bold')

        # Add legend
        ax.legend(loc='upper right', fontsize=12)

        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()

    def plot_performance_comparison(
            self,
            data: Dict[str, Dict[str, Tuple[float, float]]],
            save_path: str = 'performance_comparison.png'
    ) -> None:

        # Prepare data
        models = list(data.keys())
        metrics = ['Precision', 'Recall', 'F1-Score', 'AUROC']

        # Create figure with subplots
        fig, axs = plt.subplots(2, 2, figsize=(16, 12))
        axs = axs.flatten()

        # Define colors
        original_color = "#2E86AB"
        conformal_color = "#A8DADC"

        for idx, metric in enumerate(metrics):
            ax = axs[idx]

            # Prepare positions
            x_pos = np.arange(len(models) // 2)
            bar_width = 0.35

            # Extract values
            original_values = []
            conformal_values = []
            original_errors = []
            conformal_errors = []

            for i in range(0, len(models), 2):
                if i + 1 < len(models):
                    orig_mean, orig_std = data[models[i]][metric.lower()]
                    conf_mean, conf_std = data[models[i + 1]][metric.lower()]

                    original_values.append(orig_mean)
                    original_errors.append(orig_std)
                    conformal_values.append(conf_mean)
                    conformal_errors.append(conf_std)

            # Plot bars
            ax.bar(x_pos - bar_width / 2, original_values, bar_width,
                   yerr=original_errors, capsize=5,
                   color=original_color, alpha=0.8,
                   edgecolor='black', linewidth=1, label='Original')

            ax.bar(x_pos + bar_width / 2, conformal_values, bar_width,
                   yerr=conformal_errors, capsize=5,
                   color=conformal_color, alpha=0.8,
                   edgecolor='black', linewidth=1, label='Conformal')

            # Customize subplot
            ax.set_xlabel('Models', fontsize=12, fontweight='bold')
            ax.set_ylabel(f'{metric} Value', fontsize=12, fontweight='bold')
            ax.set_title(metric, fontsize=14, fontweight='bold')
            ax.set_xticks(x_pos)
            ax.set_xticklabels([models[i] for i in range(0, len(models), 2)],
                               rotation=45, ha='right', fontsize=10)
            ax.grid(True, axis='y', linestyle='--', alpha=0.3)
            ax.legend(fontsize=10)

        # Add main title
        fig.suptitle('Impact of Conformal Prediction on Model Performance',
                     fontsize=18, fontweight='bold', y=0.98)

        plt.tight_layout(rect=[0, 0.02, 1.0, 0.96])
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()