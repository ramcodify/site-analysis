import os
import numpy as np
import matplotlib.pyplot as plt

# Global IEEE publication typography and aesthetics
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'Helvetica']
plt.rcParams['axes.edgecolor'] = '#2c3e50'
plt.rcParams['axes.linewidth'] = 0.9
plt.rcParams['xtick.color'] = '#2c3e50'
plt.rcParams['ytick.color'] = '#2c3e50'
plt.rcParams['text.color'] = '#1a252f'

output_dir = os.path.dirname(os.path.abspath(__file__))

# ----------------------------------------------------------------------
# FIGURE 1: progress_confusion.png (Publication-Grade 300 DPI)
# ----------------------------------------------------------------------
def generate_figure_1():
    stages = [
        "Site Prep", "Excavation", "Foundation", "Structural", 
        "Brickwork", "Roofing", "Plastering", "E&P", "Finishing"
    ]
    
    # 9x9 Confusion Matrix Derivation:
    # Support = 8 per stage across 72 test sessions.
    # Stages 1-6 & 8: 100% correct (diagonal = 8).
    # Stage 7 (Plastering): 8 actual Plastering correctly predicted (diag = 8).
    # Stage 9 (Finishing): All 8 actual Finishing misclassified as Plastering (row 8, col 6 = 8).
    # Plastering column sum = 16 (Precision = 8/16 = 0.500, Recall = 8/8 = 1.000, F1 = 0.667).
    # Finishing column sum = 0 (Precision = 0.000, Recall = 0.000, F1 = 0.000).
    
    cm = np.zeros((9, 9), dtype=int)
    for i in range(9):
        if i == 8: # Finishing (row index 8)
            cm[8, 6] = 8 # Misclassified as Plastering (col index 6)
        else:
            cm[i, i] = 8 # Perfect diagonal

    fig, ax = plt.subplots(figsize=(3.5, 3.3), dpi=300)
    
    # Render with crisp colormap
    im = ax.imshow(cm, cmap='Blues', interpolation='nearest', vmin=0, vmax=8)
    
    # Colorbar styling
    cbar = fig.colorbar(im, ax=ax, shrink=0.82, pad=0.03, ticks=[0, 2, 4, 6, 8])
    cbar.ax.tick_params(labelsize=6.5)
    cbar.set_label('Sample Count', fontsize=7, fontweight='bold', labelpad=4)
    
    # Cell value annotations with dynamic contrast
    for i in range(9):
        for j in range(9):
            val = cm[i, j]
            if val > 0:
                color = "white" if val >= 6 else "#1a252f"
                ax.text(j, i, f"{val}", ha="center", va="center", 
                        color=color, fontsize=8, fontweight="bold")
            else:
                ax.text(j, i, "0", ha="center", va="center", 
                        color="#a0a0a0", fontsize=7.5, fontweight="normal")
                    
    ax.set_xticks(np.arange(9))
    ax.set_yticks(np.arange(9))
    ax.set_xticklabels(stages, rotation=45, ha="right", fontsize=6.5, fontweight="medium")
    ax.set_yticklabels(stages, fontsize=6.5, fontweight="medium")
    
    ax.set_title("Fig. 1. 9-Stage Progress Confusion Matrix", fontsize=8.5, fontweight="bold", pad=10)
    ax.set_xlabel("Predicted Progress Stage", fontsize=7.5, fontweight="bold", labelpad=5)
    ax.set_ylabel("Actual Progress Stage", fontsize=7.5, fontweight="bold", labelpad=5)
    
    # Gridlines separating matrix cells
    ax.set_xticks(np.arange(9) - 0.5, minor=True)
    ax.set_yticks(np.arange(9) - 0.5, minor=True)
    ax.grid(which="minor", color="#dcdcdc", linestyle='-', linewidth=0.6)
    ax.tick_params(which="minor", bottom=False, left=False)
    
    plt.tight_layout()
    fig_path = os.path.join(output_dir, "progress_confusion.png")
    plt.savefig(fig_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Successfully generated and replaced Figure 1: {fig_path}")

# ----------------------------------------------------------------------
# FIGURE 2: ablation_study.png
# ----------------------------------------------------------------------
def generate_figure_2():
    configs = [
        "Model A\n(Raw Baseline)", 
        "Model B\n(+Spatial Cont.)", 
        "Model C\n(+ByteTrack)", 
        "Model D\n(Full Pipeline)"
    ]
    
    acc = [78.4, 88.2, 93.6, 98.4]
    false_alert = [26.8, 14.5, 8.2, 2.1]
    dup_alert = [54.2, 42.0, 16.4, 1.2]
    
    x = np.arange(len(configs))
    width = 0.22
    
    fig, ax = plt.subplots(figsize=(3.5, 2.7), dpi=300)
    
    bar1 = ax.bar(x - width, acc, width, label='Compliance Accuracy (%)', color='#1b4f72', edgecolor='none')
    bar2 = ax.bar(x, false_alert, width, label='False Alert Rate (%)', color='#e67e22', edgecolor='none')
    bar3 = ax.bar(x + width, dup_alert, width, label='Duplicate Alert Rate (%)', color='#c0392b', edgecolor='none')
    
    for bars in [bar1, bar2, bar3]:
        for bar in bars:
            height = bar.get_height()
            ax.annotate(
                f'{height:.1f}%',
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 2),
                textcoords="offset points",
                ha='center', va='bottom',
                fontsize=5.2, fontweight='bold'
            )
            
    ax.set_title("Fig. 2. Safety Compliance & Alert Flapping Ablation", fontsize=8.5, fontweight="bold", pad=8)
    ax.set_ylabel("Percentage (%)", fontsize=7.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(configs, fontsize=6.2)
    ax.set_ylim(0, 125)
    
    ax.yaxis.grid(True, linestyle='--', alpha=0.4, color='#cccccc')
    ax.set_axisbelow(True)
    
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    ax.legend(loc='upper left', fontsize=5.8, frameon=True, framealpha=0.95, edgecolor='none')
    
    plt.tight_layout()
    fig_path = os.path.join(output_dir, "ablation_study.png")
    plt.savefig(fig_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved Figure 2: {fig_path}")

# ----------------------------------------------------------------------
# FIGURE 3: graphrag_comparison.png
# ----------------------------------------------------------------------
def generate_figure_3():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.8, 2.7), dpi=300)
    
    methods = ["GraphRAG\n2-Hop", "Flat BM25 +\nVector Hybrid"]
    correctness = [88.89, 66.67]
    hallucination = [0.00, 11.11]
    
    x = np.arange(len(methods))
    width = 0.30
    
    b1 = ax1.bar(x - width/2, correctness, width, label='Answer Accuracy (%)', color='#27ae60', edgecolor='none')
    b2 = ax1.bar(x + width/2, hallucination, width, label='Hallucination Rate (%)', color='#e74c3c', edgecolor='none')
    
    for bars in [b1, b2]:
        for bar in bars:
            h = bar.get_height()
            ax1.annotate(
                f'{h:.2f}%',
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 2),
                textcoords="offset points",
                ha='center', va='bottom',
                fontsize=6.2, fontweight='bold'
            )
            
    ax1.set_title("(a) Retrieval Accuracy & Hallucination", fontsize=7.5, fontweight="bold", pad=6)
    ax1.set_ylabel("Percentage (%)", fontsize=7, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(methods, fontsize=6.8)
    ax1.set_ylim(0, 110)
    ax1.yaxis.grid(True, linestyle='--', alpha=0.4, color='#cccccc')
    ax1.set_axisbelow(True)
    ax1.spines['top'].set_visible(False)
    ax1.spines['right'].set_visible(False)
    ax1.legend(loc='upper right', fontsize=5.8, frameon=True, framealpha=0.95, edgecolor='none')
    
    resolutions = ["640x480\n(SD)", "1280x720\n(HD)", "1920x1080\n(FHD)"]
    latencies = [41.76, 36.69, 39.73]
    fps_vals = [23.9, 27.3, 25.2]
    
    bars_lat = ax2.bar(resolutions, latencies, width=0.40, color='#2980b9', edgecolor='none')
    
    for i, bar in enumerate(bars_lat):
        h = bar.get_height()
        fps = fps_vals[i]
        ax2.annotate(
            f'{h:.2f} ms\n({fps} FPS)',
            xy=(bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, 2),
            textcoords="offset points",
            ha='center', va='bottom',
            fontsize=6.2, fontweight='bold', color='#1b4f72'
        )
        
    ax2.set_title("(b) Edge Processing Latency & FPS", fontsize=7.5, fontweight="bold", pad=6)
    ax2.set_ylabel("Inference Latency (ms)", fontsize=7, fontweight="bold")
    ax2.tick_params(axis='x', labelsize=6.8)
    ax2.set_ylim(0, 54)
    ax2.yaxis.grid(True, linestyle='--', alpha=0.4, color='#cccccc')
    ax2.set_axisbelow(True)
    ax2.spines['top'].set_visible(False)
    ax2.spines['right'].set_visible(False)
    
    fig.suptitle("Fig. 3. GraphRAG Retrieval Benchmark & Edge Latency Evaluation", fontsize=8.5, fontweight="bold", y=1.03)
    
    plt.tight_layout()
    fig_path = os.path.join(output_dir, "graphrag_comparison.png")
    plt.savefig(fig_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved Figure 3: {fig_path}")

if __name__ == "__main__":
    generate_figure_1()
    generate_figure_2()
    generate_figure_3()
