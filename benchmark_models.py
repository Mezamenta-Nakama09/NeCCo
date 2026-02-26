import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import glob


def load_data(base_dir):
    all_results = []
    
    # Get all subdirectories (models)
    subdirs = sorted([d for d in os.listdir(base_dir) 
               if os.path.isdir(os.path.join(base_dir, d)) 
               and not d.startswith('.')
               and d not in ['Results', 'Benchmark_Results', 'automation', 'completed']
              ])
    
    for model_name in subdirs:
        model_path = os.path.join(base_dir, model_name)
        # Search for CSVs recursively
        csv_files = glob.glob(os.path.join(model_path, "**/*.csv"), recursive=True)
        
        # Filter to only get CSVs that are not in Benchmark_Results or other excluded folders
        csv_files = [f for f in csv_files if "Benchmark_Results" not in f and "Viz_" not in f]
        
        for csv_file in csv_files:
            try:
                # Read CSV and handle possible encoding issues
                try:
                    df = pd.read_csv(csv_file)
                except UnicodeDecodeError:
                    df = pd.read_csv(csv_file, encoding='utf-8-sig')
                
                if 'Category' in df.columns and 'Is Correct' in df.columns:
                    # Convert Is Correct to float
                    # Handling strings like 'True', 'False', or boolean values
                    df['Is Correct Score'] = df['Is Correct'].apply(
                        lambda x: 1.0 if str(x).strip().lower() in ['true', '1', '1.0', 'correct'] else 0.0
                    )
                    
                    # Group by Category and calculate accuracy
                    cat_acc = df.groupby('Category')['Is Correct Score'].mean().reset_index()
                    cat_acc['Model'] = model_name.strip()
                    all_results.append(cat_acc)
            except Exception as e:
                print(f"Error loading {csv_file}: {e}")
                
    if not all_results:
        return None
        
    return pd.concat(all_results, ignore_index=True)

# Standardized Model Palette for Consistency (Muted/Professional Tones from Seaborn Deep)
MODEL_PALETTE = {
    "GPT-4o Mini": "#4c72b0",              # Blue
    "Gemini 3 Flash": "#c44e52",           # Red
    "DeepSeek-V3.2": "#55a868",            # Green
    "Trinity large": "#dd8452",            # Orange
    "Grok-4.1 Fast": "#8c8c8c",            # Gray
    "MiniMax-M2.5": "#8172b2",             # Purple
    "GPT-5.2": "#937860",                  # Brown
    "GPT-OSS-120B": "#da8bc3",             # Pink
    "GLM-5": "#ccb974"                     # Olive
}

def get_palette(models):
    """Returns a palette dictionary for the given models."""
    return {m: MODEL_PALETTE.get(m, "#64748b") for m in models}

def visualize_benchmark(df, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    
    # Set the style for a premium look
    sns.set_theme(style="whitegrid", font_scale=1.2)
    
    models = sorted(df['Model'].unique())
    current_palette = get_palette(models)
    
    # 1. Heatmap of Model vs Category Accuracy
    pivot_df = df.pivot_table(index='Model', columns='Category', values='Is Correct Score', aggfunc='mean')
    
    plt.figure(figsize=(22, 12))  # Wider
    sns.heatmap(pivot_df, annot=True, fmt=".2f", cmap="mako_r", cbar_kws={'label': 'Accuracy'},
                annot_kws={"size": 11, "weight": "bold"}, linewidths=.5)
    plt.title('Global Model Performance Benchmark', fontsize=24, fontweight='bold', pad=40)
    plt.xlabel('Category', fontsize=16, fontweight='bold')
    plt.ylabel('Model', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'benchmark_heatmap.png'), dpi=300)
    plt.close()
    
    # 2. Grouped Bar Chart
    plt.figure(figsize=(26, 12)) # Wider
    # Use standardized model palette
    ax = sns.barplot(data=df, x='Category', y='Is Correct Score', hue='Model', palette=current_palette)
    plt.title('Cross-Model Comparative Accuracy', fontsize=24, fontweight='bold', pad=40)
    plt.xticks(rotation=45, ha='right', fontsize=12)
    plt.ylabel('Accuracy', fontsize=16, fontweight='bold')
    plt.ylim(0, 1.1)
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.legend(bbox_to_anchor=(1.01, 1), loc='upper left', title="Models", shadow=True, frameon=True)
    
    # Add value labels on bars
    for p in ax.patches:
        if p.get_height() > 0:
            ax.annotate(format(p.get_height(), '.2f'), 
                        (p.get_x() + p.get_width() / 2., p.get_height()), 
                        ha = 'center', va = 'center', 
                        xytext = (0, 9), 
                        textcoords = 'offset points',
                        fontsize=8, fontweight='bold')

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'benchmark_bar_chart.png'), dpi=300)
    plt.close()
    
    # 3. Overall Ranking (Horizontal Bar Chart already, let's make it broader)
    overall_rank = df.groupby('Model')['Is Correct Score'].mean().sort_values(ascending=False).reset_index()
    plt.figure(figsize=(18, 10)) # Wider
    # Use standardized model palette
    sns.barplot(data=overall_rank, x='Is Correct Score', y='Model', hue='Model', palette=current_palette, legend=False)
    
    # Add labels to the bars
    for i, score in enumerate(overall_rank['Is Correct Score']):
        plt.text(score + 0.01, i, f' {score:.3f}', va='center', fontweight='bold', fontsize=14)
        
    plt.title('Overall Model Leaderboard', fontsize=24, fontweight='bold', pad=40)
    plt.xlabel('Average Accuracy', fontsize=16, fontweight='bold')
    plt.xlim(0, 1.1)
    plt.grid(axis='x', linestyle='--', alpha=0.6)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'overall_ranking.png'), dpi=300)
    plt.close()
    
    # Save raw data
    pivot_df.to_csv(os.path.join(output_dir, 'benchmark_data.csv'))

def main():
    base_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'Result')
    output_dir = os.path.join(base_dir, 'Benchmark_Results')
    
    print(f"Bencmarking models in: {base_dir}")
    print("Collecting data from models...")
    data = load_data(base_dir)
    
    if data is not None and not data.empty:
        print(f"Analyzing {len(data['Category'].unique())} categories from {len(data['Model'].unique())} models.")
        print("Generating benchmark visualizations...")
        visualize_benchmark(data, output_dir)
        print(f"\nSuccess! Benchmark visualizations saved to:")
        print(f"  - {os.path.join(output_dir, 'benchmark_heatmap.png')}")
        print(f"  - {os.path.join(output_dir, 'benchmark_bar_chart.png')}")
        print(f"  - {os.path.join(output_dir, 'overall_ranking.png')}")
        print(f"  - {os.path.join(output_dir, 'benchmark_data.csv')}")
    else:
        print("No valid data found to benchmark. Please ensure model folders contain CSV files with 'Category' and 'Is Correct' columns.")

if __name__ == "__main__":
    main()
