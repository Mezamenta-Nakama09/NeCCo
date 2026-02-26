import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import glob

def load_language_data(base_dir):
    data_list = []
    
    # Get all subdirectories (models)
    models = sorted([d for d in os.listdir(base_dir) 
                    if os.path.isdir(os.path.join(base_dir, d)) 
                    and not d.startswith('.')
                    and d not in ['Results', 'Benchmark_Results', 'automation', 'completed']
                   ])
    
    languages = ['english', 'nepali', 'romanized']
    
    for model_name in models:
        model_path = os.path.join(base_dir, model_name)
        
        for lang in languages:
            lang_path = os.path.join(model_path, lang)
            if not os.path.exists(lang_path):
                continue
                
            csv_files = glob.glob(os.path.join(lang_path, "*.csv"))
            
            for csv_file in csv_files:
                try:
                    df = pd.read_csv(csv_file)
                    
                    # Ensure required columns
                    if 'Model Answer' in df.columns and 'Correct Option' in df.columns:
                        # Calculate accuracy for this file
                        df['Is Correct'] = df.apply(
                            lambda row: str(row['Model Answer']).strip().upper() == str(row['Correct Option']).strip().upper(), 
                            axis=1
                        )
                        accuracy = df['Is Correct'].mean()
                        
                        data_list.append({
                            'Model': model_name.strip(),
                            'Language': lang.capitalize(),
                            'Accuracy': accuracy,
                            'File': os.path.basename(csv_file)
                        })
                except Exception as e:
                    print(f"Error processing {csv_file}: {e}")
                    
    return pd.DataFrame(data_list)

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

def create_comparison_visuals(df, output_dir):
    if df.empty:
        print("No data found to compare.")
        return

    os.makedirs(output_dir, exist_ok=True)
    
    # Set premium style
    sns.set_theme(style="whitegrid", font_scale=1.2)
    
    # Aggregate by Model and Language
    agg_df = df.groupby(['Model', 'Language'])['Accuracy'].mean().reset_index()
    models = sorted(agg_df['Model'].unique())
    current_palette = get_palette(models)
    
    # 1. Grouped Bar Chart: Language Comparison Per Model
    # Swapping x and hue to make Models the color-coded dimension
    plt.figure(figsize=(22, 10)) # Wider
    ax = sns.barplot(data=agg_df, x='Language', y='Accuracy', hue='Model', palette=current_palette)
    plt.title('Linguistic Performance Comparison by Model', fontsize=24, fontweight='bold', pad=40)
    plt.ylabel('Average Accuracy', fontsize=16, fontweight='bold')
    plt.xlabel('Language', fontsize=16, fontweight='bold')
    plt.ylim(0, 1.1)
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.legend(title='Models', bbox_to_anchor=(1.01, 1), loc='upper left', shadow=True, frameon=True)
    
    # Add value labels
    for p in ax.patches:
        if p.get_height() > 0:
            ax.annotate(format(p.get_height(), '.2f'), 
                        (p.get_x() + p.get_width() / 2., p.get_height()), 
                        ha = 'center', va = 'center', 
                        xytext = (0, 9), 
                        textcoords = 'offset points',
                        fontsize=8, fontweight='bold')
                        
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'language_comparison_bar.png'), dpi=300)
    plt.close()
    
    # 2. Heatmap: Model vs Language
    pivot_df = agg_df.pivot(index='Model', columns='Language', values='Accuracy')
    plt.figure(figsize=(16, 12)) # Broader
    sns.heatmap(pivot_df, annot=True, fmt=".3f", cmap="mako_r", cbar_kws={'label': 'Accuracy'},
                annot_kws={"size": 12, "weight": "bold"}, linewidths=.5)
    plt.title('Language Proficiency Heatmap', fontsize=24, fontweight='bold', pad=40)
    plt.xlabel('Language', fontsize=16, fontweight='bold')
    plt.ylabel('Model', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'language_comparison_heatmap.png'), dpi=300)
    plt.close()
    
    # 3. Overall Language Performance
    overall_lang = agg_df.groupby('Language')['Accuracy'].mean().sort_values(ascending=False).reset_index()
    plt.figure(figsize=(14, 8)) # Wider
    # Use a solid professional palette for languages
    sns.barplot(data=overall_lang, x='Language', y='Accuracy', hue='Language', palette='viridis', legend=False)
    plt.title('Overall Linguistic Competency (Cross-Model Average)', fontsize=22, fontweight='bold', pad=40)
    plt.ylabel('Accuracy', fontsize=16, fontweight='bold')
    plt.xlabel('Language', fontsize=16, fontweight='bold')
    
    for i, score in enumerate(overall_lang['Accuracy']):
        plt.text(i, score + 0.01, f'{score:.3f}', ha='center', fontweight='bold', fontsize=14)
    
    plt.ylim(0, 1.1)
    plt.grid(axis='y', linestyle='--', alpha=0.6)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'overall_language_performance.png'), dpi=300)
    plt.close()
    
    # Save the data
    agg_df.to_csv(os.path.join(output_dir, 'language_comparison_data.csv'), index=False)
    print(f"Visualizations saved to {output_dir}")

def main():
    base_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'Result')
    output_dir = os.path.join(base_dir, 'Language_Comparison_Results')
    
    print("Collecting language-specific data...")
    df = load_language_data(base_dir)
    
    if not df.empty:
        print(f"Found data for {len(df['Model'].unique())} models.")
        create_comparison_visuals(df, output_dir)
    else:
        print("No valid data found. Check if model folders have 'english', 'nepali', and 'romanized' subfolders with CSV files.")

if __name__ == "__main__":
    main()
