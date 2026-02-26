import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import seaborn as sns
import os
import glob
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

def calculate_metrics(df):
    # Ensure Model Answer and Correct Option are strings and uppercase for comparison
    # Filter out errors if any and drop NaNs in key columns
    clean_df = df.dropna(subset=['Model Answer', 'Correct Option']).copy()
    clean_df['Model Answer'] = clean_df['Model Answer'].astype(str).str.strip().str.upper()
    clean_df['Correct Option'] = clean_df['Correct Option'].astype(str).str.strip().str.upper()
    
    clean_df = clean_df[clean_df['Model Answer'].isin(['A', 'B', 'C', 'D'])].copy()
    
    if clean_df.empty:
        return None

    y_true = clean_df['Correct Option']
    y_pred = clean_df['Model Answer']
    
    # Ensure labels are all strings for sorting to avoid mix of float (NaN) and str
    unique_labels = set(y_true.astype(str)) | set(y_pred.astype(str))
    labels = sorted(list(unique_labels))
    
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, average='weighted', labels=labels, zero_division=0),
        "recall": recall_score(y_true, y_pred, average='weighted', labels=labels, zero_division=0),
        "f1": f1_score(y_true, y_pred, average='weighted', labels=labels, zero_division=0)
    }
    return metrics, clean_df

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

def create_visualizations(df, output_folder, file_name, model_name):
    # Set plot style for a premium look
    sns.set_theme(style="whitegrid", font_scale=1.1)
    
    # Get model-specific color or fallback to blue
    model_name_clean = model_name.strip()
    model_color = MODEL_PALETTE.get(model_name_clean, "#2563eb")
    secondary_color = "#94a3b8" # Cool Slate for neutral items
    
    # 1. Overall Correct vs Incorrect (Aggregated)
    if 'Is Correct' in df.columns:
        plt.figure(figsize=(10, 8))
        correct_counts = df['Is Correct'].value_counts()
        
        # Consistent coloring: Model color for Correct, Gray/Slate for Incorrect
        colors = []
        labels = []
        for idx in correct_counts.index:
            if str(idx).lower() in ['true', '1', '1.0', 'correct']:
                colors.append(model_color) 
                labels.append('Correct')
            else:
                colors.append(secondary_color)
                labels.append('Incorrect')

        # Pie chart with a hole (Donut) for more modern look
        plt.pie(correct_counts, autopct='%1.1f%%', colors=colors, labels=labels, 
                startangle=140, pctdistance=0.85, wedgeprops={'width': 0.5, 'edgecolor': 'w', 'linewidth': 2},
                textprops={'fontweight': 'bold', 'fontsize': 12})
        plt.title(f'Performance Distribution: {model_name.strip()}\n({file_name})', fontsize=16, fontweight='bold', pad=20)
        plt.tight_layout()
        plt.savefig(os.path.join(output_folder, 'overall_accuracy_pie.png'), dpi=300)
        plt.close()

    # 2. Detailed Performance by Category
    if 'Category' in df.columns:
        categories = df['Category'].unique()
        cat_metrics = []
        
        for cat in categories:
            cat_df = df[df['Category'] == cat]
            if cat_df.empty:
                continue
            
            y_true = cat_df['Correct Option'].astype(str).str.strip().str.upper()
            y_pred = cat_df['Model Answer'].astype(str).str.strip().str.upper()
            
            unique_labels = sorted(list(set(y_true) | set(y_pred)))
            
            acc = accuracy_score(y_true, y_pred)
            prec = precision_score(y_true, y_pred, average='weighted', labels=unique_labels, zero_division=0)
            rec = recall_score(y_true, y_pred, average='weighted', labels=unique_labels, zero_division=0)
            f1 = f1_score(y_true, y_pred, average='weighted', labels=unique_labels, zero_division=0)
            
            cat_metrics.append({
                'Category': cat,
                'Accuracy': acc,
                'Precision': prec,
                'Recall': rec,
                'F1 Score': f1
            })
        
        if cat_metrics:
            metrics_df = pd.DataFrame(cat_metrics)
            melted_df = metrics_df.melt(id_vars='Category', var_name='Metric', value_name='Score')
            
            # Create a grouped bar chart with a colorful palette
            plt.figure(figsize=(18, 10)) # Wider
            # Reverting from monochromatic to colorful as requested
            ax = sns.barplot(data=melted_df, x='Category', y='Score', hue='Metric', palette='muted')
            
            plt.title(f'Category Analysis: {model_name.strip()}', fontsize=18, fontweight='bold', pad=25)
            plt.ylabel('Score', fontsize=12, fontweight='bold')
            plt.xlabel('Category', fontsize=12, fontweight='bold')
            plt.ylim(0, 1.1)
            plt.xticks(rotation=45, ha='right', fontsize=10)
            plt.legend(bbox_to_anchor=(1.02, 1), loc='upper left', frameon=True, shadow=True)
            plt.grid(axis='y', linestyle='--', alpha=0.7)
            plt.tight_layout()
            
            # Add value labels
            for p in ax.patches:
                if p.get_height() > 0:
                    ax.annotate(format(p.get_height(), '.2f'), 
                                (p.get_x() + p.get_width() / 2., p.get_height()), 
                                ha = 'center', va = 'center', 
                                xytext = (0, 10), 
                                textcoords = 'offset points',
                                fontsize=8, fontweight='bold')
            
            plt.savefig(os.path.join(output_folder, 'category_performance_metrics.png'), dpi=300)
            plt.close()
            
            # Simple accuracy bar chart with model color
            cat_acc = metrics_df.set_index('Category')['Accuracy'].sort_values() * 100
            plt.figure(figsize=(16, 9)) # Broader
            cat_acc.plot(kind='barh', color=model_color)
            plt.title(f'Category Accuracy (%): {model_name.strip()}', fontsize=16, fontweight='bold', pad=20)
            plt.xlabel('Accuracy (%)', fontweight='bold')
            plt.xlim(0, 105)
            plt.grid(axis='x', linestyle='--', alpha=0.6)
            
            # Add labels to horizontal bars
            for i, v in enumerate(cat_acc):
                plt.text(v + 1, i, f'{v:.1f}%', va='center', fontweight='bold')
                
            plt.tight_layout()
            plt.savefig(os.path.join(output_folder, 'category_accuracy.png'), dpi=300)
            plt.close()

    # 3. Confusion Matrix
    labels = sorted([str(x) for x in df['Correct Option'].unique() if pd.notna(x)])
    if labels:
        cm = confusion_matrix(df['Correct Option'], df['Model Answer'], labels=labels)
        plt.figure(figsize=(12, 10))
        # Use single color sequential palette for confusion matrix
        cmap = sns.light_palette(model_color, as_cmap=True)
        sns.heatmap(cm, annot=True, fmt='d', cmap=cmap, xticklabels=labels, yticklabels=labels, 
                    cbar_kws={'label': 'Frequency'}, annot_kws={"size": 12, "weight": "bold"}, linewidths=.5)
        plt.title(f'Confusion Matrix: {model_name.strip()}', fontsize=18, fontweight='bold', pad=20)
        plt.xlabel('Predicted Label', fontweight='bold')
        plt.ylabel('Actual Label', fontweight='bold')
        plt.tight_layout()
        plt.savefig(os.path.join(output_folder, 'confusion_matrix.png'), dpi=300)
        plt.close()

def main():
    base_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'Result')
    
    subdirs = sorted([d for d in os.listdir(base_dir) 
               if os.path.isdir(os.path.join(base_dir, d)) 
               and not d.startswith('.')
               and d not in ['Results', 'Benchmark_Results', 'Language_Comparison_Results', 'automation', 'completed']
              ])
    
    if not subdirs:
        print("No subdirectories found to process.")
        return

    processed_count = 0
    
    for subdir in subdirs:
        dir_path = os.path.join(base_dir, subdir)
        csv_files = glob.glob(os.path.join(dir_path, "**/*.csv"), recursive=True)
        csv_files = [f for f in csv_files if "Viz_" not in f and not os.path.basename(f).startswith('metrics')]
        
        if not csv_files:
            continue
            
        print(f"\n{'='*50}")
        print(f"Processing directory: {subdir}")
        print(f"{'='*50}")
        
        for file_path in csv_files:
            file_name = os.path.basename(file_path)
            if file_name.startswith('metrics'):
                continue
                
            name_without_ext = os.path.splitext(file_name)[0]
            output_folder = os.path.join(dir_path, f"Viz_{name_without_ext}")
            os.makedirs(output_folder, exist_ok=True)
            
            print(f"  Analyzing {file_name}...")
            
            try:
                df = pd.read_csv(file_path)
                
                if 'Model Answer' not in df.columns or 'Correct Option' not in df.columns:
                    print(f"    Skipping {file_name}: Missing required columns 'Model Answer' or 'Correct Option'.")
                    continue
                
                if 'Is Correct' not in df.columns:
                    df['Is Correct'] = df.apply(lambda row: str(row['Model Answer']).strip().upper() == str(row['Correct Option']).strip().upper(), axis=1)
                
                result = calculate_metrics(df)
                if result is None:
                    print(f"    Skipping {file_name}: No valid answers to evaluate.")
                    continue
                
                metrics, clean_df = result
                
                with open(os.path.join(output_folder, 'metrics.txt'), 'w') as f:
                    f.write(f"Metrics for {file_name}\n")
                    f.write(f"{'='*30}\n")
                    f.write(f"Accuracy:  {metrics['accuracy']:.4f}\n")
                    f.write(f"Precision: {metrics['precision']:.4f}\n")
                    f.write(f"Recall:    {metrics['recall']:.4f}\n")
                    f.write(f"F1 Score:  {metrics['f1']:.4f}\n")
                    f.write(f"{'='*30}\n")
                    f.write(f"Total Samples: {len(df)}\n")
                    f.write(f"Valid Samples: {len(clean_df)}\n")
                    
                    if 'Category' in clean_df.columns:
                        f.write(f"\nCategory-wise Breakdown:\n")
                        f.write(f"{'-'*30}\n")
                        categories = sorted(clean_df['Category'].unique())
                        for cat in categories:
                            cat_df = clean_df[clean_df['Category'] == cat]
                            if not cat_df.empty:
                                y_true_cat = cat_df['Correct Option']
                                y_pred_cat = cat_df['Model Answer']
                                labels_cat = sorted(list(set(y_true_cat) | set(y_pred_cat)))
                                
                                c_acc = accuracy_score(y_true_cat, y_pred_cat)
                                c_prec = precision_score(y_true_cat, y_pred_cat, average='weighted', labels=labels_cat, zero_division=0)
                                c_rec = recall_score(y_true_cat, y_pred_cat, average='weighted', labels=labels_cat, zero_division=0)
                                c_f1 = f1_score(y_true_cat, y_pred_cat, average='weighted', labels=labels_cat, zero_division=0)
                                
                                f.write(f"Category: {cat}\n")
                                f.write(f"  Samples:   {len(cat_df)}\n")
                                f.write(f"  Accuracy:  {c_acc:.4f}\n")
                                f.write(f"  Precision: {c_prec:.4f}\n")
                                f.write(f"  Recall:    {c_rec:.4f}\n")
                                f.write(f"  F1 Score:  {c_f1:.4f}\n\n")

                create_visualizations(clean_df, output_folder, file_name, subdir)
                
                print(f"    Results saved to {output_folder}")
                processed_count += 1
                
            except Exception as e:
                print(f"    Error processing {file_name}: {str(e)}")

    print(f"\nFinished! Total CSV files processed: {processed_count}")

if __name__ == "__main__":
    main()
