import os
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

def generate_manager_boxplot(folder, num_folds=-1):
    file_path = os.path.join(folder, f'combined_output_{num_folds}.txt')
    
    if not os.path.exists(file_path):
        print(f"Error: Could not find {file_path}")
        return

    print("Loading data and calculating accuracy drops...")
    # 1. load data
    df = pd.read_csv(file_path)

    # 2. separate the baseline (0) and scrambled (1) runs
    unperm = df[df['permType'] == 0][['gene', 'run_num', 'accuracy']].rename(columns={'accuracy': 'acc_unperm'})
    perm = df[df['permType'] == 1][['gene', 'run_num', 'accuracy']].rename(columns={'accuracy': 'acc_perm'})

    # 3. match them up by run_num and calculate the difference
    merged = pd.merge(unperm, perm, on=['gene', 'run_num'])
    merged['acc_diff'] = merged['acc_unperm'] - merged['acc_perm']

    # 4. find the median drop for each gene to sort them from highest to lowest
    sorted_genes = merged.groupby('gene')['acc_diff'].median().sort_values(ascending=False).index[:20]

    print("Drawing the boxplot...")
    # 5. set up the visual style
    sns.set_style("darkgrid")
    plt.figure(figsize=(5,6))

    # 6. draw boxplot
    ax = sns.boxplot(
        data=merged, 
        x='gene', 
        y='acc_diff', 
        order=sorted_genes, 
        color='white',
        linewidth=1,
        fliersize=0,
        medianprops={'linewidth': 1.5, 'color': 'black'}
    )

    for i in range(len(sorted_genes)):
        if i % 2 == 0:
            ax.axvspan(i - 0.5, i + 0.5, facecolor='#7FB3D5', alpha=0.4, zorder=0)

    # 7. format the labels
    plt.xticks(rotation=45, ha='right', fontsize=10)
    plt.yticks(fontsize=12)
    plt.ylabel('Difference in Predictive Accuracy', fontsize=14)
    plt.xlabel('Gene', fontsize=14)
    plt.axhline(0, color='red', linewidth=1, linestyle='--')

    labels = ax.get_xticklabels()
    for i in range(len(labels)):
        if i % 2 == 0:
            labels[i].set_bbox(dict(facecolor='#7FB3D5', alpha=0.4, edgecolor='none', boxstyle='round,pad=0.2'))
    
    plt.tight_layout()
    
    # 8. save graph
    out_path = os.path.join(folder, 'accuracy_diff_FINAL.png')
    plt.savefig(out_path, dpi=300)
    print(f"Success! Graph saved to {out_path}")


if __name__ == '__main__':
    target_folder = 'permutePMUD4_vs_Naive_logistic_k2'
    folds = 5
    
    generate_manager_boxplot(target_folder, num_folds=folds)