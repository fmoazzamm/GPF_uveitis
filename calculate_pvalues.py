import pandas as pd
import os

def calculate_significance(file_path):
    # Check if the file exists where we think it is
    if not os.path.exists(file_path):
        # Plan B: Check if it's just sitting in the current folder
        base_name = os.path.basename(file_path)
        if os.path.exists(base_name):
            file_path = base_name
        else:
            print(f"Error: Could not find {file_path}")
            print("Files currently in this folder are:")
            print(os.listdir('.'))
            return

    print(f"Reading data from: {file_path}")
    
    # 1. Load the data - using sep=None to let pandas auto-detect (comma vs tab)
    df = pd.read_csv(file_path, sep=None, engine='python')
    
    # 2. Find the Baseline Accuracy using permType
    # We use 0 for noPerm
    baseline_data = df[df['permType'] == 0]
    
    if baseline_data.empty:
        print("Error: Could not find the baseline (permType = 0).")
        print("Columns found:", df.columns.tolist())
        return
    
    baseline_acc = baseline_data['accuracy'].mean()
    print(f"--- BASELINE ACCURACY: {baseline_acc:.4f} ---\n")
    
    # 3. Calculate P-Values
    results = []
    permuted_data = df[df['permType'] == 1]
    genes = permuted_data['gene'].unique()
    
    for gene in genes:
        gene_data = permuted_data[permuted_data['gene'] == gene]
        num_runs = len(gene_data)
        times_beaten = len(gene_data[gene_data['accuracy'] >= baseline_acc])
        p_value = times_beaten / num_runs
        
        results.append({
            'Gene': gene,
            'Perms': num_runs,
            'Beaten': times_beaten,
            'P-Value': p_value
        })
        
    results_df = pd.DataFrame(results).sort_values(by='P-Value')
    print(results_df.to_string(index=False))
    
    out_file = "final_significance_results.csv"
    results_df.to_csv(out_file, index=False)
    print(f"\nFinal results saved to: {out_file}")

if __name__ == '__main__':
    # This matches the folder created by your run
    target = 'permutePMUD4_vs_Naive_logistic_k2/combined_output_5.txt'
    calculate_significance(target)