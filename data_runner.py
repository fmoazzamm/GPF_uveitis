import os, random
import numpy as np
from data_explore import get_data_cond, get_PMU_EIU_data, data_runner_new, data_permuter, METHOD_XGB, METHOD_LOGISTIC


def permute_runner(method, top_gene_idx, gene_batch=50, run_num=0, num_folds=5, permute_type='all', no_zeros=False,
                   class_type='Model', sub_cond=['PMU', 'EAU'], **kwargs):
    if class_type is not None:
        gene_names, conditions_bin, data_mat, class_names = get_data_cond(class_type=class_type, sub_cond=sub_cond)
        y = conditions_bin
        X = data_mat.transpose()
        num_patients, num_genes = X.shape
        patientIDs = np.arange(num_patients)
        num_classes = len(class_names)
    else:
        X, y, patientIDs, num_classes, gene_names, unique_conditions = get_PMU_EIU_data(sub_cond)
        num_patients, num_genes = X.shape

    if sub_cond=='All':
        top_genes_folder = 'resultsAll_{}_k{}'.format(method, num_classes)
    elif num_classes>2 or sub_cond!=['PMU', 'EAU']:
        # top_genes_folder = 'results_{}_k{}'.format(method, num_classes)
        top_genes_folder = 'results{}_{}_k{}'.format(sub_cond, method, num_classes)
    else:
        top_genes_folder = 'results_{}'.format(method)

    if method==METHOD_LOGISTIC:
        sorted_genes_path = os.path.join(top_genes_folder, 'genes_coef_sorted.csv')
    elif method==METHOD_XGB:
        sorted_genes_path = os.path.join(top_genes_folder, 'genes_shap_sorted.csv')
    genes_sorted = np.loadtxt(sorted_genes_path, dtype=str)
    # genes_sorted_short = np.array(genes_sorted)     # needs to be unique!
    # genes_sorted_short = np.array([x.split('_')[0] for x in genes_sorted])

    # current gene of interest
    cur_gene = genes_sorted[top_gene_idx]   # top_gene_idx=-1 would be random 50 genes as baseline
    if num_classes>2 or sub_cond!=['PMU', 'EAU']:
        # out_folder = os.path.join('permute_{}_k{}'.format(method, num_classes), cur_gene)
        out_folder = os.path.join('permute{}_{}_k{}'.format(sub_cond, method, num_classes), cur_gene)
    else:
        out_folder = os.path.join('permute_{}'.format(method), cur_gene)

    if not os.path.isdir(out_folder):
        os.makedirs(out_folder)

    # only genes of interest
    real_gene_idx = gene_names.index(cur_gene)
    gene_indices_all = list(np.setdiff1d(range(num_genes), real_gene_idx))
    gene_indices = random.sample(gene_indices_all, (gene_batch-1))
    gene_indices = [real_gene_idx] + gene_indices
    genes_of_interest = np.array(gene_names)[gene_indices]
    np.savetxt(os.path.join(out_folder, 'run_{}_genes.csv'.format(run_num)), genes_of_interest, fmt='%s')

    # only the genes of interest
    X = X[:, gene_indices]

    # no permutation
    run_str = '{}_{}'.format('noPerm', run_num)
    data_runner_new(method, X, y, patientIDs, genes_of_interest, out_folder=out_folder, no_zeros=no_zeros,
                    num_folds=num_folds, run_num=run_str, **kwargs)

    # permute
    gf=0.5
    X_prime = X.copy()
    y_prime = y.copy()
    permute_y = False
    permute_x_idx = 0   # permute cur_gene
    X_prime, y_prime = data_permuter(X=X_prime, y=y_prime, gene_names=genes_of_interest, gene_of_interest=cur_gene,
                                     permute_y=permute_y, permute_x_idx=permute_x_idx, permute_type=permute_type, gf=gf)

    print('after data_permuter')
    if no_zeros:    # ignore nans for now to test logistic properly
        X_prime[np.nonzero(X_prime == 0)] = np.nan

    print('starting {}'.format(method))
    run_str = 'perm{}_{}'.format(permute_type, run_num)
    data_runner_new(method, X_prime, y_prime, patientIDs, genes_of_interest, out_folder=out_folder, no_zeros=no_zeros,
                    num_folds=num_folds, run_num=run_str, **kwargs)
    return


if __name__ == '__main__':
    # ## permute framework
    # method = METHOD_XGB
    # gene_idx = 0
    # permute_runner(method, gene_idx, gene_batch=50, run_num=0, num_folds=5, no_zeros=False)

    # THIS IS THE SET UP FOR PARALLEL!!!
    import sys
    print(sys.argv)
    if len(sys.argv) > 1:
        method = sys.argv[1]  # [XGB, logistic, SVM]
        permute_type = sys.argv[2]  # [noPerm, all, intra, intraStrict0, intraStrict1, intraStrict2, intraStrict3]
        top_gene_idx = int(sys.argv[3])  # index of x to permute
        run_num = int(sys.argv[4])
# COMMENTED OUT SINCE sub_cond_type IS HARD CODED IN ALREADY        sub_cond_type = int(sys.argv[5])
    else:  # default values
        method = METHOD_XGB
        permute_type = 'all'
        top_gene_idx = -1
        run_num = 1
        sub_cond_type = -2
    
    
    num_folds = 5
    permute_type = 'all'

    # sub_cond = "PMUD7_vs_Naive"
    sub_cond = "PMUD4_vs_Naive"

    # this is the actual call to the function for each specific gene that the parallel will decide
    print(f"Worker doing -> Gene Index {top_gene_idx}, Permutation {run_num}")
    permute_runner(method, top_gene_idx, gene_batch=50, run_num=run_num, num_folds=num_folds,
                   permute_type=permute_type, class_type=None, sub_cond=sub_cond, no_zeros=False)

    # THIS IS THE METHOD FOR DOING EVERYTHING SEQUENTIALLY WITHOUT PARALLEL (BAD APPROACH -- USE PARALLEL!)
#    for method in [METHOD_XGB]:
#
#        for top_gene_idx in range(-1, 100):
#
#            for run_num in range(100):
#                print(f"Running: Gene Index {top_gene_idx}, Permutation {run_num}")
#                permute_runner(method, top_gene_idx, gene_batch=50, run_num=run_num, num_folds=num_folds,
#                               permute_type=permute_type, class_type=None, sub_cond=sub_cond, no_zeros=False)
