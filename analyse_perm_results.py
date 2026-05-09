import os
from models import METHOD_XGB, METHOD_LOGISTIC, make_confusion_plot, make_confusion_plots, class2label
import numpy as np
import matplotlib.pyplot as plt

from data_explore import get_data, get_PMU_EIU_data


def process_output_files(folder, num_folds=5):
    sub_folders = [x for x in os.listdir(folder) if os.path.isdir(os.path.join(folder, x))]

    combined_file = os.path.join(folder, 'combined_output_{}.txt'.format(num_folds))
    with open(combined_file, 'w') as fout:
        fout.write('gene,permType,run_num,accuracy,std\n')

        for f in sub_folders:
            log_file = os.path.join(folder, f, 'cv_{}.txt'.format(num_folds))
            with open(log_file, 'r') as fin:
                for l in fin.readlines():
                    l_toks = l.rstrip().split(',')
                    exp_name, gene_info, exp_acc, exp_std = l_toks
                    permType = 0 if 'noPerm' in exp_name else 1
                    run_num = exp_name.split('_')[-1]
                    gene_name = gene_info.replace('{}/'.format(folder), '')
                    vals = [gene_name, permType, run_num, exp_acc, exp_std]
                    fout.write('{}\n'.format(','.join([str(x) for x in vals])))
            fin.close()
    fout.close()
    return


def process_output_files_class(method=METHOD_LOGISTIC, num_classes=14, perms=['permall', 'noPerm'], num_runs=100,
                               class_labels=None):
    no_zeros = False

    folder = os.path.join("permute_{}_k{}".format(method, num_classes))
    sub_folders = [x for x in os.listdir(folder) if os.path.isdir(os.path.join(folder, x))]

    combined_file = os.path.join(folder, 'combined_output_class_{}.txt'.format(num_folds))
    with open(combined_file, 'w') as fout:
        fout.write('gene,permType,run_num,accuracy,std,class_num,class_name\n')

        for f in sub_folders:
            for perm in perms:
                permType = 0 if perm=='noPerm' else 1

                for num_run in range(num_runs):
                    exp_path = os.path.join(folder, f, 'shap_all_{}_{}_{}_{}.npz'.format(method, no_zeros, perm, num_run))
                    loaded = np.load(exp_path, allow_pickle=True)
                    y_pred = loaded['y_pred']
                    y_true = loaded['y_true']

                    for c in range(num_classes):
                        class_acc = []
                        for num_fold in range(num_folds):
                            fold_class_counts = np.sum(y_true[num_fold]==c)
                            fold_class_comp = np.logical_and(y_true[num_fold]==c, y_pred[num_fold]==c)
                            fold_class_acc = np.sum(fold_class_comp)/fold_class_counts
                            class_acc.append(fold_class_acc)
                        class_acc_mean = np.nanmean(class_acc)
                        class_acc_std = np.nanstd(class_acc)
                        vals = [f, permType, num_run, class_acc_mean, class_acc_std, c, class_labels[c]]
                        fout.write('{}\n'.format(','.join([str(x) for x in vals])))

                # class_accuracies = class_comps.copy()
                # for c in range(num_classes):
                #     class_accuracies[:,c] = class_comps[:,c]/class_counts[c]
                # class_acc_means = np.nanmean(class_accuracies, axis=0)
                # class_acc_std = np.nanstd(class_accuracies, axis=0)

    fout.close()
    return


def plot_confusion_unpermuted(method=METHOD_XGB, num_classes=8, condition_labels=None):
    folder = 'results_{}_k{}'.format(method, num_classes)
    fname = 'shap_all_{}_False_{}.npz'.format(method, 0)
    exp_path = os.path.join(folder, fname)
    loaded = np.load(exp_path, allow_pickle=True)
    y_pred = loaded['y_pred']
    y_true = loaded['y_true']
    gene_names_unique = loaded['gene_names_unique']
    feature_importances_all = loaded['feature_importances_all']
    shap_all = loaded['shap_all']  # num_sub * num_classes * num_genes
    coef_all = loaded['coef_all']

    y_true_labels = class2label(y_true, condition_labels)
    y_pred_labels = class2label(y_pred, condition_labels)
    make_confusion_plot(y_true_labels, y_pred_labels, class_labels_ordered)     # individual
    conf_plot_path = os.path.join(folder, 'conf_plot.png')
    plt.savefig(conf_plot_path, bbox='tight')
    plt.close()
    return


def overlap_genes(f1, f2, topN=20):
    fpath1 = os.path.join(f1, 'genes_coef_sorted.csv')
    genes1 = np.loadtxt(fpath1, delimiter=',', dtype=str)
    # fpath2 = os.path.join(f2, 'genes_coef_sorted.csv')
    fpath2 = os.path.join(f2, 'genes_shap_sorted.csv')
    genes2 = np.loadtxt(fpath2, delimiter=',', dtype=str)

    genes_common = np.intersect1d(genes1[:topN], genes2[:topN])
    print(f1, f2, genes_common)
    return genes_common


if __name__ == '__main__':
    method = METHOD_LOGISTIC
    num_folds = 5

    folder = 'permutePMUD4_vs_Naive_logistic_k2'

    print(f"Sweeping results in {folder}...")
    process_output_files(folder, num_folds=num_folds)
    print(f"Done! Look for combined_output_{num_folds}.txt inside the folder.")