import os, sys, json, random
import numpy as np
from models import make_model, fit_model, data_permuter, data_runner_new, METHOD_XGB, METHOD_LOGISTIC, METHOD_LASSO, \
     make_confusion_plot, make_confusion_plots
from utils import get_gene_disp_names
import matplotlib.pyplot as plt
import shap
import pandas as pd


def read_counts_file(data_file):
    gene_names = []
    data_mat = []
    with open(data_file, 'r') as fin:
        for idx, l in enumerate(fin):
            l_toks = l.rstrip().split(',')
            if idx==0:
                header = l_toks
            else:
                cur_dat = l_toks
                gene_names.append(cur_dat[0])
                data_mat.append(cur_dat[1:])
    fin.close()
    gene_names = np.array(gene_names)
    data_mat = np.array(data_mat)
    return header, gene_names, data_mat


def read_info_file(info_file):
    info_dict = {}
    with open(info_file, 'r') as fin:
        for idx, l in enumerate(fin.readlines()):
            l_toks = l.rstrip().split(',')
            if idx==0:
                header = l_toks
            else:
                cur_dict = dict(zip(header, l_toks))
                vals = [cur_dict['#'], 'SS{}'.format(cur_dict['Sort Seq']), cur_dict['Sample Name']]
                key = '{}.tabular'.format('-'.join(vals))
                info_dict[key] = cur_dict
    return info_dict


def get_data(data_folder='./data', class_type='Model'):
    info_file = os.path.join(data_folder, 'experiment_info.csv')
    info_dict = read_info_file(info_file)
    exp_keys = list(info_dict.keys())
    info_dict = parse_sex(info_dict, data_folder=data_folder)

    data_file = os.path.join(data_folder, 'logCounts.csv')
    header, gene_names, data_mat = read_counts_file(data_file)

    valid_exps = [[idx, x] for idx, x in enumerate(header) if x in exp_keys]
    valid_cols = [x[0] for x in valid_exps]
    data_mat_valid = data_mat[:, valid_cols].astype(np.float32)
    conditions, sex = make_classes(info_dict, valid_exps, class_type=class_type)
    return gene_names, data_mat_valid, conditions, sex


def rreplace(s, old, new, occurrence):
    li = s.rsplit(old, occurrence)
    return new.join(li)


def parse_sex(info_dict, data_folder='./data'):
    sex_file = os.path.join(data_folder, 'ALLSAMPLESPREADSHEET.csv')
    sex_dict = {}
    with open(sex_file, 'r') as fin:
        for idx, l in enumerate(fin.readlines()):
            l_toks = l.rstrip().split(',')
            if idx == 0:
                header = l_toks
            else:
                cur_dict = dict(zip(header, l_toks))
                # vals = [cur_dict[x] for x in ['SortSeq #', 'Mouse', 'Model', 'Timepoint']]
                vals = [cur_dict[x] for x in ['SortSeq #', 'Mouse', 'Model', 'Timepoint']]
                key = '-'.join(vals)
                key = rreplace(key, '-', ' ', 1).rstrip()
                sex_dict[key] = cur_dict

    for key in info_dict:
        key2 = '-'.join(key.replace('.tabular', '').split('-')[1:])
        # key2 = '{}-{}-{}'.format(key2, info_dict[key]['Model'], info_dict[key]['Timepoint'])
        key2 = '{}-{}'.format(key2, info_dict[key]['Combo'])
        print(key, key2)
        info_dict[key]['sex'] = sex_dict[key2]['Sex']

    return info_dict


def make_classes(info_dict, valid_exps, class_type='Model'):
    conditions = [info_dict[x[1]][class_type] for x in valid_exps]
    sex = [info_dict[x[1]]['sex'] for x in valid_exps]
    return conditions, sex


def get_data_cond(class_type='Model', sub_cond=['PMU', 'EAU']):   # only PMU and EAUs
    gene_names, data_mat_valid, conditions, sex = get_data(class_type=class_type)

    if sub_cond is None:
        sub_cond = list(np.unique(conditions))

    target_sex = 'Female' if 'EAU' in sub_cond[0] else 'Male'
    # conditions_pmuEAU_tuple = [[idx, x] for idx, x in enumerate(conditions) if x in sub_cond]
    conditions_pmuEAU_tuple = [[idx, x] for idx, x in enumerate(conditions) if x in sub_cond and sex[idx]==target_sex]
    sub_cond_indices = [x[0] for x in conditions_pmuEAU_tuple]
    conditions_pmuEAU = [x[1] for x in conditions_pmuEAU_tuple]
    # sub_conditions_bin = [0 if x=='PMU' else 1 for x in conditions_pmuEAU]
    sub_conditions_bin = []
    for idx, x in enumerate(conditions_pmuEAU):
        cur_cond_bin = sub_cond.index(x)
        sub_conditions_bin.append(cur_cond_bin)

    data_mat_sub = data_mat_valid[:, sub_cond_indices]

    gene_names_readable = get_gene_names()
    gene_names_unique = ['{}_{}'.format(x, gene_names[idx]) if 'ENSG' not in x else gene_names[idx] for idx, x in
                         enumerate(gene_names_readable)]
    return gene_names_unique, np.array(sub_conditions_bin), data_mat_sub, sub_cond


def predict_PMU_EAU(class_type='Model', sub_cond=['PMU', 'EAU'], **kwargs):
    gene_names, conditions_bin, data_mat, class_names = get_data_cond(class_type=class_type, sub_cond=sub_cond)
    cond_unique = np.unique(conditions_bin)
    num_classes = len(cond_unique)

    # alias and format data
    X = data_mat.transpose()        # N * num_genes
    y = conditions_bin    # N * 1

    # 5-fold
    # model_xgb = make_model(method=METHOD_XGB)
    # num_folds = 5
    ## num_folds = len(y)  # LOO
    # results_xgb = fit_model(model_xgb, X, y, cv_fold=num_folds, groups=None)
    # print(results_xgb)
    #
    # model_logistic = make_model(method=METHOD_LOGISTIC)
    # results_logistic = fit_model(model_logistic, X, y, cv_fold=num_folds, groups=None)
    # print(results_logistic)

    # visualise
    patientIDs = None
    # num_folds = -1  # LOO
    num_folds = 5
    for method in [METHOD_XGB, METHOD_LOGISTIC]:
        out_folder = 'results_{}_k{}'.format(method, num_classes)
        results = data_runner_new(method, X, y, patientIDs, gene_names, out_folder=out_folder, no_zeros=False,
                                  num_folds=num_folds, run_num=0, **kwargs)
    return


def visualise_results(out_folder_base='results', method=METHOD_XGB, no_zeros=False, suffix=0, num_classes=None,
                      class_type='Model', sub_cond=['PMU', 'EAU']):
    if num_classes is None:
        num_classes = 1
        out_folder = '{}_{}'.format(out_folder_base, method)
    else:
        out_folder = '{}_{}_k{}'.format(out_folder_base, method, num_classes)

    gene_names, conditions_bin, data_mat, class_names = get_data_cond(class_type=class_type, sub_cond=sub_cond)
    X = data_mat.transpose()
    num_patients, num_genes = X.shape
    gene_names_short = [x.split('_')[0] for x in gene_names]

    shap_file = os.path.join(out_folder, 'shap_all_{}_{}_{}.npz'.format(method, no_zeros, suffix))
    loaded = np.load(shap_file, allow_pickle=True)
    y_pred = loaded['y_pred']
    y_true = loaded['y_true']
    gene_names_unique = loaded['gene_names_unique']
    feature_importances_all = loaded['feature_importances_all']
    shap_all = loaded['shap_all']   # num_sub * num_classes * num_genes
    # shap_all = np.squeeze(shap_all)
    coef_all = loaded['coef_all']

    import pandas as pd
    patientIDs = np.arange(num_patients)
    X_pd = pd.DataFrame(X, index=patientIDs, columns=gene_names_short)
    class_range = range(num_classes) if num_classes > 2 else range(1)
    if method==METHOD_XGB:
        # feature importance
        shap.summary_plot(feature_importances_all, X_pd, plot_size=(19.2, 9.28), plot_type='bar', show=False)
        plt.savefig(os.path.join(out_folder, 'feature_importance_{}_{}_{}.png'.format(method, no_zeros, suffix)), bbox='tight')
        plt.close()

        # most important genes by SHAP overall
        shap_abs = np.sum(np.abs(shap_all), axis=(0, 1))
        shap_abs_sorted_indices = np.argsort(shap_abs)
        gene_names_shap_sorted = np.flip(np.array(gene_names)[shap_abs_sorted_indices])
        gene_names_shap_sorted_file = os.path.join(out_folder, 'genes_shap_sorted.csv')
        np.savetxt(gene_names_shap_sorted_file, gene_names_shap_sorted, fmt='%s')

        for idx in class_range:
            if num_classes>2:
                out_folder_visual = os.path.join(out_folder, class_names[idx])
            else:
                out_folder_visual = out_folder
            if not os.path.isdir(out_folder_visual):
                os.makedirs(out_folder_visual)

            shap.summary_plot(shap_all[:, idx, :], X_pd, plot_type='bar', plot_size=(19.2, 9.28), show=False)
            plt.savefig(os.path.join(out_folder_visual, 'shap_summary_{}_{}_{}.png'.format(method, no_zeros, suffix)), bbox='tight')
            plt.close()

            shap.summary_plot(shap_all[:, idx, :], X_pd, plot_size=(19.2, 9.28), show=False)
            plt.savefig(os.path.join(out_folder_visual, 'shap_summary_scatter_{}_{}_{}.png'.format(method, no_zeros, suffix)), bbox='tight')
            plt.close()

            # most important genes by SHAP for class
            shap_abs = np.sum(np.abs(shap_all[:, idx, :]), axis=0)
            shap_abs_sorted_indices = np.argsort(shap_abs)
            # np.array(gene_names)[shap_abs_sorted_indices[-10:]]
            gene_names_shap_sorted = np.flip(np.array(gene_names)[shap_abs_sorted_indices])
            gene_names_shap_sorted_file = os.path.join(out_folder_visual, 'genes_shap_sorted.csv')
            np.savetxt(gene_names_shap_sorted_file, gene_names_shap_sorted, fmt='%s')
    elif method==METHOD_LOGISTIC:
        # most important genes by regression coefficients overall
        coef_abs = np.sum(np.abs(coef_all), axis=(0, 1))
        coef_abs_sorted_indices = np.argsort(coef_abs)
        gene_names_coef_sorted = np.flip(np.array(gene_names)[coef_abs_sorted_indices])
        gene_names_coef_sorted_file = os.path.join(out_folder, 'genes_coef_sorted.csv')
        np.savetxt(gene_names_coef_sorted_file, gene_names_coef_sorted, fmt='%s')

        # coeff importance
        # shap.summary_plot(coef_all[:,0,:], X_pd, plot_size=(19.2, 9.28), plot_type='bar', show=False)
        shap.summary_plot(np.sum(np.abs(coef_all), axis=(1)), X_pd, plot_size=(19.2, 9.28), plot_type='bar', show=False)
        plt.xlabel('Absolute Coefficients')
        plt.savefig(os.path.join(out_folder, 'coeff_importance_{}_{}_{}.png'.format(method, no_zeros, suffix)), bbox='tight')
        plt.close()

        for idx in class_range:
            if num_classes>2:
                out_folder_visual = os.path.join(out_folder, class_names[idx])
            else:
                out_folder_visual = out_folder
            if not os.path.isdir(out_folder_visual):
                os.makedirs(out_folder_visual)

            shap.summary_plot(coef_all[:, idx, :], X_pd, plot_size=(19.2, 9.28), show=False)
            plt.xlabel('Absolute Coefficients')
            plt.savefig(os.path.join(out_folder_visual, 'coef_summary_scatter_{}_{}_{}.png'.format(method, no_zeros, suffix)), bbox='tight')
            plt.close()

            shap.summary_plot(coef_all[:, idx, :], X_pd, plot_type='bar', plot_size=(19.2, 9.28), show=False)
            plt.xlabel('Absolute Coefficients')
            plt.savefig(os.path.join(out_folder_visual, 'coef_summary_{}_{}_{}.png'.format(method, no_zeros, suffix)), bbox='tight')
            plt.close()

            # most important genes by regression coefficients by class
            if num_classes>2:
                coef_abs = np.sum(np.abs(coef_all[:, idx, :]), axis=(0, 1))
                coef_abs_sorted_indices = np.argsort(coef_abs)
                gene_names_coef_sorted = np.flip(np.array(gene_names)[coef_abs_sorted_indices])
                gene_names_coef_sorted_file = os.path.join(out_folder_visual, 'genes_coef_sorted.csv')
                np.savetxt(gene_names_coef_sorted_file, gene_names_coef_sorted, fmt='%s')
    return


def get_gene_names(data_folder='./data'):
    gene_names_file = os.path.join(data_folder, 'gene_names_readable.csv')
    if os.path.isfile(gene_names_file):
        gene_names = np.loadtxt(gene_names_file, dtype=str)
        return gene_names

    gene_names, data_mat_valid, conditions, sex = get_data(data_folder)
    gene_names_list = list(gene_names)
    gene_names_adj = [x.split('.')[0] for x in gene_names]
    gene_names_readable = get_gene_disp_names(gene_names_adj)
    np.savetxt(gene_names_file, gene_names_readable, fmt='%s')
    return gene_names_readable


def parse_info_file(folder="data/data_20220321", file="$$ALLSAMPLESPREADSHEET.csv", sep=","):
    info_path = os.path.join(folder, file)
    info_dict = {}

    with open(info_path, 'r', encoding='latin-1') as fin:
        counter = 0
        for l in fin:
            counter +=1

            l_toks = l.rstrip().split(sep)
            if counter==1:
                header= l_toks
            else:
                cur_dict = dict(zip(header, l_toks))
                key = "{}-{}".format(cur_dict["SortSeq #"], cur_dict["Mouse"])
                info_dict[key] = cur_dict
    fin.close()
    return info_dict


def parse_rpkm_file(folder="data/data_20220321", file="rpkm-SS8-16FullDATA.txt", sep="\t"):
    info_dict = parse_info_file()

    fpath = os.path.join(folder, file)

    sample_info_dict = {}
    cond_sex_dict = {}
    cond_id_dict = {}
    sample_info_id_list = []
    gene_names = []
    gene_rpkm = []
    with open(fpath, 'r') as fin:
        counter = 0
        for l in fin:
            counter +=1

            l_toks = l.rstrip().split(sep)
            if counter==1:
                header = l_toks
                gene_names = header[2:]
                print(header)
            else:
                cur_sample = l_toks[0]
                num_alignments = int(l_toks[1])
                sample_info_toks = cur_sample.split('-')
                sample_info_id = '-'.join(sample_info_toks[:2]).replace(".fastqsanger", "")
                if len(sample_info_toks)<4:     # fastqsanger - not clear what they are
                    # sex = "M"
                    # condition_class = "uPMU"
                    # condition_details = "uPMU-D2"
                    # continue    # SS16 not complete
                    ## get info
                    if "SS16" in sample_info_id:
                        sample_info_id = '-'.join(sample_info_toks[:3]).replace(".fastqsanger", "")
                    key = sample_info_id
                    info_data = info_dict[key]
                    sex = info_data["Sex"][0]
                    if info_data["Model"] in ["Naïve", "Naive"]:
                        condition_class = "Naive"
                        cond_overall = "Naive"
                    else:
                        if "SS16" in sample_info_id:
                            condition_class = "".join([info_data["Model"], info_data["Timepoint"], ])
                        else:
                            condition_class = "".join([info_data["Model"], info_data["Timepoint"], info_data["Inj/Contra"]])
                        cond_overall = info_data["Model"]
                    condition_details = condition_class
                else:
                    sex = sample_info_toks[2]
                    condition_class = sample_info_toks[3]
                    condition_details = '-'.join(sample_info_toks[4:])
                    cond_overall = sample_info_toks[4]
                if condition_class not in cond_sex_dict:
                    cond_sex_dict[condition_class] = []
                cond_sex_dict[condition_class].append(sex)

                if condition_class not in cond_id_dict:
                    cond_id_dict[condition_class] = []
                cond_id_dict[condition_class].append(sample_info_id)
                sample_info_dict[sample_info_id] = {"num_alignments":num_alignments, "sex":sex, "cond_group":cond_overall,
                                                    "cond":condition_class, "details":condition_details}

                # output data
                if (condition_class=='Naive' and sex=='F'):   # skip
                    continue
                sample_info_id_list.append(sample_info_id)
                gene_rpkm.append(l_toks[2:])

    ## demo check
    for cond, data in cond_sex_dict.items():
        print(cond, data)

    # Sex sanity check
    print([sample_info_dict[x]['sex'] for x in sample_info_id_list if sample_info_dict[x]['cond_group'] in ['Naive', 'PMU', 'uPMU', 'EIU'] ])
    # main classes vs sub-groups
    return sample_info_id_list, sample_info_dict, gene_names, np.array(gene_rpkm).astype(np.float32)


def get_PMU_EIU_data(sub_cond):
    sample_info_id_list, sample_info_dict, gene_names, gene_rpkm = parse_rpkm_file()
    conditions_str = [sample_info_dict[x]["cond"] for x in sample_info_id_list]

    if sub_cond == 'All':  # EIU and PMU vs Naive
        # cond_indices = [idx for idx, x in enumerate(conditions_str) if 'EIU' in x or 'Naive' in x or ('PMU' in x and 'uPMU' in x)]
        cond_indices = [idx for idx, x in enumerate(conditions_str) if 'EIU' in x or 'Naive' in x or 'PMU' in x]
    elif sub_cond == 'EIU':
        cond_indices = [idx for idx, x in enumerate(conditions_str) if 'EIU' in x or 'Naive' in x]
    elif sub_cond == 'PMU':
        cond_indices = [idx for idx, x in enumerate(conditions_str) if 'PMU' in x or 'Naive' in x]
    elif sub_cond == 'uPMU':
        cond_indices = [idx for idx, x in enumerate(conditions_str) if 'uPMU' in x or 'Naive' in x]
    elif sub_cond == 'uPMUD1_vs_EIU18':
        cond_indices = [idx for idx, x in enumerate(conditions_str) if 'uPMUD1Inj'==x or 'EIU18hInj'==x]
    elif sub_cond == 'uPMUD1_vs_EIU18_vs_Naive':
        cond_indices = [idx for idx, x in enumerate(conditions_str) if 'uPMUD1Inj'==x or 'EIU18hInj'==x or 'Naive' in x]
    elif sub_cond == 'uPMUD1_vs_PMUD1':
        cond_indices = [idx for idx, x in enumerate(conditions_str) if 'uPMUD1Inj'==x or 'PMUD1'==x]
    elif sub_cond == 'uPMUD1_vs_PMUD1_vs_Naive':
        cond_indices = [idx for idx, x in enumerate(conditions_str) if 'uPMUD1Inj'==x or 'PMUD1'==x or 'Naive' in x]
    elif sub_cond == 'uPMUD1_vs_EIU18_vs_PMUD1_vs_Naive':
        cond_indices = [idx for idx, x in enumerate(conditions_str) if 'uPMUD1Inj'==x or 'EIU18hInj'==x or 'PMUD1'==x or 'Naive' in x]
    elif sub_cond == 'PMUD7_vs_Naive':
        cond_indices = [idx for idx, x in enumerate(conditions_str) if 'PMUD7'==x or 'Naive' in x]
    elif sub_cond == 'PMUD4_vs_Naive':
        cond_indices = [idx for idx, x in enumerate(conditions_str) if 'PMUD4' in x or 'Naive' in x]
    elif sub_cond == 'PMUD1_vs_Naive':
        cond_indices = [idx for idx, x in enumerate(conditions_str) if 'PMUD1' in x or 'Naive' in x]
    elif sub_cond == 'PMU_All_vs_Naive':
        cond_indices = [idx for idx, x in enumerate(conditions_str) if 'PMUD1'==x or 'PMUD2'==x or 'PMUD4'==x or 'PMUD7'==x or 'PMUD28'==x or 'Naive' in x]

    patientIDs = np.array(sample_info_id_list)[cond_indices]
    conditions_str_filtered = list(np.array(conditions_str)[cond_indices])
    unique_conditions = list(sorted(np.unique(conditions_str_filtered)))
    num_classes = len(unique_conditions)

    conditions_bin = [unique_conditions.index(x) for x in conditions_str_filtered]
    if "Naive" in unique_conditions:
        naive_index = unique_conditions.index('Naive')
        conditions_bin = np.array(conditions_bin)
        conditions_bin[conditions_bin == naive_index] = -1
        conditions_bin[np.array(conditions_bin) > naive_index] -= 1
        conditions_bin += 1  # Naive =0

    # alias and format data
    X = gene_rpkm[cond_indices, :]  # N * num_genes
    y = np.array(conditions_bin)  # N * 1

    print(sub_cond, X.shape, len(y), unique_conditions, np.unique(conditions_bin))
    return X, y, patientIDs, num_classes, gene_names, unique_conditions


def predict_PMU_EIU(sub_cond, methods=[METHOD_XGB, METHOD_LOGISTIC], **kwargs):  # predict 8 classes
    X, y, patientIDs, num_classes, gene_names, unique_conditions = get_PMU_EIU_data(sub_cond)

    # ==========================================
    print("\n" + "="*50)
    print(f"DATA LOADED FOR: {sub_cond}")
    print(f"TOTAL MICE: {X.shape[0]}")
    print(f"TOTAL GENES: {X.shape[1]}")
    print("="*50 + "\n")
    # ==========================================


    # visualise
    ### THIS IS WHERE YOU PICK BETWEEN 5-FOLD AND LOO
    num_folds = -1  # LOO
    # num_folds = 5
    for method in methods:
        out_folder = 'results{}_{}_k{}'.format(sub_cond, method, num_classes)
        results = data_runner_new(method, X, y, patientIDs, gene_names, out_folder=out_folder, no_zeros=False,
                                  num_folds=num_folds, run_num=0, **kwargs)
    return


def visualise_PMU_EIU(sub_cond='All', methods=[METHOD_XGB, METHOD_LOGISTIC]):
    X, y, patientIDs, num_classes, gene_names, unique_conditions = get_PMU_EIU_data(sub_cond)

    removed_naive = False
    if "Naive" in unique_conditions:
        unique_conditions.remove('Naive')
        removed_naive = True

    for method in methods:
        res_folder = 'results{}_{}_k{}'.format(sub_cond, method, num_classes)
        res_file_path = os.path.join(res_folder, 'shap_all_{}_False_0.npz'.format(method))
        loaded = np.load(res_file_path, allow_pickle=True)
        y_pred = loaded['y_pred']
        y_true = loaded['y_true']
        gene_names_unique = loaded['gene_names_unique']
        feature_importances_all = loaded['feature_importances_all']
        shap_all = loaded['shap_all']  # num_sub * num_classes * num_genes
        coef_all = loaded['coef_all']

        if removed_naive:
            class_labels = np.array(['Naive'] + unique_conditions)
        else:
            class_labels = np.array(unique_conditions)
        class_labels_ordered = np.array(["Naive",
                                         "EIU4hContra", "EIU18hContra", "EIU4hInj", "EIU18hInj", "EIU2wInj",
                                         "PMUD1", "PMUD2", "PMUD4", "PMUD7", "PMUD28",
                                         "uPMUD1Inj", "uPMUD2Inj"])

        # This combines the 5 separate folds into one long list so the plotter can read it
        y_true_flat = np.concatenate(y_true) if isinstance(y_true[0], (list, np.ndarray)) else y_true
        y_pred_flat = np.concatenate(y_pred) if isinstance(y_pred[0], (list, np.ndarray)) else y_pred

        y_true_labels = [class_labels[int(x)] for x in y_true_flat]
        y_pred_labels = [class_labels[int(x)] for x in y_pred_flat]
        if sub_cond=="All":
            make_confusion_plot(y_true_labels, y_pred_labels, class_labels_ordered)  # individual
        else:
            make_confusion_plot(y_true_labels, y_pred_labels, class_labels)  # individual
        conf_plot_path = os.path.join(res_folder, 'conf_plot.png')
        plt.savefig(conf_plot_path, bbox='tight')
        plt.close()

        # top genes
        out_folder = res_folder
        X_pd = pd.DataFrame(X, index=patientIDs, columns=gene_names)
        no_zeros = False
        suffix = 0
        if method == METHOD_XGB:
            # feature importance
            shap.summary_plot(feature_importances_all, X_pd, plot_size=(19.2, 9.28), plot_type='bar', show=False)
            plt.savefig(os.path.join(out_folder, 'feature_importance_{}_{}_{}.png'.format(method, no_zeros, suffix)),
                        bbox='tight')
            plt.close()

            # most important genes by SHAP overall
            shap_abs = np.sum(np.abs(shap_all), axis=(0, 1))
            shap_abs_sorted_indices = np.argsort(shap_abs)
            gene_names_shap_sorted = np.flip(np.array(gene_names)[shap_abs_sorted_indices])
            gene_names_shap_sorted_file = os.path.join(out_folder, 'genes_shap_sorted.csv')
            np.savetxt(gene_names_shap_sorted_file, gene_names_shap_sorted, fmt='%s')
        elif method == METHOD_LOGISTIC:
            # most important genes by regression coefficients overall
            coef_abs = np.sum(np.abs(coef_all), axis=(0, 1))
            coef_abs_sorted_indices = np.argsort(coef_abs)
            gene_names_coef_sorted = np.flip(np.array(gene_names)[coef_abs_sorted_indices])
            gene_names_coef_sorted_file = os.path.join(out_folder, 'genes_coef_sorted.csv')
            np.savetxt(gene_names_coef_sorted_file, gene_names_coef_sorted, fmt='%s')

            # coeff importance
            # shap.summary_plot(coef_all[:,0,:], X_pd, plot_size=(19.2, 9.28), plot_type='bar', show=False)
            shap.summary_plot(np.sum(np.abs(coef_all), axis=(1)), X_pd, plot_size=(19.2, 9.28), plot_type='bar', show=False)
            plt.xlabel('Absolute Coefficients')
            plt.savefig(os.path.join(out_folder, 'coeff_importance_{}_{}_{}.png'.format(method, no_zeros, suffix)), bbox='tight')
            plt.close()

            import seaborn as sns
            top_indices = coef_abs_sorted_indices[-20:]
            top_gene_names = gene_names_coef_sorted[:20]
            top_genes_data = X[:, top_indices]
            my_dat = pd.DataFrame({})
            for idx, top_gene in enumerate(top_gene_names):
                for jdx in range(len(y_true_labels)):
                    cur_label = y_true_labels[jdx][0]
                    df2 = {"gene":top_gene, "rpkm":top_genes_data[jdx, idx], "label":cur_label}
                    my_dat = my_dat.append(df2, ignore_index=True)
            g = sns.catplot(x="gene", y="rpkm", hue="label",  data=my_dat, kind="box", height=10, aspect=1.5);
            g.set_xticklabels(rotation=60)
            g.savefig(os.path.join(out_folder, 'top_gene_rpkm_{}_{}_{}.png'.format(method, no_zeros, suffix)))
        # umap - see alz-rna-seq code

    return


if __name__ == '__main__':
    # methods = [METHOD_XGB]
    methods = [METHOD_LOGISTIC]
    
    sub_conds = ['PMUD4_vs_Naive']
    # sub_conds = ['PMU']
    
    # run the baseline prediction and generate the graphs
    for sub_cond in sub_conds:
        print(f"Running Baseline for {sub_cond}...")
        predict_PMU_EIU(sub_cond=sub_cond, methods=methods)
        visualise_PMU_EIU(sub_cond=sub_cond, methods=methods)
