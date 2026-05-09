import json, random, os, sys
import numpy as np
import pandas as pd
import xgboost
import shap
from sklearn import metrics
from sklearn.model_selection import KFold, LeaveOneOut, GroupKFold
from sklearn.model_selection import cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, plot_confusion_matrix
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression, LinearRegression, Lasso
from scipy import interp, sparse

import matplotlib.pyplot as plt
from utils import get_gene_info, permute_data

METHOD_SVM = 'SVM'
METHOD_RF = 'RF'
METHOD_XGB = 'XGB'
METHOD_REGRESS = 'regress'
METHOD_LOGISTIC = 'logistic'
METHOD_XGB_REGRESS = 'XGB_regress'
METHOD_XGB_REGRESS_LIN = 'XGB_regress_lin'
METHOD_LASSO = 'lasso'


###
def make_model(method, **kwargs):
    if method == METHOD_RF:
        # model = RandomForestClassifier(n_estimators=num_trees, max_depth=tree_depth, n_jobs=5)
        model = RandomForestClassifier(n_jobs=5, **kwargs)
    elif method == METHOD_SVM:
        model = SVC(probability=True)
    elif method == METHOD_XGB:
        model = xgboost.XGBClassifier(**kwargs)
    elif method==METHOD_LOGISTIC:   # multi_class='auto' -> ovr if binary data else multinomial
        # https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html
        # model = LogisticRegression(penalty='l2', dual=False, verbose=1)
        model = LogisticRegression(penalty='l2', dual=False, verbose=1, max_iter=1000, fit_intercept=False)
    elif method==METHOD_REGRESS:
        model = LinearRegression(fit_intercept=False, normalize=False, **kwargs)
    else:
        print('unsupported model:', method)
        sys.exit(-1)
    return model


# use groups to split related data
# you can modify results to report other metrics such as kappa or MSE etc
def fit_model(model, X, y, cv_fold=5, groups=None):
    if groups is not None:
        results = cross_val_score(model, X, y, groups=groups, cv=cv_fold)
    else:
        results = cross_val_score(model, X, y, groups=groups, cv=cv_fold)
    return results


def data_runner_new(method, X, Y, patientIDs, gene_names_unique, out_folder='results', no_zeros=True, num_folds=5, run_num=None, **kwargs):
    print('running ', out_folder, run_num)
    if not os.path.isdir(out_folder):
        print('making ', out_folder)
        os.makedirs(out_folder)

    model = make_model(method, **kwargs)
    [num_patients, num_genes] = X.shape
    patient_classes = np.unique(Y)
    num_classes = len(patient_classes)
    if num_folds==-1:   # this is leave-1-out
        num_splits = num_patients
    else:
        num_splits = num_folds

    # kfold = KFold(n_splits=num_splits)
    if patientIDs is None:  # create fake groups
        patientIDs = np.arange(num_patients)
    kfold = GroupKFold(n_splits=num_splits)

    # # if nonzero, SVM and RF dont work with nans!
    # model = make_model(method, **kwargs)

    print('before run_metrics; k={}'.format(kfold))
    test_all, probas_all, test_indices, y_true, y_pred = [], [], [], [], []
    shap_all, coef_all, feature_importances_all = [], [], []
    idx = 0
    for (train, test) in kfold.split(X, Y, patientIDs):
        print('in  run_metrics; idx={}'.format(idx))

        if 'logistic' in method:
            X_sparse_train = sparse.csc_matrix(X[train])
            X_sparse_test = sparse.csc_matrix(X[test])
            model.fit(X_sparse_train , Y[train])
            coef = model.coef_
            coef_all.append(coef)
        else:
            model.fit(X[train], Y[train])
            if 'XGB' in method:
                feature_importances_all.append(model.feature_importances_)
            elif method in [METHOD_REGRESS, METHOD_LASSO]:
                coef = model.coef_
                coef_all.append(coef)

        ## calc SHAP where appropriate
        X_pd = pd.DataFrame(X[test], index=patientIDs[test], columns=gene_names_unique)
        if 'logistic' in method:
            # explainer = shap.BruteForceExplainer(model.predict_proba, data=X[train])    # too slow!
            # https://github.com/slundberg/shap/blob/master/tests/explainers/test_kernel.py
            shap_values = []
            # if num_genes<200:  # otherwise breaks
            #     explainer = shap.KernelExplainer(model.predict_proba, data=X_sparse_train, nsamples=1000,
            #                                  link='logit', l2_reg="rank(3)")    # this seg faults
            #     shap_values = explainer.shap_values(sparse.csc_matrix(X_pd))
            # print('idx={}; shap_values.shape'.format(idx), len(shap_values), X_sparse_test.shape, X_pd.shape, sparse.csc_matrix(X_pd).shape)
        elif method==METHOD_SVM:    # do nothing
            shap_values = []
        elif method in [METHOD_REGRESS, METHOD_LASSO]:
            shap_values = []
        else:
            explainer = shap.TreeExplainer(model)
            shap_values = explainer.shap_values(X_pd)

        ## model fold stats
        expected_y = Y[test]
        predicted_y = model.predict(X[test])
        y_true.append(expected_y)
        y_pred.append(predicted_y)
        test_indices.append(test)
        # mse.append(np.nanmean((expected_y -predicted_y)**2))    # mean squared error (NOT root MSE)

        # # visualize the first prediction's explanation (use matplotlib=True to avoid Javascript)
        # shap.force_plot(explainer.expected_value, shap_values[0, :], X_pd.iloc[0, :], matplotlib=True)
        # plt.savefig(os.path.join(out_folder, 'shap_pID{}_t{}_p{}.png'.format(patientIDs[test], expected_y, predicted_y)), bbox='tight')
        # plt.close()
        shap_all.append(shap_values)
        idx +=1

    print('before shap_all; k={}'.format(kfold))
    if num_folds==-1:   # otherwise might not reshape properly
        if method in [METHOD_XGB, METHOD_XGB_REGRESS_LIN, METHOD_XGB_REGRESS, METHOD_LOGISTIC]:
            shap_all = np.reshape(np.array(shap_all), (num_splits, -1, num_genes))
        elif method==METHOD_RF:
            shap_all = np.reshape(np.array(shap_all), (num_splits, 2, -1))
    else:
        if method==METHOD_LOGISTIC:
            shap2 = np.zeros((0, num_classes, num_genes))
            # for x in shap_all:
            #     shap2 = np.vstack((shap2, np.transpose(np.array(x), axes=(1,0,2))))
            shap_all = shap2
        else:
            shap2 = np.zeros((0, num_genes))
            # for x in shap_all:
            #     shap2 = np.vstack((shap2, x))
            shap_all = shap2

    results = [np.sum(y_true[idx]==y_pred[idx])/len(y_true[idx]) for idx in range(num_splits)]
    print("Method={}; exp={}".format(method, run_num), "; Accuracy: %.2f%% (%.2f%%)"%(np.mean(results), np.std(results)))
    output_file = os.path.join(out_folder, 'cv_{}.txt'.format(num_splits))
    write_runner_results(out_folder, output_file, method, results, run_num)
    shap_file, data_file, patientIDs_file, patient_data_file = \
        construct_output_np_file_names(out_folder, method, no_zeros, run_num)
    print('saving ', out_folder, shap_file)
    # from metrics import compute_class_acc
    # temp = compute_class_acc(np.array(y_true), np.array(y_pred))
    np.savez_compressed(shap_file.replace('.npy', '.npz'), gene_names_unique=gene_names_unique,
                        y_true=y_true, y_pred=y_pred, coef_all=coef_all,
                        shap_all=shap_all, feature_importances_all=feature_importances_all)
    return results


def construct_output_np_file_names(out_folder, method, no_zeros, run_num):
    shap_file = os.path.join(out_folder, 'shap_all_{}_{}_{}.npy'.format(method, no_zeros, run_num))
    data_file = os.path.join(out_folder, 'data_shuffled_{}_{}_{}.npy'.format(method, no_zeros, run_num))
    patientIDs_file = os.path.join(out_folder, 'patientIDs_shuffled_{}_{}_{}.npy'.format(method, no_zeros, run_num))
    patient_data_file = os.path.join(out_folder, 'patient_data_shuffled_{}_{}_{}.npy'.format(method, no_zeros, run_num))
    return shap_file, data_file, patientIDs_file, patient_data_file


def write_runner_results(out_folder, output_file, method, results, run_num):
    with open(output_file, 'a') as fin:
        method_str = method
        if run_num is not None:
            method_str = run_num

        top1_acc = np.mean(results)
        top1_std = np.nanstd(results)
        vals = [method_str, out_folder, top1_acc*100, top1_std*100, ]
        fin.write('{}\n'.format(','.join([str(x) for x in vals])))
    fin.close()
    return


def data_permuter(X, y, permute_y, gene_names, gene_of_interest, permute_x_idx, permute_type,  gf=0.5):
    # control_indices, treated_indices for y
    control_indices = np.nonzero(y == 0)[0]
    treated_indices = np.nonzero(y != 0)[0]
    # model robustness
    if permute_y:
        y_prime = permute_data(y, control_indices, treated_indices, permute_type=permute_type, gradient_factor=gf)
    else:
        y_prime = y

    # variable robustness
    X_prime = X.copy()
    if permute_x_idx is not None:
        real_x_idx = list(gene_names).index(gene_of_interest)
        x = X[:, real_x_idx].copy()
        if permute_type=='noPerm':
            x
        else:
            if permute_type != 'all':
                y_classes = np.unique(y)
                perm_classes = y_classes
                permute_type_real = permute_type
                if 'intraStrict' in permute_type:
                    permute_cls_idx = int(permute_type.replace('intraStrict', ''))
                    perm_classes = [y_classes[permute_cls_idx]]
                    permute_type_real = 'intra'
                for y_class in perm_classes:
                    control_indices = np.nonzero(y == y_class)[0]
                    treated_indices = np.nonzero(y != y_class)[0]
                    x_prime = permute_data(x, control_indices, treated_indices, permute_type=permute_type_real,
                                           gradient_factor=gf)
                    x[control_indices] = x_prime[control_indices]
            elif permute_type=='all':   # control_indices, treated_indices do NOT matter for all!
                x = permute_data(x, control_indices, treated_indices, permute_type=permute_type)

        X_prime[:, real_x_idx] = x
    # print(np.array_equal(X_prime, X), np.array_equal(y_prime, y))
    return X_prime, y_prime


def class2label(Ys, labels):
    y_labels = []
    for idx, ys in enumerate(Ys):
        for y in ys:
            y_labels.append(labels[y])
    return y_labels


def make_confusion_plots(method=METHOD_XGB, num_classes=8, num_runs=100, condition_labels=None, class_labels_ordered=None):
    folder = 'permute_{}_k{}'.format(method, num_classes)
    sub_folders = [x for x in os.listdir(folder) if os.path.isdir(os.path.join(folder, x))]

    for f in sub_folders:
        for perm in ['noPerm', 'permall']:
            y_true_all = []
            y_pred_all = []
            true_runs = 0
            for idx in range(num_runs):
                fname = 'shap_all_{}_False_{}_{}.npz'.format(method, perm, idx)
                exp_path = os.path.join(folder, f, fname)
                if not os.path.isfile(exp_path):
                    continue
                true_runs +=1
                loaded = np.load(exp_path, allow_pickle=True)
                y_pred = loaded['y_pred']
                y_true = loaded['y_true']
                gene_names_unique = loaded['gene_names_unique']
                feature_importances_all = loaded['feature_importances_all']
                shap_all = loaded['shap_all']  # num_sub * num_classes * num_genes
                coef_all = loaded['coef_all']

                y_true_labels = class2label(y_true, condition_labels)
                y_pred_labels = class2label(y_pred, condition_labels)
                y_true_all += y_true_labels
                y_pred_all += y_pred_labels
                # make_confusion_plot(y_true_labels, y_pred_labels, class_labels_ordered) # individual
                # conf_plot_path = os.path.join(folder, f, 'conf_plot_{}_{}.png'.format(perm, idx))
                # plt.savefig(conf_plot_path, bbox='tight')
            make_confusion_plot(y_true_all, y_pred_all, class_labels_ordered, sample_weight=[1/true_runs]*len(y_true_all))  # overall
            conf_plot_path = os.path.join(folder, f, 'conf_plot_{}.png'.format(perm))
            plt.savefig(conf_plot_path, bbox='tight')
            plt.close()
    return


def make_confusion_plot(y_true_labels, y_pred_labels, class_labels_ordered, sample_weight=None):
    c_c = confusion_matrix(y_true_labels, y_pred_labels, labels=class_labels_ordered, sample_weight=sample_weight)
    cd_c = ConfusionMatrixDisplay(c_c, display_labels=class_labels_ordered)
    fig, ax = plt.subplots(figsize=(12, 12))
    cd_c.plot(ax=ax)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=60)
    # fig, ax = plot_confusion_matrix(y_true=y_true_labels, x=y_pred_labels, labels=class_labels_ordered, ax=ax)
    return
