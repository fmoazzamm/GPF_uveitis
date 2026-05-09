import matplotlib.pyplot as plt
import shap
import numpy as np
import pandas as pd
import os
import seaborn as sns
from models import METHOD_XGB


def visualise_class_top_vars(method_perm_weights, num_targets, target_names, feature_names, topN=10):
    # just a different way of viewing what samples are being drawn from population
    # treat as num_runs * single model (LOO)
    method_perm_weights = np.array(method_perm_weights)
    for c_idx in range(num_targets):
        plt.figure(c_idx, figsize=(19.2, 9.28))
        plt.clf()
        plt.hist(np.nanmean(np.exp(method_perm_weights[:,:,c_idx, :topN]), axis=1))
        plt.xlabel('Odds ratio')
        plt.ylabel('Frequency')
        plt.title('Odds ratio for predicting {}'.format(target_names[c_idx]))
        plt.grid()
        plt.legend(feature_names[:topN])

    # # treat as num_runs * LOO * model
    # for c_idx in range(num_targets):
    #     plt.figure(c_idx+10, figsize=(19.2, 9.28))
    #     plt.clf()
    #     plt.hist(np.exp(method_perm_weights[:, :, c_idx, :topN]).reshape((-1, np.min(len(feature_names), topN))))
    #     plt.xlabel('Odds ratio')
    #     plt.ylabel('Frequency')
    #     plt.title('Odds ratio for predicting {}'.format(target_names[c_idx]))
    #     plt.grid()
    #     plt.legend(feature_names[:topN])

    return


def visualise_pvalues(pvalues_sorted, sampled_genes_sorted, genes_of_interest_dict, num_genes, log_scale=1, fig_num=1,
                      fontsize=16, fontweight='bold'):
    num_samples = len(pvalues_sorted)

    from matplotlib import pyplot as plt
    # plt.rcParams.update({'font.size': fontsize, 'font.weight': fontweight})

    # fig = plt.figure(fig_num, figsize=(19.2, 9.28))
    fig, ax = plt.subplots(figsize=(19.2, 9.28))  # create a new figure with a default 111 subplot
    # plt.clf()  # breaks inset
    ax.plot(pvalues_sorted, (np.array(range(num_samples))+1) / num_samples)
    plt.title('pvalue vs cumulative percentage of genes', fontsize=fontsize, fontweight=fontweight)
    ax.grid()
    if log_scale:
        plt.xscale('log')
        plt.xlabel('pvalue log-scale', fontsize=fontsize, fontweight=fontweight)
        plt.yscale('log')
        plt.ylabel('Cumulative percentage of genes log-scale', fontsize=fontsize, fontweight=fontweight)
    else:
        plt.xlabel('pvalue', fontsize=fontsize, fontweight=fontweight)
        plt.ylabel('Cumulative percentage of genes', fontsize=fontsize, fontweight=fontweight)

    # bonferroni line
    # plt.xlim([10 ** -6, 1])
    bonf_val = 0.05/num_genes
    text_y_val=5/num_samples
    ax.axvline(bonf_val, linestyle='--', color='red')
    ax.text(bonf_val, text_y_val, 'Bonferroni', fontsize=fontsize, fontweight=fontweight, rotation=90)

    # overlay genes of interest
    for key, key_res in genes_of_interest_dict.items():
        x_val = key_res[1]
        ax.axvline(x_val)
        ax.text(x=x_val, y=text_y_val, s=key.replace('"', ''), fontsize=fontsize, fontweight=fontweight, rotation=90, color='green')

    # # num_zoomed
    # num_zoomed = 20
    # for idx in range(num_zoomed):
    #     plt.text(pvalues_sorted[idx], (idx+1)/num_samples, sampled_genes_sorted[idx], color='blue', rotation=90)

        # inset of top N pvalues
    from mpl_toolkits.axes_grid1.inset_locator import zoomed_inset_axes, mark_inset
    from mpl_toolkits.axes_grid1.anchored_artists import AnchoredSizeBar
    axins = zoomed_inset_axes(ax, zoom=2, loc='upper left')
    # axins.plot(pvalues_sorted, (np.array(range(num_samples))+1) / num_samples)
    num_zoomed = 20
    axins.plot(pvalues_sorted[:num_zoomed], (np.array(range(num_zoomed))+1) / num_samples)
    axins.set_xlim([np.min(pvalues_sorted[:num_zoomed]), np.max(pvalues_sorted[:num_zoomed])]) # apply the x-limits
    axins.set_ylim([1/num_samples, num_zoomed/num_samples]) # apply the y-limits
    if log_scale:
        plt.xscale('log')
        plt.yscale('log')
    plt.yticks(visible=False)
    plt.xticks(visible=False)
    for idx in range(num_zoomed):
        axins.text(pvalues_sorted[idx], (idx+1)/num_samples, sampled_genes_sorted[idx].replace('"', ''),
                   rotation=90, color='blue', fontsize=10, fontweight='normal')
    mark_inset(ax, axins, loc1=2, loc2=4, fc="none", ec="0.5")

    return


def visualise_shap(out_folder, gene_names_unique, method=METHOD_XGB, no_zeros=True):
    shap_file = os.path.join(out_folder, 'shap_all_{}_{}.npy'.format(method, no_zeros))
    shap_all = np.load(shap_file)
    data_file = os.path.join(out_folder, 'data_shuffled_{}_{}.npy'.format(method, no_zeros))
    X = np.load(data_file)
    patient_file = os.path.join(out_folder, 'data_shuffled_{}_{}.npy'.format(method, no_zeros))
    patientIDs = np.load(patient_file)

    X_pd = pd.DataFrame(X, index=patientIDs, columns=gene_names_unique)  # X and patientIds already in correct order

    plt_indices = [0]
    for plt_idx in plt_indices:
        plt.figure(100, figsize=(19.2, 9.28))
        plt.clf()
        shap.summary_plot(shap_all[:, plt_idx, :], X_pd, plot_type='bar')
        plt.savefig(os.path.join(out_folder, 'shap_summary_{}_{}_{}.png'.format(method, no_zeros, plt_idx)),
                    bbox='tight')
        plt.close()
        plt.figure(101, figsize=(19.2, 9.28))
        plt.clf()
        shap.summary_plot(shap_all[:, plt_idx, :], X_pd)
        plt.savefig(os.path.join(out_folder, 'shap_summary_scatter_{}_{}_{}.png'.format(method, no_zeros, plt_idx)),
                    bbox='tight')
        plt.close()

        probas_all = np.array(probas_all)
        Y_true = Y  # in leave-1-out, 1st element of data is test
        Y_hat = np.round(probas_all)
        print(np.sum(Y_true == Y_hat))
        tp_indices = np.nonzero(
            np.logical_and(Y_true == Y_hat, Y_true == 1))  # X and patientIds already in correct order
        plt.figure(102, figsize=(19.2, 9.28))
        plt.clf()
        shap.summary_plot(shap_all[tp_indices[0], plt_idx, :], X_pd.iloc[tp_indices[0], :], plot_type='bar')
        plt.savefig(os.path.join(out_folder, 'shap_summary_tp_{}_{}_{}.png'.format(method, no_zeros, plt_idx)),
                    bbox='tight')
        plt.close()
        plt.figure(103, figsize=(19.2, 9.28))
        plt.clf()
        shap.summary_plot(shap_all[tp_indices[0], plt_idx, :], X_pd.iloc[tp_indices[0], :])
        plt.savefig(os.path.join(out_folder, 'shap_summary_scatter_tp_{}_{}_{}.png'.format(method, no_zeros, plt_idx)),
                    bbox='tight')
        plt.close()

        plt.figure(104, figsize=(19.2, 9.28))
        plt.clf()
        fp_indices = np.nonzero(np.logical_and(Y_true != Y_hat, Y_hat == 1))
        shap.summary_plot(shap_all[fp_indices[0], plt_idx, :], X_pd.iloc[fp_indices[0], :], plot_type='bar')
        plt.savefig(os.path.join(out_folder, 'shap_summary_fp_{}_{}_{}.png'.format(method, no_zeros, plt_idx)),
                    bbox='tight')
        plt.close()
        plt.figure(105, figsize=(19.2, 9.28))
        plt.clf()
        shap.summary_plot(shap_all[fp_indices[0], plt_idx, :], X_pd.iloc[fp_indices[0], :])
        plt.savefig(os.path.join(out_folder, 'shap_summary_scatter_fp_{}_{}_{}.png'.format(method, no_zeros, plt_idx)),
                    bbox='tight')
        plt.close()

        plt.figure(106, figsize=(19.2, 9.28))
        plt.clf()
        fn_indices = np.nonzero(np.logical_and(Y_true != Y_hat, Y_hat == 0))
        shap.summary_plot(shap_all[fn_indices[0], plt_idx, :], X_pd.iloc[fn_indices[0], :], plot_type='bar')
        plt.savefig(os.path.join(out_folder, 'shap_summary_fn_{}_{}_{}.png'.format(method, no_zeros, plt_idx)),
                    bbox='tight')
        plt.close()
        plt.figure(107, figsize=(19.2, 9.28))
        plt.clf()
        shap.summary_plot(shap_all[fn_indices[0], plt_idx, :], X_pd.iloc[fn_indices[0], :])
        plt.savefig(os.path.join(out_folder, 'shap_summary_scatter_fn_{}_{}_{}.png'.format(method, no_zeros, plt_idx)),
                    bbox='tight')
        plt.close()

        tn_indices = np.nonzero(
            np.logical_and(Y_true == Y_hat, Y_true == 0))  # X and patientIds already in correct order
        plt.figure(108, figsize=(19.2, 9.28))
        plt.clf()
        shap.summary_plot(shap_all[tn_indices[0], plt_idx, :], X_pd.iloc[tn_indices[0], :], plot_type='bar')
        plt.savefig(os.path.join(out_folder, 'shap_summary_tn_{}_{}_{}.png'.format(method, no_zeros, plt_idx)),
                    bbox='tight')
        plt.close()
        plt.figure(109, figsize=(19.2, 9.28))
        plt.clf()
        shap.summary_plot(shap_all[tn_indices[0], plt_idx, :], X_pd.iloc[tn_indices[0], :])
        plt.savefig(os.path.join(out_folder, 'shap_summary_scatter_tn_{}_{}_{}.png'.format(method, no_zeros, plt_idx)),
                    bbox='tight')
        plt.close()

        alz_pos_indices = np.nonzero(Y_true == 1)
        plt.figure(110, figsize=(19.2, 9.28))
        plt.clf()
        shap.summary_plot(shap_all[alz_pos_indices[0], plt_idx, :], X_pd.iloc[alz_pos_indices[0], :], plot_type='bar')
        plt.savefig(os.path.join(out_folder, 'shap_summary_alz+_{}_{}_{}.png'.format(method, no_zeros, plt_idx)),
                    bbox='tight')
        plt.close()
        plt.figure(111, figsize=(19.2, 9.28))
        plt.clf()
        shap.summary_plot(shap_all[alz_pos_indices[0], plt_idx, :], X_pd.iloc[alz_pos_indices[0], :])
        plt.savefig(
            os.path.join(out_folder, 'shap_summary_scatter_alz+_{}_{}_{}.png'.format(method, no_zeros, plt_idx)),
            bbox='tight')
        plt.close()

        alz_neg_indices = np.nonzero(Y_true == 0)
        plt.figure(110, figsize=(19.2, 9.28))
        plt.clf()
        shap.summary_plot(shap_all[alz_neg_indices[0], plt_idx, :], X_pd.iloc[alz_neg_indices[0], :], plot_type='bar')
        plt.savefig(os.path.join(out_folder, 'shap_summary_alz-_{}_{}_{}.png'.format(method, no_zeros, plt_idx)),
                    bbox='tight')
        plt.close()
        plt.figure(111, figsize=(19.2, 9.28))
        plt.clf()
        shap.summary_plot(shap_all[alz_neg_indices[0], plt_idx, :], X_pd.iloc[alz_neg_indices[0], :])
        plt.savefig(
            os.path.join(out_folder, 'shap_summary_scatter_alz-_{}_{}_{}.png'.format(method, no_zeros, plt_idx)),
            bbox='tight')
        plt.close()
    return


def draw_plot(data, offset, box_width, edge_color, fill_color):
    pos = np.arange(data.shape[1])+offset
    bp = plt.boxplot(data, positions=pos, widths=box_width, patch_artist=True, manage_xticks=False)
    for element in ['boxes', 'whiskers', 'fliers', 'medians', 'caps']:
        plt.setp(bp[element], color=edge_color)
    for patch in bp['boxes']:
        patch.set(facecolor=fill_color)
    return


def my_heatmap(data, cmap='Blues_r', fig_num=100, figsize=(9.28, 9.28)):
    from matplotlib.colors import LogNorm
    import seaborn as sns
    sns.color_palette(cmap)
    # fig = plt.figure(fig_num, figsize=figsize)
    fig = plt.figure(fig_num)
    plt.clf()
    sns.heatmap(data, cmap=cmap, cbar=True, norm=LogNorm(vmin=data.min(), vmax=data.max()))
    # sns.heatmap(data, cmap=cmap, cbar=True, cbar_kws=dict(use_gridspec=False,location="top"))
    # plt.xticks([])
    # plt.yticks([])
    plt.axes().set_aspect('equal', 'datalim')
    return fig