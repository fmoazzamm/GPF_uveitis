import os, io, html, json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from data_explore import get_data_cond, METHOD_LOGISTIC, METHOD_XGB, get_PMU_EIU_data
from utils import MyEncoder


def volcano_plot(folder, sub_cond=None, class_type='Combo', topN=20, suffix='genes_coef_sorted.csv'):
    # out_folder = folder.replace('results', 'permute')
    out_folder = folder
    out_file = os.path.join(out_folder, 'top_gene_counts.csv')

    if sub_cond in ['All', 'uPMUD1_vs_EIU18_vs_PMUD1_vs_Naive']:
        X, y, patientIDs, num_classes, gene_names, unique_conditions = get_PMU_EIU_data(sub_cond)
        data_mat = X.transpose()
        conditions_bin = y
        unique_conditions.remove('Naive')
        class_names = np.array(['Naive'] + unique_conditions)
    else:
        gene_names, conditions_bin, data_mat, class_names = get_data_cond(class_type=class_type, sub_cond=sub_cond)

    top_genes_file = os.path.join(folder, suffix)
    # top_genes_file = os.path.join(folder, 'genes_shap_sorted.csv')
    top_genes = np.loadtxt(top_genes_file, delimiter=',', dtype=str)

    top_gene_indices = []
    for idx in range(topN):
        cur_gene = top_genes[idx]
        gene_idx = gene_names.index(cur_gene)
        top_gene_indices.append(gene_idx)
    data_mat_top = data_mat[top_gene_indices, :]

    # conditions ordered
    ordered_indices = []
    y_tick_labels = []
    for idx, x in enumerate(sub_cond):
        temp =  list(np.nonzero(conditions_bin==idx)[0])
        ordered_indices += temp
        y_tick_labels += [x] * len(temp)
    data_mat_top_ordered = data_mat_top[:, ordered_indices]

    plt.figure(0, figsize=(19.28, 19.28))
    plt.clf()
    plt.imshow(data_mat_top_ordered.transpose())
    top_genes_short = [x.split('_')[0] for x in top_genes[:topN]]
    plt.colorbar()
    plt.xticks(np.arange(topN), top_genes_short, rotation=60, fontsize=16)
    plt.yticks(np.arange(len(y_tick_labels)), y_tick_labels, fontsize=16)
    plt.savefig(os.path.join(folder, 'top_genes_counts_ordered.png'))

    # plt.figure(1, figsize=(19.2, 9.28))
    # plt.clf()
    # for idx in range(topN):
    #     cur_gene = top_genes[idx]
    #     gene_idx = gene_names.index(cur_gene)
    #     gene_dat = data_mat[gene_idx, :]
    #     x_dat = conditions_bin
    #     x_dat = x_dat + (idx/topN - 0.5)/2
    #     plt.scatter(x_dat, gene_dat, label=cur_gene)
    #
    # plt.legend()
    # plt.xticks(np.arange(len(class_names)), class_names, rotation='vertical')
    # plt.xlabel('Class')
    # plt.ylabel('Normalized Log Counts')
    # plt.savefig(os.path.join(folder, 'top_genes_volcano.png'), bbox='tight')

    # better visuals in R
    with open(out_file, 'w') as fout:
        header = 'gene, gene_short, idx, jdx, log_counts, class_num, class'
        fout.write('{}\n'.format(header))

        for idx in range(topN):
            cur_gene = top_genes[idx]
            cur_gene_short = cur_gene.split('_')[0]
            gene_idx = gene_names.index(cur_gene)
            gene_dat = data_mat[gene_idx, :]
            num_obs = len(gene_dat)

            for jdx in range(num_obs):
                cur_cond = conditions_bin[jdx]
                vals = [cur_gene, cur_gene_short, idx, jdx, gene_dat[jdx], cur_cond, class_names[cur_cond]]
                val_str = ','.join([str(x) for x in vals])
                fout.write('{}\n'.format(val_str))

    fout.close()

    return


# A bit of code that will help us display the PDF output
def PDF(filename):
    return HTML('<iframe src=%s width=700 height=350></iframe>' % filename)


# Some code to return a Pandas dataframe, given tabular text
def to_df(result):
    return pd.read_table(io.StringIO(result), header=None)


def get_pathways_kegg(folder, topN=20, suffix='genes_coef_sorted.csv', org='mmu'):
    outfolder = os.path.join(folder, 'pathways')
    if not os.path.isdir(outfolder):
        os.makedirs(outfolder)

    gene_pathways_json = os.path.join(outfolder, 'gene_pathways_kegg_{}.json'.format(org))
    pathway_genes_json = os.path.join(outfolder, 'pathway_genes_kegg_{}.json'.format(org))
    genes_no_pathways_file = os.path.join(outfolder, 'genes_no_pathways_kegg_{}.txt'.format(org))
    if os.path.isfile(gene_pathways_json) and os.path.isfile(pathway_genes_json):
        fin = open(gene_pathways_json).read()
        gene_dict = json.loads(fin)

        fin = open(pathway_genes_json).read()
        pathway_dict = json.loads(fin)

        genes_no_pathways = np.loadtxt(genes_no_pathways_file, dtype=str)
        return gene_dict, pathway_dict, genes_no_pathways
    else:
        return

    # in envs python35
    from Bio import SeqIO
    from Bio.KEGG import REST
    # from Bio.KEGG.KGML import KGML_parser
    # from Bio.Graphics.KGML_vis import KGMLCanvas

    # # Perform the query
    # result = REST.kegg_info("kegg").read()  # returns basic information about a specified `KEGG` database
    # print(result)
    # # Convert result to dataframe
    # # NOTE: kegg_info() requests do not produce a suitable data format for dataframe representation
    # # to_df(result)

    # # Print information about the PATHWAY database
    # result = REST.kegg_info("pathway").read()
    # print(result)

    # # Find a specific entry with a precise search term
    # result = REST.kegg_find("genes", "KSE_17560").read()
    # to_df(result)

    top_genes_file = os.path.join(folder, suffix)
    top_genes = np.loadtxt(top_genes_file, delimiter=',', dtype=str)

    gene_dict = {}
    pathway_dict = {}
    genes_no_pathways = []
    genes_of_interest = top_genes[:topN]
    for gene in genes_of_interest:
        gene_toks = gene.split('_')
        result = REST.kegg_find("genes", gene_toks[0]).read()
        if result=='\n':
            print('not found gene={}'.format(gene))
            genes_no_pathways.append(gene)
            continue

        res_pd = to_df(result)
        mmu_gene_data = [x for x in res_pd.values if '{}:'.format(org) in x[0]][0]
        mmu_id, gene_name = mmu_gene_data
        result_pw = REST.kegg_get(mmu_id).read()
        res_pw = to_df(result_pw)
        path_idx = [idx for idx, x in enumerate(res_pw.values) if 'PATHWAY' in x[0]]
        brite_idx = [idx for idx, x in enumerate(res_pw.values) if 'BRITE' in x[0]]

        gene_pathways = []
        if len(path_idx)>0:
            path_idx = path_idx[0]
            brite_idx = brite_idx[0]

            raw_pw = res_pw.values[path_idx:brite_idx]
            for pdx, x in enumerate(raw_pw):
                x_toks = x[0].split()
                if pdx==0:
                    map_id = x_toks[1]
                    map_desc = ' '.join(x_toks[2:])
                else:
                    map_id = x_toks[0]
                    map_desc = ' '.join(x_toks[1:])
                gene_pathways.append([map_id, map_desc])

                if map_id not in pathway_dict:
                    pathway_dict[map_id] = {'name': map_desc, 'species': org, 'genes': []}
                pathway_dict[map_id]['genes'].append(gene)
            gene_dict[gene] = gene_pathways
        else:
            print('no pathways for org={} and gene={}'.format(org, gene))
            genes_no_pathways.append(gene)

    with open(gene_pathways_json, 'w') as fout:
        json.dump(gene_dict, fout, cls=MyEncoder)
    fout.close()

    with open(pathway_genes_json, 'w') as fout:
        json.dump(pathway_dict, fout)
    fout.close()

    np.savetxt(genes_no_pathways_file, genes_no_pathways, fmt="%s")
    return gene_dict, pathway_dict, genes_no_pathways


def get_pathways_new(folder, topN=20, suffix='genes_coef_sorted.csv'):
    outfolder = os.path.join(folder, 'pathways')
    if not os.path.isdir(outfolder):
        os.makedirs(outfolder)

    import pywikipathways as pwpw
    # tnf_pathways = pwpw.find_pathways_by_xref('TNF', 'H')
    # print(tnf_pathways)

    top_genes_file = os.path.join(folder, suffix)
    # top_genes_file = os.path.join(folder, 'genes_shap_sorted.csv')
    top_genes = np.loadtxt(top_genes_file, delimiter=',', dtype=str)

    gene_pathways_json = os.path.join(outfolder, 'gene_pathways.json')
    pathway_genes_json = os.path.join(outfolder, 'pathway_genes.json')
    genes_no_pathways_file = os.path.join(outfolder, 'genes_no_pathways.txt')
    if os.path.isfile(gene_pathways_json) and os.path.isfile(pathway_genes_json) :
        fin = open(gene_pathways_json).read()
        gene_dict = json.loads(fin)

        fin = open(pathway_genes_json).read()
        pathway_dict = json.loads(fin)

        genes_no_pathways = np.loadtxt(genes_no_pathways_file, dtype=str)
        return gene_dict, pathway_dict, genes_no_pathways

    gene_dict = {}
    pathway_dict = {}
    genes_no_pathways = []
    genes_of_interest = top_genes[:topN]
    for idx, gene in enumerate(genes_of_interest):
        gene_toks = gene.split('_')
        try:
            # https://github.com/bridgedb/datasources/blob/main/datasources.tsv
            # per  https://pywikipathways.readthedocs.io/en/latest/pywikipathways_Overview.html#Getting-started
            gene_pathways = pwpw.find_pathways_by_xref(gene_toks[0].upper(), 'H')
            # gene_pathways = pwpw.find_pathways_by_xref(gene_toks[0], 'Kp')
            gene_dict[gene] = np.array(gene_pathways.values)

            for pw in gene_pathways.values:
                score, id, url, name, species, revision = pw
                if id not in pathway_dict:
                    pathway_dict[id] = {'name': name, 'species': species, 'revision': revision, 'score': score, 'url': url, 'genes': []}
                pathway_dict[id]['genes'].append(gene)
        except:
            genes_no_pathways.append(gene)

    with open(gene_pathways_json, 'w') as fout:
        json.dump(gene_dict, fout, cls=MyEncoder)
    fout.close()

    with open(pathway_genes_json, 'w') as fout:
        json.dump(pathway_dict, fout)
    fout.close()

    np.savetxt(genes_no_pathways_file, genes_no_pathways, fmt="%s")
    return gene_dict, pathway_dict, genes_no_pathways


def visualise_pathways(pathway_dict, gene_dict, genes_no_pathways, folder, suffix='kegg', class_type='Combo'):
    out_folder = os.path.join(folder, 'pathways')

    genes1 = list(gene_dict.keys())
    genes_all = sorted(list(set(genes1 + list(genes_no_pathways))))
    gene_labels = [x.split('_')[0] for x in genes_all]
    num_genes = len(genes_all)

    path_keys = sorted(pathway_dict.keys())
    path_labels = [pathway_dict[x]['name'] for x in path_keys]
    num_pathways = len(path_keys)

    path_img = np.zeros((num_genes, num_pathways))
    for pdx, pw in enumerate(path_keys):
        path_genes = pathway_dict[pw]['genes']
        for gdx, x in enumerate(genes_all):
            if x in path_genes:
                path_img[gdx, pdx] = 1

    plt.figure(1)
    plt.clf()
    plt.imshow(path_img)
    plt.yticks(range(num_genes), gene_labels)
    plt.xticks(range(num_pathways), path_labels, rotation=90)
    plt.subplots_adjust(bottom=0.55)
    outpath = os.path.join(out_folder, 'path_img_{}.png'.format(suffix))
    plt.savefig(outpath)

    import seaborn as sns
    # iris = sns.load_dataset("iris")
    # species = iris.pop("species")
    # g = sns.clustermap(iris, cmap="viridis")

    import pandas as pd
    path_img_pd = pd.DataFrame(path_img.transpose(), columns=gene_labels, index=path_labels)
    g = sns.clustermap(path_img_pd, cmap="viridis")
    outpath = os.path.join(out_folder, 'path_cluster_{}.png'.format(suffix))
    g.savefig(outpath)

    ## venn diagrams can only handle 7 sets!!
    # from matplotlib_venn import venn3
    # path_labels = sorted(pathway_dict.keys())
    #
    # path_sets = [pathway_dict[x]['genes'] for x in path_labels]
    # venn3(path_sets, set_labels=tuple(path_labels))

    ## over/under log folds vs pathways
    gene_names, conditions_bin, data_mat, class_names = get_data_cond(class_type=class_type, sub_cond=sub_cond)
    naive_cond_idx = sub_cond.index('Naive')
    naive_indices = np.nonzero(conditions_bin==naive_cond_idx)
    for cond_idx, cur_cond in enumerate(sub_cond):
        if cond_idx==naive_cond_idx: continue
        cond_indices = np.nonzero(conditions_bin==cond_idx)

        # path_img = np.full((num_genes, num_pathways), np.nan)
        path_img = np.full((num_genes, num_pathways), 0)
        for pdx, pw in enumerate(path_keys):
            path_genes = pathway_dict[pw]['genes']
            for gdx, x in enumerate(genes_all):
                if x in path_genes:
                    gene_idx = gene_names.index(x)
                    gene_vals = data_mat[gene_idx, ]
                    cond_median = np.nanmedian(gene_vals[cond_indices])
                    naive_cond_median = np.nanmedian(gene_vals[naive_indices])
                    cond_change = np.exp(cond_median) / np.exp(naive_cond_median)
                    cond_change_log = np.log(cond_change)
                    # path_img[gdx, pdx] = 1
                    path_img[gdx, pdx] = cond_change_log
        path_img_pd = pd.DataFrame(path_img.transpose(), columns=gene_labels, index=path_labels)
        g = sns.clustermap(path_img_pd, cmap="viridis")
        outpath = os.path.join(out_folder, 'path_cluster_{}_{}.png'.format(suffix, cur_cond))
        g.savefig(outpath)

    return


if __name__ == '__main__':
    method = METHOD_LOGISTIC

    suffix = 'genes_coef_sorted.csv'

    folder = 'resultsPMUD4_vs_Naive_logistic_k2'

    sub_cond = ['PMU D4', 'Naive']

    volcano_plot(folder, sub_cond=sub_cond, suffix=suffix)

    print(f"Visualization complete. Check {folder} for PNG files!")