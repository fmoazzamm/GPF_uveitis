import json, random, os
import numpy as np
import pandas as pd


# np.int64 etc not JSON serializable
class MyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        else:
            return super(MyEncoder, self).default(obj)


def parse_file_to_dict(file, sep=','):
    data_dict = {}
    with open(file, 'r') as fin:
        lines = fin.readlines()
        header = lines[0].rstrip().split(sep)
        for l in lines[1:]:
            temp = l.rstrip().split(sep)
            donor_id = temp[0]
            data_dict[donor_id] = dict(zip(header, temp))
    fin.close()
    return data_dict


def get_header(file, sep=','):
    with open(file, 'r') as fin:
        for idx, l in enumerate(fin.readlines()):
            header = l.rstrip().split(sep)
            break
    fin.close()

    return header


def get_gene_names(file='gene-info.txt'):
    gene_dict = {}
    with open(file, 'r') as fin:
        lines = fin.readlines()
        header = lines[0].rstrip().split()
        for l in lines[1:]:
            l_toks = l.rstrip().split('\t')
            # geneID, chromosome_name, ext_gene_name, trans_count, desc = l_toks
            gene_dict[l_toks[0]] = dict(zip(header, l_toks))
    fin.close()
    return gene_dict, header


def get_gene_info(ensgID, external_db=None):
    import requests, sys

    server = "http://rest.ensembl.org"
    if external_db is None:
        ext = "/xrefs/id/{}?".format(ensgID)
    else:
        ext = "/xrefs/id/{}?external_db={}".format(ensgID, external_db)
    # ext = "/xrefs/id/{}?all_levels=1".format(ensgID)

    r = requests.get(server + ext, headers={"Content-Type": "application/json"})

    if not r.ok:
        r.raise_for_status()
        sys.exit()

    decoded = r.json()
    # print(repr(decoded))
    return decoded


def post_gene_info(ensgIDs):
    import requests, sys

    server = "https://rest.ensembl.org"
    ext = "/lookup/id"
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    id_data = {"ids":ensgIDs}
    r = requests.post(server + ext, headers=headers, data=json.dumps(id_data))

    if not r.ok:
        r.raise_for_status()
        sys.exit()

    decoded = r.json()
    # print(repr(decoded))
    return decoded


def get_gene_disp_names(ensgIDs, field_name='display_name'):
    gene_names = []
    num_ids = len(ensgIDs)
    ensgIDs2 = np.array(ensgIDs)
    max_post_genes = 1000
    for jdx in range(0, num_ids, max_post_genes):
        curIDs = list(ensgIDs2[jdx:jdx+max_post_genes])     # json.dumps for request.post
        gene_info_dict = post_gene_info(curIDs)

        for idx, ensgID in enumerate(curIDs):   # process json data
            gene_name = ensgID
            if ensgID in gene_info_dict and gene_info_dict[ensgID] is not None:
                gene_data = gene_info_dict[ensgID]
                # print(ensgID, gene_data)
                if field_name in gene_data:
                    gene_name = gene_data[field_name]

            gene_names.append(gene_name)
    return gene_names


def ranksum_populations(x, y, zeros_to_nans=False, nans_to_0s=False, remove_nans=True):
    from scipy.stats import kruskal, ranksums, wilcoxon

    if nans_to_0s:
        x[np.isnan(x)] = 0
        y[np.isnan(y)] = 0
    elif zeros_to_nans:
        x[x==0] = np.nan
        y[y==0] = np.nan

    if remove_nans:
        x = x[~np.isnan(x)]
        y = y[~np.isnan(y)]

    test = ranksums(x, y)
    return test


### x is a vector
def permute_data(x, control_indices, treated_indices, permute_type='all', gradient_factor=.5):
    x_shuffled = x.copy()

    num_control = len(control_indices)
    num_treated = len(treated_indices)
    control_data = x[control_indices].copy()
    treated_data = x[treated_indices].copy()

    if permute_type == 'inter':  # assumes balanced for now
        if num_control != num_treated:  # sample with replacement if control and treated different lengths
            x_shuffled[control_indices] = [random.choice(treated_data) for x in control_data]
            x_shuffled[treated_indices] = [random.choice(control_data) for x in treated_data]
        else:
            x_shuffled[control_indices] = random.sample(list(treated_data), num_control)
            x_shuffled[treated_indices] = random.sample(list(control_data), num_treated)
    elif permute_type == 'intra':
        x_shuffled[control_indices] = random.sample(list(control_data), num_control)
        x_shuffled[treated_indices] = random.sample(list(treated_data), num_treated)
    elif permute_type == 'intraResample':  # resample in class - might boost signal if rare confusing cases less sampled
        x_shuffled[control_indices] = [random.choice(control_data) for x in control_data]
        x_shuffled[treated_indices] = [random.choice(treated_data) for x in treated_data]
    elif permute_type == 'gradient':
        num_control_sampled = int(num_control * gradient_factor)
        control_samples = random.sample(list(control_data), num_control_sampled)
        control_samples2 = random.sample(list(treated_data), num_control - num_control_sampled)
        control_samples_all = control_samples + control_samples2
        x_shuffled[control_indices] = control_samples_all

        num_treated_sampled = int(num_treated * gradient_factor)
        treated_samples = random.sample(list(treated_data), num_treated_sampled)
        treated_samples2 = random.sample(list(control_data), num_treated - num_treated_sampled)
        treated_samples_all = treated_samples + treated_samples2
        x_shuffled[treated_indices] = treated_samples_all
    elif permute_type == 'all':  # all groups
        random.shuffle(x_shuffled)

    # ## sanity check
    # shuffled_sum_control = np.sum(x_shuffled[control_indices])  # check summary stat for shuffled
    # shuffled_sum_treated = np.sum(x_shuffled[treated_indices])  # check summary stat for shuffled
    # sum_control = np.sum(control_data)
    # sum_treated = np.sum(treated_data)
    # # print('summary stat sum', shuffled_sum_treated, sum_treated, shuffled_sum_control, sum_control)
    # temp1 = np.sum(x[treated_indices]==x_shuffled[treated_indices])
    # temp2 = np.sum(x[control_indices]==x_shuffled[control_indices])
    # print('shuffled_sum_control', shuffled_sum_control, 'shuffled_sum_treated', shuffled_sum_treated, 'sum_control',
    #       sum_control, 'sum_treated', sum_treated, '#treated_same', temp1, '#control_same', temp2)
    return x_shuffled


def make_unique_gene_names(geneIDs, gene_dict, field_name='external_gene_name'):
    gene_names_unique = []
    for x in geneIDs:
        if x in gene_dict:
            if field_name is not None:
                gene_name = gene_dict[x][field_name]
            else:
                gene_name = gene_dict[x]
            if gene_name not in gene_names_unique:
                gene_names_unique.append(gene_name)
            else:
                gene_names_unique.append('{}_{}'.format(gene_name, x))
        else:
            gene_names_unique.append(x)
    return gene_names_unique


def create_longform(data_all, data_names):
    exp_vec = []
    for exp_idx, exp_data in enumerate(data_all):
        for x in exp_data:
            exp_vec.append((x, data_names[exp_idx]))
    return exp_vec


if __name__ == '__main__':
    print(1)