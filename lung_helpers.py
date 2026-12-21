import pandas as pd
import numpy as np
import requests
import json
import glob
import os
import copy
import sys


import torch
from torch import nn
from torch.nn import init
from torch.nn import functional as F
from torch.utils.data import Dataset
from torch.utils.data import DataLoader

import matplotlib.colors as mcolors

from tqdm import tqdm

from lifelines.plotting import add_at_risk_counts


from sklearn.metrics import roc_auc_score, roc_curve, classification_report
from sklearn.model_selection import KFold, StratifiedKFold, ShuffleSplit
from sklearn.preprocessing import StandardScaler, RobustScaler, PowerTransformer, MinMaxScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.decomposition import PCA, KernelPCA
from sklearn.feature_selection import SelectKBest
from sklearn.utils.class_weight import compute_class_weight
from sklearn.feature_selection import chi2, f_classif
from sklearn.preprocessing import StandardScaler
from sklearn import manifold
from scipy.interpolate import make_interp_spline
from scipy.stats.mstats import ttest_ind


from scipy.stats import spearmanr, pearsonr, kendalltau, zscore, maxwell, lognorm
import seaborn as sns
import matplotlib.pyplot as plt
import timeit

import lifelines
from lifelines import CoxPHFitter
from lifelines import KaplanMeierFitter
from lifelines.statistics import logrank_test
from lifelines.utils import concordance_index

import seaborn as sns
# sns.set_theme(style="whitegrid")
sns.set_style("ticks", {'axes.grid' : False, 'xtick.direction':'out', 'ytick.direction':'in'})

import numpy as np
import scipy.stats
from scipy import stats

from statannotations.Annotator import Annotator


import warnings
warnings.simplefilter(action='ignore', category=FutureWarning)
warnings.simplefilter(action='ignore', category=RuntimeWarning)
_scw = getattr(pd.errors, 'SettingWithCopyWarning', None) or pd.core.common.SettingWithCopyWarning
warnings.simplefilter(action='ignore', category=_scw)

import pyarrow.parquet as pq

FONT_BASE = {'family' : 'sans-serif',
        'sans-serif':'helvetica',
        'weight' : 'normal',
        'size'   : 20}

plt.rc('font', **FONT_BASE)
plt.rc('axes', unicode_minus=False)

CSS4_COLORS = mcolors.CSS4_COLORS

RAD_JOB_TAG = 'filtered-radiomics'


"""
Created on Tue Nov  6 10:06:52 2018

@author: yandexdataschool

Original Code found in:
https://github.com/yandexdataschool/roc_comparison

updated: Raul Sanchez-Vazquez
"""
# AUC comparison adapted from
# https://github.com/Netflix/vmaf/
def compute_midrank(x):
    """Computes midranks.
    Args:
       x - a 1D numpy array
    Returns:
       array of midranks
    """
    J = np.argsort(x)
    Z = x[J]
    N = len(x)
    T = np.zeros(N, dtype=float)
    i = 0
    while i < N:
        j = i
        while j < N and Z[j] == Z[i]:
            j += 1
        T[i:j] = 0.5*(i + j - 1)
        i = j
    T2 = np.empty(N, dtype=float)
    # Note(kazeevn) +1 is due to Python using 0-based indexing
    # instead of 1-based in the AUC formula in the paper
    T2[J] = T + 1
    return T2


def compute_midrank_weight(x, sample_weight):
    """Computes midranks.
    Args:
       x - a 1D numpy array
    Returns:
       array of midranks
    """
    J = np.argsort(x)
    Z = x[J]
    cumulative_weight = np.cumsum(sample_weight[J])
    N = len(x)
    T = np.zeros(N, dtype=float)
    i = 0
    while i < N:
        j = i
        while j < N and Z[j] == Z[i]:
            j += 1
        T[i:j] = cumulative_weight[i:j].mean()
        i = j
    T2 = np.empty(N, dtype=float)
    T2[J] = T
    return T2


def fastDeLong(predictions_sorted_transposed, label_1_count, sample_weight):
    if sample_weight is None:
        return fastDeLong_no_weights(predictions_sorted_transposed, label_1_count)
    else:
        return fastDeLong_weights(predictions_sorted_transposed, label_1_count, sample_weight)


def fastDeLong_weights(predictions_sorted_transposed, label_1_count, sample_weight):
    """
    The fast version of DeLong's method for computing the covariance of
    unadjusted AUC.
    Args:
       predictions_sorted_transposed: a 2D numpy.array[n_classifiers, n_examples]
          sorted such as the examples with label "1" are first
    Returns:
       (AUC value, DeLong covariance)
    Reference:
     @article{sun2014fast,
       title={Fast Implementation of DeLong's Algorithm for
              Comparing the Areas Under Correlated Receiver Oerating Characteristic Curves},
       author={Xu Sun and Weichao Xu},
       journal={IEEE Signal Processing Letters},
       volume={21},
       number={11},
       pages={1389--1393},
       year={2014},
       publisher={IEEE}
     }
    """
    # Short variables are named as they are in the paper
    m = label_1_count
    n = predictions_sorted_transposed.shape[1] - m
    positive_examples = predictions_sorted_transposed[:, :m]
    negative_examples = predictions_sorted_transposed[:, m:]
    k = predictions_sorted_transposed.shape[0]

    tx = np.empty([k, m], dtype=float)
    ty = np.empty([k, n], dtype=float)
    tz = np.empty([k, m + n], dtype=float)
    for r in range(k):
        tx[r, :] = compute_midrank_weight(positive_examples[r, :], sample_weight[:m])
        ty[r, :] = compute_midrank_weight(negative_examples[r, :], sample_weight[m:])
        tz[r, :] = compute_midrank_weight(predictions_sorted_transposed[r, :], sample_weight)
    total_positive_weights = sample_weight[:m].sum()
    total_negative_weights = sample_weight[m:].sum()
    pair_weights = np.dot(sample_weight[:m, np.newaxis], sample_weight[np.newaxis, m:])
    total_pair_weights = pair_weights.sum()
    aucs = (sample_weight[:m]*(tz[:, :m] - tx)).sum(axis=1) / total_pair_weights
    v01 = (tz[:, :m] - tx[:, :]) / total_negative_weights
    v10 = 1. - (tz[:, m:] - ty[:, :]) / total_positive_weights
    sx = np.cov(v01)
    sy = np.cov(v10)
    delongcov = sx / m + sy / n
    return aucs, delongcov


def fastDeLong_no_weights(predictions_sorted_transposed, label_1_count):
    """
    The fast version of DeLong's method for computing the covariance of
    unadjusted AUC.
    Args:
       predictions_sorted_transposed: a 2D numpy.array[n_classifiers, n_examples]
          sorted such as the examples with label "1" are first
    Returns:
       (AUC value, DeLong covariance)
    Reference:
     @article{sun2014fast,
       title={Fast Implementation of DeLong's Algorithm for
              Comparing the Areas Under Correlated Receiver Oerating
              Characteristic Curves},
       author={Xu Sun and Weichao Xu},
       journal={IEEE Signal Processing Letters},
       volume={21},
       number={11},
       pages={1389--1393},
       year={2014},
       publisher={IEEE}
     }
    """
    # Short variables are named as they are in the paper
    m = label_1_count
    n = predictions_sorted_transposed.shape[1] - m
    positive_examples = predictions_sorted_transposed[:, :m]
    negative_examples = predictions_sorted_transposed[:, m:]
    k = predictions_sorted_transposed.shape[0]

    tx = np.empty([k, m], dtype=float)
    ty = np.empty([k, n], dtype=float)
    tz = np.empty([k, m + n], dtype=float)
    for r in range(k):
        tx[r, :] = compute_midrank(positive_examples[r, :])
        ty[r, :] = compute_midrank(negative_examples[r, :])
        tz[r, :] = compute_midrank(predictions_sorted_transposed[r, :])
    aucs = tz[:, :m].sum(axis=1) / m / n - float(m + 1.0) / 2.0 / n
    v01 = (tz[:, :m] - tx[:, :]) / n
    v10 = 1.0 - (tz[:, m:] - ty[:, :]) / m
    sx = np.cov(v01)
    sy = np.cov(v10)
    delongcov = sx / m + sy / n
    return aucs, delongcov


def calc_pvalue(aucs, sigma):
    """Computes log(10) of p-values.
    Args:
       aucs: 1D array of AUCs
       sigma: AUC DeLong covariances
    Returns:
       log10(pvalue)
    """
    l = np.array([[1, -1]])
    z = np.abs(np.diff(aucs)) / np.sqrt(np.dot(np.dot(l, sigma), l.T))
    return np.log10(2) + scipy.stats.norm.logsf(z, loc=0, scale=1) / np.log(10)


def compute_ground_truth_statistics(ground_truth, sample_weight):
    ground_truth = np.array(ground_truth)
    assert np.array_equal(np.unique(ground_truth), [0, 1])
    order = (-ground_truth).argsort()
    label_1_count = int(ground_truth.sum())
    if sample_weight is None:
        ordered_sample_weight = None
    else:
        ordered_sample_weight = sample_weight[order]

    return order, label_1_count, ordered_sample_weight


def delong_roc_variance(ground_truth, predictions, sample_weight=None):
    """
    Computes ROC AUC variance for a single set of predictions
    Args:
       ground_truth: np.array of 0 and 1
       predictions: np.array of floats of the probability of being class 1
    """
    order, label_1_count, ordered_sample_weight = compute_ground_truth_statistics(
        ground_truth, sample_weight)
    predictions_sorted_transposed = predictions[np.newaxis, order]
    aucs, delongcov = fastDeLong(predictions_sorted_transposed, label_1_count, ordered_sample_weight)
    assert len(aucs) == 1, "There is a bug in the code, please forward this to the developers"
    return aucs[0], delongcov



def auc_roc_ci(y_true, y_pred, alpha):
    """
    Return AUC and CL at alpha for vectors y_true, y_pred
    """
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    
    auc, auc_cov = delong_roc_variance(
        y_true,
        y_pred)

    auc_std = np.sqrt(auc_cov)
    lower_upper_q = np.abs(np.array([0, 1]) - (1 - alpha) / 2)

    ci = stats.norm.ppf(
        lower_upper_q,
        loc=auc,
        scale=auc_std)

    ci[ci > 1] = 1

    return auc, ci

def find_optimal_cutoff(target, predicted):
    """ 
    Find the optimal probability cutoff point for a classification model related to event rate
    Parameters
    ----------
    target : Matrix with dependent or target data, where rows are observations

    predicted : Matrix with predicted data, where rows are observations

    Returns
    -------     
    list type, with optimal cutoff value
        
    """
    if hasattr(target, 'cpu'):
        target = target.cpu()
    if hasattr(predicted, 'cpu'):
        predicted = predicted.cpu()
    fpr, tpr, threshold = roc_curve(target, predicted)
    i = np.arange(len(tpr)) 
    roc = pd.DataFrame({'tf' : pd.Series(tpr-(1-fpr), index=i), 'threshold' : pd.Series(threshold, index=i)})
    roc_t = roc.iloc[(roc.tf-0).abs().argsort()[:1]]

    return list(roc_t['threshold']) 

def compute_jk(n, q, z):
    j = int (n*q - np.sqrt(n*q*(1-q)))
    k = int (n*q + np.sqrt(n*q*(1-q)))
    i = int (n*q)
    
    return [j,i,k]
    
def pearsonr_ci(x,y,alpha=0.05):
    ''' calculate Pearson correlation along with the confidence interval using scipy and numpy
    Parameters
    ----------
    x, y : iterable object such as a list or np.array
      Input for correlation calculation
    alpha : float
      Significance level. 0.05 by default
    Returns
    -------
    r : float
      Pearson's correlation coefficient
    pval : float
      The corresponding p value
    lo, hi : float
      The lower and upper bound of confidence intervals
    '''

    r, p = stats.pearsonr(x,y)
    r_z = np.arctanh(r)
    se = 1/np.sqrt(x.size-3)
    z = stats.norm.ppf(1-alpha/2)
    lo_z, hi_z = r_z-z*se, r_z+z*se
    lo, hi = np.tanh((lo_z, hi_z))
    return r, p, lo, hi



def get_clinical_table(path, main_index_col):
    df = pd.read_csv(path)
    df['main_index'] = df[main_index_col].astype(str)
    df = df.set_index('main_index')

    df['halo_tumor_quality'] = df['halo_tumor_quality'].astype(float)

    df.loc  [ df['BOR'] == 'SD', 'label' ] = 1
    df.loc  [ df['BOR'] == 'SD (pseudoprogression)', 'label' ] = 1
    df.loc  [ df['BOR'] == 'POD','label' ] = 1

    df.loc  [ df['BOR'] == 'POD/brain',    'label' ] = 1
    df.loc  [ df['BOR'] == 'POD/bone',     'label' ] = 1
    df.loc  [ df['BOR'] == 'POD/death',    'label' ] = 1
    df.loc  [ df['BOR'] == 'POD/clinical', 'label' ] = 1

    df.loc  [ df['BOR'] == 'PR', 'label' ] = 0
    df.loc  [ df['BOR'] == 'CR', 'label' ] = 0

    print (len(df), sum(df['label'] == 0 ))
    return df

def get_clinical_table_v2(path, main_index_col, cohort):
    """
    Load and prepare the clinical data from a CSV file for machine-learning analysis
    
    Args:
        path (str): path to the CSV file with the clinical data
        main_index_col (str): name of the column used as the main index (e.g. 'dmp_pt_id', 'did_acc')
        cohort (DataFrame): DataFrame with the list of patients to keep
    
    Returns:
        DataFrame: the processed clinical data with the classification label
    """
    # Read the CSV and convert column 'did_acc' to string to avoid format errors
    df = pd.read_csv(path, converters = {'did_acc':str})
    
    # Create column 'main_index' from the given column and convert it to string
    df['main_index'] = df[main_index_col].astype(str)
    
    # Set 'main_index' as the main index of the DataFrame
    df = df.set_index('main_index')
    
    # Keep only the patients in the cohort (drop NaN index values)
    df = df.loc[cohort.index.dropna()]

    # Convert column 'halo_tumor_quality' to float, ignoring values that cannot be converted
    df['halo_tumor_quality'] = df['halo_tumor_quality'].astype(float, errors='ignore')

    # Column 'pack_years' (smoking history): set 0.0 for every value that is not a whole number
    df.loc [~df['pack_years'].str.isnumeric(), 'pack_years'] = 0.0

    # Classification label: by default every patient has label = 1 (NO response, SD/POD)
    df.loc  [ :, 'label' ] = 1

    # Patients with BOR = 1 (CR, complete response) -> label = 0 (RESPONSE)
    df.loc  [ df['bor'] == 1, 'label' ] = 0

    # Patients with BOR = 2 (PR, partial response) -> label = 0 (RESPONSE)
    df.loc  [ df['bor'] == 2, 'label' ] = 0

    # Print: total number of patients and number with label = 0 (RESPONSE)
    print (len(df), sum(df['label'] == 0 ))
    
    # Return the processed DataFrame
    return df

def get_id_table():
    df = pd.read_csv("/gpfs/mskmind_emc/data_user/aukermaa/LUNG_DATA/id_inventory_v3.csv")
    df.set_index("hobbit_id")
    print (len(df))
    return df

def get_pdl1_table(id_table):
    df = \
    pd.read_csv("/gpfs/mskmind_emc/data_user/aukermaa/LUNG_DATA/slide_inventory_v3.csv")

    df.loc[~df['Sauter PD-L1 Score'].str.isnumeric(), 'Sauter PD-L1 Score'] = np.nan
    df = df.set_index("Hobbit ID").join(id_table.set_index("hobbit_id"))
    df['main_index'] = df['dmp_pt_id']
    df = df.set_index("main_index")[['Sauter PD-L1 Score']].dropna()
    print (len(df))
    return df

def get_omnibus():
    omnibus = pd.read_csv('/home/aukermaa/18193MSKMINDProjectM-OmnibusInventory_DATA_2021-12-20_1540.csv', dtype={'did_acc': str, 'pdl1_image_id': str, 'record_id':int})
    omnibus['main_index'] = omnibus['record_id'].apply(lambda x: f"R-{x}")

    df = omnibus.set_index('main_index')

    # df = df.loc[cohort.index]

    df.loc [~df['pack_years'].str.isnumeric(), 'pack_years'] = 0.0

    df.loc  [ :, 'label' ] = 1
    df.loc  [ df['bor'] == 1, 'label' ] = 0
    df.loc  [ df['bor'] == 2, 'label' ] = 0
   
    print (len(df), sum(df['label'] == 0 ))
    return df

def get_genomic_table():
    df = pd.read_csv("/gpfs/mskmind_emc/data_user/aukermaa/LUNG_DATA/genomic_inventory_v3.csv")
    df['main_index'] = df['Patient ID']
    df = df.set_index('main_index')
    df = df[df.columns[df.columns.str.contains("bin|TMB")]].astype(int)
    print (len(df))
    return df


def get_textures_table(table_names=[]):
    tables = []

    for name in table_names:
        tables.append (
            pq.ParquetDataset(f"/gpfs/mskmind_emc/data_user/aukermaa/data_dev/{name}/STAIN_GLCM_DS/") \
                .read().to_pandas().reset_index().set_index('main_index')
        )

    df = pd.concat(tables, axis=1)
    print (len(df))
    return df    

def get_textures_table(table_names=[]):
    tables = []

    for name in table_names:
        tables.append (
            pq.ParquetDataset(f"/gpfs/mskmind_emc/data_user/aukermaa/data_dev/{name}/STAIN_GLCM_DS/") \
                .read().to_pandas().reset_index().set_index('main_index')
        )


    df = pd.concat(tables, axis=1)
    print (len(df))
    return df

    
def get_radiology_table(table_name):
    df = \
    pq.ParquetDataset(f"/gpfs/mskmindhdp_emc/data_dev/{table_name}/RECIST_RADIOMICS_DS") \
    .read().to_pandas().reset_index().set_index('main_index')
    print (len(df))
    return df


def decorate_with_site_index(df):
    """
    Attach the lesion SITE label to the long-format radiomics table.

    The original radiomics data number lesions with 'lesion_index' (1..6). This function
    groups those lesion_index values into 3 anatomical sites and replaces 'lesion_index'
    with a 'site' column so later steps can split modalities by site (PC/PL/LN).
    Convention: 1,2 = PC (primary / parenchymal lung), 3,4 = PL (pleural),
    5,6 = LN (lymph node).

    ---------------------------------------------------------------------------
    DATA EXAMPLE (assume each lesion has 2 features: firstorder_Mean, glcm_...)

    BEFORE (input df), index = (main_index, job_tag, lesion_index):
        main_index  job_tag              lesion_index | firstorder_Mean  glcm_...
        R-101       filtered-radiomics   1            | 12.3             0.45
        R-101       filtered-radiomics   3            | 8.7              0.51
        R-101       filtered-radiomics   5            | 5.1              0.60
        R-102       filtered-radiomics   1            | 15.0             0.40
        R-102       filtered-radiomics   2            | 14.2             0.42

    AFTER (returned df), 'lesion_index' is replaced by 'site':
        main_index  job_tag              site | firstorder_Mean  glcm_...
        R-101       filtered-radiomics   PC   | 12.3             0.45   (from lesion 1)
        R-102       filtered-radiomics   PC   | 15.0             0.40   (from lesion 1)
        R-102       filtered-radiomics   PC   | 14.2             0.42   (from lesion 2)
        R-101       filtered-radiomics   PL   | 8.7              0.51   (from lesion 3)
        R-101       filtered-radiomics   LN   | 5.1              0.60   (from lesion 5)

    -> lesions 1,2 become site=PC; 3,4 -> PL; 5,6 -> LN. Feature values are
      unchanged; only the lesion label changes from a number to an anatomical site.
    ---------------------------------------------------------------------------
    """
    # Normalise the index to exactly 3 levels (patient, radiomics job type, lesion number)
    df = df.reset_index().set_index(['main_index', 'job_tag', 'lesion_index'])

    # Move the index back to ordinary columns so we can filter with a boolean mask on 'lesion_index'
    df_main_index = df.reset_index()

    # Split into 3 lesion groups by lesion_index: each site has 2 lesions
    data_table_RF_PA = df_main_index[ (df_main_index['lesion_index'] == 1) | (df_main_index['lesion_index'] == 2)]  # PC
    data_table_RF_PL = df_main_index[ (df_main_index['lesion_index'] == 3) | (df_main_index['lesion_index'] == 4)]  # PL
    data_table_RF_LN = df_main_index[ (df_main_index['lesion_index'] == 5) | (df_main_index['lesion_index'] == 6)]  # LN

    # Name the site of each group (use .loc to avoid SettingWithCopyWarning)
    data_table_RF_PA.loc[:,'site'] = 'PC'   # primary / parenchymal
    data_table_RF_PL.loc[:,'site'] = 'PL'   # pleural
    data_table_RF_LN.loc[:,'site'] = 'LN'   # lymph node

    # Concatenate the 3 groups and set the new index with 'site' (instead of 'lesion_index')
    df_sites = pd.concat([data_table_RF_PA, data_table_RF_PL, data_table_RF_LN]).reset_index().set_index(['main_index', 'job_tag', 'site'])

    # Drop the extra 'index' column created by reset_index() above
    df_sites = df_sites.drop(columns="index")

    return df_sites


def prepare_rad_modality(df_dict, df, modality_mask, sites, l_idx, name):


    df_site  = df[df.index.isin(sites, level='site')]
    modality_site_full = df_site.copy(deep=True).reset_index()

    modality_site = modality_site_full[(modality_site_full['job_tag']==RAD_JOB_TAG) & (modality_site_full['lesion_index']==l_idx)]
    modality_mask.loc[modality_site.set_index('main_index').index, name] = True
    
    modality_site = modality_site \
        .set_index(['main_index', "lesion_index"])\
        .groupby(level=[0]).agg(np.mean) \
        .join(modality_mask[name], how='right').drop(columns=name)

    modality_site_full = modality_site_full.set_index('main_index')
    df_dict[name] = modality_site

    return modality_site_full


def prepare_rad_modality_by_size(df_dict, df, modality_mask, sites, name, sort='lesion_index', ascending=True, reduce=False):
    """
    Build ONE radiomics modality from one (or several) lesion sites by
    selecting EXACTLY 1 representative lesion per patient.

    A patient may have several lesions at the same site (e.g. 2 PC lesions).
    The model needs exactly 1 feature vector per patient per modality, so the function keeps
    the "top" lesion after sorting by the `sort` criterion (by default the
    lowest lesion_index; set sort='original_shape_VoxelVolume', ascending=False
    to take the LARGEST lesion, as the name "by_size" suggests).

    The function updates IN PLACE:
      - df_dict[name]       : DataFrame of radiomics features (1 row per patient),
                              numeric columns only, aligned to modality_mask.
      - modality_mask[name] : bool column marking which patients HAVE this modality.
    Returns `modality_site_full` (the full table of all lesions, for reference/QC).

    Parameters:
      df           : radiomics table with sites attached (output of decorate_with_site_index)
      sites        : site(s) to take, e.g. 'PC' or ['PC','PL']
      name         : modality name used in df_dict / modality_mask
      sort         : column used to rank and pick the representative lesion
      ascending    : True = take the smallest value, False = the largest (e.g. volume)
      reduce       : if True, reduce modality_site_full to the selected lesions only

    ---------------------------------------------------------------------------
    DATA EXAMPLE  (call: prepare_rad_modality_by_size(d, df, mask, sites='PC',
                    name='rad_lesion_pc')  -> default sort='lesion_index')

    BEFORE  (input df, 3-level index (main_index, job_tag, site); a patient may
            have SEVERAL lesions at the same site PC):
        main_index job_tag              site | lesion_index  fo_Mean  glcm_Contrast
        R-101      filtered-radiomics   PC   | 1             12.3     0.45
        R-101      filtered-radiomics   PC   | 2             11.0     0.48   <- patient R-101 has 2 PC lesions
        R-102      filtered-radiomics   PC   | 1             15.0     0.40
        R-101      pertubation-radiomics PC  | 1             99.9     9.99   <- dropped (not RAD_JOB_TAG)
        (R-103 has no PC lesion)

    AFTER:
    (a) df_dict['rad_lesion_pc']: EXACTLY 1 row per patient, index=main_index,
        numeric columns only (lesion_index, job_tag, site removed):
            main_index | fo_Mean  glcm_Contrast
            R-101      | 12.3     0.45     <- keeps lesion_index=1 (lowest), drops lesion 2
            R-102      | 15.0     0.40
            R-103      | NaN      NaN      <- in the mask but without PC -> NaN

    (b) modality_mask['rad_lesion_pc']: bool column:
            R-101 True | R-102 True | R-103 False

    To take the LARGEST lesion instead of the lowest lesion_index, call with
        sort='original_shape_VoxelVolume', ascending=False
    -> R-101 then keeps the lesion with the largest volume instead of lesion_index=1.
    ---------------------------------------------------------------------------
    """
    # Allow a single site given as a string ('PC') -> wrap it in a list ['PC']
    if type(sites)==str: sites=[sites]

    # Keep only the rows of the requested site(s), using the 'site' index level
    df_site  = df[df.index.isin(sites, level='site')]
    # Copy & move the index to ordinary columns for free manipulation (full table of all lesions)
    modality_site_full = df_site.copy(deep=True).reset_index()

    # Keep only the original radiomics (RAD_JOB_TAG = 'filtered-radiomics'), drop the perturbations
    modality_site = modality_site_full[(modality_site_full['job_tag']==RAD_JOB_TAG)]

    # Make sure column name exists in modality_mask
    if name not in modality_mask.columns:
        modality_mask[name] = False

    # Mark True for every patient with at least 1 lesion at this site
    modality_mask.loc[modality_site.set_index('main_index').index, name] = True

    # Pick 1 representative lesion per patient:
    #   sort_values      -> rank by the criterion (lesion_index / volume ...)
    #   drop_duplicates  -> keep the FIRST row of each main_index (the top-1 lesion)
    #   join(...how=right)-> realign to ALL patients in the mask (missing -> NaN)
    modality_site = modality_site \
        .sort_values(sort, ascending=ascending)\
        .drop_duplicates(subset=['main_index'])\
        .set_index('main_index')\
        .join(modality_mask[name], how='right').drop(columns=name)

    # (optional) Reduce the full table to the selected lesions only
    if reduce:
        modality_site_full = modality_site_full.set_index(['main_index', 'lesion_index']).loc[modality_site.reset_index().set_index(['main_index', 'lesion_index']).dropna().index].reset_index()

    # Print the distribution of the selected lesion_index (QC: which lesion number is mostly taken)
    print (np.unique(  modality_site['lesion_index'].dropna(), return_counts=True))
    # Drop the lesion_index identifier column; only the feature vector is needed
    modality_site = modality_site.drop(columns='lesion_index')

    # Keep only numeric columns, dropping string/object columns such as 'job_tag', 'site', etc.
    modality_site = modality_site.select_dtypes(include=[np.number])

    # Set the index of the full table to main_index and store the modality in the result dict
    modality_site_full = modality_site_full.set_index('main_index')
    df_dict[name] = modality_site

    return modality_site_full


def prepare_other_modalities(df_dict, df, modality_mask, name):
    # Set pathology
    df = df.copy(deep=True).reset_index().set_index('main_index')
    
    # Make sure column name exists in modality_mask
    if name not in modality_mask.columns:
        modality_mask[name] = False
    
    modality_mask.loc[df.index, name] = True
    df = df.astype(float)
    df = df.join(modality_mask[name], how='right').drop(columns=name)
    df_dict[name] = df



def select_outlier_stable_features(df, cutoff):
    df = df.reset_index()
    df = df[df['job_tag']==RAD_JOB_TAG]

    x = df.copy(deep=True).drop(columns=["main_index", "job_tag", "site", "index"], errors='ignore')

    x[(np.abs(zscore(x.values.astype(float))) > cutoff)] = np.nan
        
    outlier_counts = x.isna().sum()
        
    selected_features = outlier_counts[outlier_counts == 0].index
    return outlier_counts, selected_features

# outlier_counts, sel_fx_outlier = select_outlier_stable_features(rad_data_table_1mm_OWGL, 8)

def select_by_interlesion_variance(df, cutoff=0.1, plot=False):
    """ Look at perbuations intra-vs-inter lesion varaince, either the mean of stds, or the std of means """
    df = df.reset_index().set_index(['main_index', 'lesion_index'])
    df = df[df['job_tag']=='pertubation-radiomics']
    df_num = df.select_dtypes(include=[np.number])
    interlesion_variance = df_num.groupby(level=[0, 1]).agg(np.std).mean() / df_num.groupby(level=[0, 1]).agg(np.mean).std()
    cols = interlesion_variance[interlesion_variance < cutoff].index
    variance_ranks = interlesion_variance.rank(method='min').rename("interlesion_variance_rank")
    if plot:
        plt.hist(interlesion_variance, bins=20)
        plt.xlabel("Mean of intra-lesion variance / variance of intra-lesion means")
        plt.ylabel("Counts")
        # plt.savefig("eda/pertubation-intra-inter-variances.pdf")
    return interlesion_variance, cols

# variance, sel_fx_robust = select_by_interlesion_variance(rad_data_table_1mm_OWGL, cutoff=0.25)

def select_radiomics_features_elastic(train_df, outcomes_df, robustness_cutoff=0.15, outlier_cutoff=6, l1_strength=0.1):

    outlier_counts,  sel_fx_outlier = select_outlier_stable_features(train_df, cutoff=outlier_cutoff)
    variance_scores, sel_fx_robust  = select_by_interlesion_variance(train_df, cutoff=robustness_cutoff)
    fx_to_use = sorted(set(sel_fx_outlier).intersection(set(sel_fx_robust)))
    
    train_df = train_df[ train_df['job_tag']==RAD_JOB_TAG] \
        .drop(columns=['job_tag', 'site'])[fx_to_use]
    
    Y_train  = outcomes_df.loc[train_df.index, 'label']

    scaler  = PowerTransformer()        
    X_train = scaler.fit_transform(train_df)
    
    clf_lr =  LogisticRegression(penalty='elasticnet', random_state=0, max_iter=2500, solver='saga', l1_ratio=0.5, C=l1_strength, class_weight='balanced')
    clf_lr.fit(X_train, Y_train)
        
    l1_features = train_df.columns[np.where(clf_lr.coef_[0])[0]]

    df_coef = pd.DataFrame(clf_lr.coef_[0], index=train_df.columns, columns=['coef']).abs().sort_values(by='coef', ascending=False)

    return l1_features, df_coef


def select_standard_features_elastic(train_df, outcomes_df):
    
    train_df = train_df.dropna()
    
    Y_train  = outcomes_df.loc[train_df.index, 'label']

    scaler  = StandardScaler()        
    X_train = scaler.fit_transform(train_df)
    
    clf_lr =  LogisticRegression(penalty='elasticnet', max_iter=2500, solver='saga', l1_ratio=0.5, C=0.1, class_weight='balanced')
    clf_lr.fit(X_train, Y_train)
        
    l1_features = train_df.columns[np.where(clf_lr.coef_[0])[0]]
    
    return l1_features


class MultiLesionModel(nn.Module):
    """
    Impliment fit and eval methods for multi
    """
    def __init__(self, input_size, hidden_size = 8, alpha=0.0, beta=0.0, lr=0.01, steps=100, class_weight=None):
        super(MultiLesionModel, self).__init__()
        torch.manual_seed(42)
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.alpha = alpha
        self.beta = beta
        self.class_weight = class_weight
        self.steps = steps
        self.lr = lr

    def response_zscore(self, input, target=None):
        if self.training:
            threshold = find_optimal_cutoff(target.detach(), input.detach())
            threshold = torch.tensor(threshold)
            # print (classification_report(target.long().detach(), (input > threshold).long().detach()))
            
            self.mu  = threshold
            self.std = input.std(dim=0)
        else:
            pass

        return (input - self.mu) / self.std
        
    def fit(self, df_data, df_labels):
        self.train()

        # Fit scaler
        self.scaler  = RobustScaler()
        self.scaler.fit(df_data)

        data_inputs  = {}
        data_labels  = {}

        batch_index = df_labels.index
        n_batch = len(batch_index)

        for px in batch_index:
            data_inputs[px]  = torch.tensor(self.scaler.transform(df_data.loc[[px]])).float()
            data_labels[px]  = torch.tensor(df_labels.loc[px, 'label']).float()

        label_vector = df_labels['label'].values
        pos_class_weight = sum(label_vector==0) / sum(label_vector==1)

        self.milr = MILR(input_size=self.input_size, hidden_size=self.hidden_size)
        self.criterion  = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_class_weight))
        self.optimizer  = torch.optim.Adam(self.parameters(), lr=self.lr)   

        batch_index = batch_index.sort_values() # Needed to prevent numerical instability issues

        for i in range(self.steps):

            agg_loss = 0.

            self.optimizer.zero_grad()

            for px in batch_index:
                logit, attn_scores, risk_scores, embedding = self.milr(data_inputs[px])

                loss = self.criterion(logit.view(1,1), data_labels[px].view(1,1)) / n_batch

                loss.backward()
                
                agg_loss += loss.item()

            l2 = self.alpha * self.milr.get_l2_weight_sum()
            l2.backward()       

            self.optimizer.step()

        targets = []
        outputs = []
        for px in batch_index:
            logit, attn_scores, risk_scores, embedding = self.milr(data_inputs[px])
            outputs.append(logit)
            targets.append(data_labels[px])

        return self.response_zscore(torch.stack(outputs), torch.stack(targets)).detach().numpy()

    def predict_proba(self, df_data):
        self.eval()
       
        batch_index = df_data.index.unique()
        outputs = []

        for px in batch_index:
            data_input  = torch.tensor(self.scaler.transform(df_data.loc[[px]])).float()
            logit, attn_scores, risk_scores, embedding = self.milr(data_input)
            outputs.append(logit)

        calib_output = self.response_zscore(torch.stack(outputs)).detach().numpy()
        
        return pd.DataFrame(calib_output, index=batch_index, columns=['score'])


class MILR(nn.Module):
    """
    Impliment fit and 
    """
    def __init__(self, input_size, hidden_size = 8):
        super(MILR, self).__init__()
        torch.manual_seed(42)

        self.L = input_size    # Input features to attention mechanism
        self.H = hidden_size
        
        self.attn = nn.Linear(self.L, 1, bias=False) # Softmax is invarient to a bias term 
        self.rfct = nn.Linear(self.L, self.H, bias=True)
        
        self.intr = nn.Linear(self.H, 1, bias=True)
 
        self.sm   = nn.Softmax(dim=0)
        self.tanh = nn.Tanh()

        # self.reset_params()

    @staticmethod
    def weight_init(m, name=''):
        if isinstance(m, nn.Linear) and name in ['attn', 'rfct']:
            # Using tanh with fan in
            print (name + " with init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='sigmoid')")
            init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='sigmoid')
            if m.bias is not None: init.zeros_(m.bias)
            
    def reset_params(self):
        for name, m in self.named_modules():
            self.weight_init(m, name)

    def get_l2_weight_sum(self):
        return  torch.stack([p.norm(p=2) for n, p in self.named_parameters() if 'weight' in n]).sum() 
        
    def forward(self, input: torch.Tensor):
        "Takes input instances (batch dimension) and returns logit, Aterm, Cterm, and Eterm"
        Cterm = self.rfct(input)
        Aterm = self.attn(input)
        Eterm = torch.mm( self.sm(Aterm).transpose(1,0), self.tanh(Cterm)).view(self.H) 
        logit = self.intr(Eterm)

        # AdjRisk = Aterm.exp() * (Cterm) - self.rfct.bias

                

        return logit, Aterm, Cterm, Eterm


class SimpleMLP(nn.Module):
    def __init__(self, input_dim, output_dim):
        super (SimpleMLP, self).__init__()
        self.input_dim = input_dim
        
        if self.input_dim > 4:
            self.lin1 = nn.Linear(input_dim, input_dim // 2) 
            self.relu = nn.LeakyReLU()
            self.lin2 = nn.Linear(input_dim // 2, output_dim) 
        else:
            self.lin1 = nn.Linear(input_dim, output_dim) 
            
    def forward(self, input):
        if self.input_dim > 4:
            return self.lin2(self.relu(self.lin1(input)))
        else:
            return self.lin1(input)

class MaskedMultiModalLoader(Dataset):
    def __init__(self, list_X_inputs, mask_tensor, labels_tensor):
        self.list_X_inputs = list_X_inputs
        self.mask_tensor   = mask_tensor
        self.labels_tensor = labels_tensor
        
        assert len(set([x.shape[0] for x in list_X_inputs])) == 1
        assert list_X_inputs[0].shape[0] == mask_tensor.shape[0]
        assert list_X_inputs[0].shape[0] == labels_tensor.shape[0]
        self.nsamples =  list_X_inputs[0].shape[0]
        # print ("Total samples:", self.nsamples)

    def __len__(self):
        return self.nsamples

    def __getitem__(self, idx):
        list_X_batch = [x[idx] for x in self.list_X_inputs]
        mask_batch   = self.mask_tensor[idx]
        label_batch  = self.labels_tensor[idx]
        return list_X_batch, mask_batch, label_batch
            
        

class AttentionMatrix(nn.Module):
    def __init__(self, cross_modality_enabled=False, attention_gate_enabled=True):
        super(AttentionMatrix, self).__init__()
        torch.manual_seed(42)

        self.input_channel_shapes = []
        self.softplus = nn.Softplus()
        self.sigmoid  = nn.Sigmoid()
        self.tanh     = nn.Tanh()
        self.cross_modality_enabled = cross_modality_enabled
        self.attention_gate_enabled = attention_gate_enabled
        
        self.temp = nn.Parameter(torch.tensor([1.5]))
        
    def add_channel(self, channel_template):
        """ 
        Add a channel of shape channel_template
        """
        self.input_channel_shapes.append (channel_template.shape[1])
        self.n_input_channels = len(self.input_channel_shapes)
        
    def apply_temperature(self, input):
        return input
        
#         return self.sigmoid(-self.temp) * input + self.sigmoid(self.temp)

    def setup_matrix(self):
        """ 
        Create the linear layers needed to compute the risk scores and the attention scores.
        Called after all input modalities have been added with `add_channel`.
        """
        # ModuleList of the linear layers computing the risk score of each modality.
        # Each linear layer maps the features of one modality to a single risk score.
        self.l_attn_linears   = nn.ModuleList()
        # ModuleList of the linear layers computing the raw attention scores.
        # These layers are used to build the attention matrix between modalities.
        self.l_risk_linears   = nn.ModuleList()
        # Number of features of each modality. Used to normalise the attention scores.
        self.l_feature_factor = []

        # Loop over the shapes (number of features) of each added channel (modality).
        for channel_shape in self.input_channel_shapes:
            # Add a linear layer to l_risk_linears for the current modality.
            # It maps `channel_shape` features to 1 output (the risk score).
            self.l_risk_linears.append(nn.Linear(channel_shape, 1))
            # Store the number of features of the current modality for attention normalisation.
            self.l_feature_factor.append(torch.tensor([channel_shape]))
            
            # For each input modality we need linear layers that compute
            # how much attention it gives to ALL modalities (including itself).
            # So we add `n_input_channels` linear layers to l_attn_linears for each modality.
            for j in range(self.n_input_channels):
                self.l_attn_linears.append(nn.Linear(channel_shape, 1))
        
        # Initialise the bias of every linear layer to 0 to simplify early training.
        # The bias initialisation can be changed for a specific problem.
        for m in self.l_attn_linears:  torch.nn.init.zeros_(m.bias)
        for m in self.l_risk_linears:  torch.nn.init.zeros_(m.bias)
            
        # Reshape tuple for turning a list of 1-D attention scores
        # into a 3-D attention matrix (batch_size, n_modalities, n_modalities).
        self.reshape_tuple = (-1, self.n_input_channels, self.n_input_channels)
    
    def get_l2_weight_sum(self):
        return  torch.stack([p.norm(p=2) for n, p in self.named_parameters() if 'weight' in n]).sum() 
        
    def forward(self, inputs, mask):
        # Lists that store the risk scores and the raw attention scores
        attn_reduced = []
        risk_reduced = []
        
        matrix_index = 0
        
        # --- MASKING ---
        # mask (batch_size, n_modalities) tells which modalities are available for each sample in the batch
        linear_mask  = mask
        
        # Expand the 2-D mask to a 3-D mask (batch_size, n_modalities, n_modalities)
        # for use with the attention matrix.
        matrix_mask  = mask.reshape(-1, self.n_input_channels, 1).expand(-1, -1, self.n_input_channels)

        # If cross-modality attention is not allowed
        if not self.cross_modality_enabled:

            # Build an identity matrix that keeps only the main diagonal
            # of the attention matrix, i.e. each modality attends only to itself.
            identity_mask = torch.eye(self.n_input_channels)\
                .reshape(1, self.n_input_channels, self.n_input_channels)\
                .repeat(matrix_mask.shape[0], 1, 1)\
                .to(mask.device)

            # Apply identity_mask to remove the off-diagonal elements
            matrix_mask = identity_mask * matrix_mask
        
        # --- RISK AND ATTENTION SCORES ---
        # Outer loop: over each input modality
        for channel_index, input_channel in enumerate(inputs):
            
            # 1. RISK SCORE
            # Each modality has its own linear layer (l_risk_linears) that computes the risk score
            # from its features. The output is one scalar per sample.
            risk_reduced.append ( self.l_risk_linears[channel_index](input_channel) )
            
            # Inner loop: the influence of the current modality on every modality
            for j in range(self.n_input_channels):
                
                # 2. RAW ATTENTION SCORE
                # l_attn_linears holds N*N linear layers that compute the raw attention scores.
                # Divide by l_feature_factor (the number of features) to normalise,
                # so that a modality with more features does not get an unfairly larger attention score.
                attn_reduced.append ( self.l_attn_linears[matrix_index](input_channel) / self.l_feature_factor[channel_index].to(input_channel.device) )
                
                matrix_index += 1
        
        # --- COMBINE AND NORMALISE ---
        # 3. COMBINE THE RISK SCORES
        # Stack the risk scores from the list into a tensor (batch_size, n_modalities)
        risk_scores  = torch.cat( risk_reduced, axis=1 )
        # Apply tanh to bring the risk scores into [-1, 1] and apply the mask
        # so that unavailable modalities have a risk score of 0.
        risk_weights = linear_mask * self.tanh ( risk_scores ) # r_i = tanh(R)
        
        # 4. BUILD THE ATTENTION MATRIX
        # Stack the raw attention scores and reshape them into a 3-D matrix (batch_size, n_modalities, n_modalities)
        attn_matrix = torch.cat( attn_reduced, axis=1 ).reshape(self.reshape_tuple)
        # Apply softplus so the attention scores are non-negative, and apply matrix_mask.
        attn_matrix = matrix_mask * self.softplus ( attn_matrix )
        
        # 5. FINAL ATTENTION SCORE OF EACH MODALITY
        # Sum the attention scores over dim=1 to get one aggregated attention score per modality.
        # attn_matrix[b, i, j] is "the attention modality j gives to modality i".
        # .sum(dim=1) aggregates all the attention a modality receives from the others (and from itself).
        attn_scores = linear_mask * attn_matrix.sum(dim=1)
        
        # 6. NORMALISE THE ATTENTION WEIGHTS
        # L1-normalise (similar to softmax) so that the attention weights of the available modalities
        # sum to 1. These are the final weights a_i.
        attn_weight = F.normalize(attn_scores, p=1) # Attention a_i = score_i / sum(score_i)
            
        # --- FOR REGULARIZATION ---
        # L2 norms of the attention matrix and of the risk score vector.
        # They can be used in the loss to penalise large weights and help the model avoid overfitting.
        attn_norm   = attn_matrix.norm(p=2, dim=(1,2)).mean()
        risk_norm   = risk_scores.norm(p=2, dim=( 1 )).mean()

        # --- FINAL TOTAL RISK SCORE ---
        # 7. FINAL PREDICTED SCORE
        if self.attention_gate_enabled: 
            # The final risk score is the weighted sum of the modality risk scores.
            # The weights are the normalised attention weights.
            total_risk = torch.sum(risk_weights * attn_weight, dim=1) # Total Risk = sum (r_i * a_i)
        else:
             # If the attention gate is off, simply sum the risk scores (after tanh).
             total_risk = torch.sum(risk_weights, dim=1)

        return total_risk, risk_weights, attn_weight, attn_norm, risk_norm


class AttentionMatrixOvO(nn.Module):
    """
    One-Versus-Others (OvO) Attention Mechanism
    
    Unlike the original AttentionMatrix, OvO attention computes the attention weight of each modality
    by comparing it with all the other modalities (others). This creates a
    competitive mechanism between modalities.
    
    The attention weight of modality i is computed as:
    attention_i = sigmoid(score_i - mean(score_others))
    """
    def __init__(self, attention_gate_enabled=True):
        super(AttentionMatrixOvO, self).__init__()
        torch.manual_seed(42)

        self.input_channel_shapes = []
        self.softplus = nn.Softplus()
        self.sigmoid  = nn.Sigmoid()
        self.tanh     = nn.Tanh()
        self.attention_gate_enabled = attention_gate_enabled
        
    def add_channel(self, channel_template):
        """ 
        Add a channel of shape channel_template
        """
        self.input_channel_shapes.append (channel_template.shape[1])
        self.n_input_channels = len(self.input_channel_shapes)
        
    def setup_matrix(self):
        """ 
        Creates module lists:
            l_risk_linears: predict modality-specific risk score
            l_attn_linears: predict attention score for each modality (OvO)
        """
        self.l_attn_linears   = nn.ModuleList()
        self.l_risk_linears   = nn.ModuleList()
        self.l_feature_factor = []
        for channel_shape in self.input_channel_shapes:
            self.l_risk_linears.append   ( nn.Linear(channel_shape, 1) )
            self.l_attn_linears.append   ( nn.Linear(channel_shape, 1) )
            self.l_feature_factor.append ( torch.tensor([channel_shape]) )
        
        # Start with zero bias for simplicity
        for m in self.l_attn_linears:  torch.nn.init.zeros_(m.bias)
        for m in self.l_risk_linears:  torch.nn.init.zeros_(m.bias)
    
    def get_l2_weight_sum(self):
        return  torch.stack([p.norm(p=2) for n, p in self.named_parameters() if 'weight' in n]).sum() 
        
    def forward(self, inputs, mask):
        """
        Forward pass with the OvO attention mechanism
        
        Args:
            inputs: list of tensors, each tensor is one modality [batch_size, n_features]
            mask: Tensor [batch_size, n_modalities] telling which modalities are available
        
        Returns:
            total_risk: Combined risk score
            risk_weights: risk scores of each modality
            attn_weight: attention weights of each modality (OvO)
            attn_norm: Attention norm (for regularization)
            risk_norm: Risk norm (for regularization)
        """
        risk_reduced = []
        attn_scores_raw = []
        
        linear_mask = mask  # [batch_size, n_modalities]
        
        # Compute the risk scores and attention scores of each modality
        for channel_index, input_channel in enumerate(inputs):
            # Risk score of this modality
            risk_reduced.append(self.l_risk_linears[channel_index](input_channel))
            
            # Attention score of this modality (to be compared with the others)
            attn_score = self.l_attn_linears[channel_index](input_channel) / self.l_feature_factor[channel_index].to(input_channel.device)
            attn_scores_raw.append(attn_score)
        
        # Stack the scores
        risk_scores = torch.cat(risk_reduced, axis=1)  # [batch_size, n_modalities]
        risk_weights = linear_mask * self.tanh(risk_scores)  # r_i = tanh(R)
        
        attn_scores_raw = torch.cat(attn_scores_raw, axis=1)  # [batch_size, n_modalities]
        
        # OvO attention: each modality is compared with all the other modalities
        # attention_i = sigmoid(score_i - mean(score_others))
        batch_size = attn_scores_raw.shape[0]
        n_modalities = attn_scores_raw.shape[1]
        
        # Build a mask to compute the mean of the other modalities
        # For each modality i, compute the mean over all modalities j != i
        attn_ovo = []
        for i in range(n_modalities):
            # Score of modality i
            score_i = attn_scores_raw[:, i:i+1]  # [batch_size, 1]
            
            # Mean of the other modalities (j != i)
            # Mask that removes modality i
            others_mask = linear_mask.clone()
            others_mask[:, i] = 0  # remove modality i from the mean
            
            # Mean of the other modalities (only those with mask=1)
            score_others = attn_scores_raw.clone()
            score_others[:, i] = 0  # remove modality i
            n_others = others_mask.sum(dim=1, keepdim=True)  # number of other available modalities
            n_others = torch.clamp(n_others, min=1)  # avoid division by 0
            mean_others = (score_others * others_mask).sum(dim=1, keepdim=True) / n_others
            
            # OvO attention: sigmoid(score_i - mean_others)
            # If score_i > mean_others the attention is high, otherwise low
            ovo_score = self.sigmoid(score_i - mean_others)
            attn_ovo.append(ovo_score)
        
        attn_ovo_tensor = torch.cat(attn_ovo, dim=1)  # [batch_size, n_modalities]
        
        # Apply the mask and normalise
        attn_scores = linear_mask * self.softplus(attn_ovo_tensor)
        attn_weight = F.normalize(attn_scores, p=1, dim=1)  # normalise so the weights sum to 1
        
        # Norms for regularization
        attn_norm = attn_scores.norm(p=2, dim=1).mean()
        risk_norm = risk_scores.norm(p=2, dim=1).mean()
        
        # Combine the risks with the attention weights
        if self.attention_gate_enabled: 
            total_risk = torch.sum(risk_weights * attn_weight, dim=1)  # Total Risk = sum (r_i * a_i)
        else:
            total_risk = torch.sum(risk_weights, dim=1)
        
        # Return a mixing_matrix compatible with the original interface (used for visualization)
        # Build a 3-D matrix for compatibility with the original interface
        mixing_matrix = attn_weight.unsqueeze(2).expand(-1, -1, n_modalities) * attn_weight.unsqueeze(1).expand(-1, n_modalities, -1)
        
        return total_risk, risk_weights, mixing_matrix, attn_norm, risk_norm


class AttentionMatrixOvO_Softmax(nn.Module):
    """
    One-Versus-Others (OvO) attention mechanism with softmax
    
    Unlike AttentionMatrixOvO, which uses a sigmoid, this version uses softmax.
    Formula: softmax(score_i - mean(score_others)) over all modalities at once.
    """
    def __init__(self, attention_gate_enabled=True):
        super(AttentionMatrixOvO_Softmax, self).__init__()
        torch.manual_seed(42)

        self.input_channel_shapes = []
        self.softplus = nn.Softplus()
        self.softmax = nn.Softmax(dim=1)
        self.tanh = nn.Tanh()
        self.attention_gate_enabled = attention_gate_enabled
        
    def add_channel(self, channel_template):
        self.input_channel_shapes.append(channel_template.shape[1])
        self.n_input_channels = len(self.input_channel_shapes)
        
    def setup_matrix(self):
        self.l_attn_linears = nn.ModuleList()
        self.l_risk_linears = nn.ModuleList()
        self.l_feature_factor = []
        for channel_shape in self.input_channel_shapes:
            self.l_risk_linears.append(nn.Linear(channel_shape, 1))
            self.l_attn_linears.append(nn.Linear(channel_shape, 1))
            self.l_feature_factor.append(torch.tensor([channel_shape]))
        
        for m in self.l_attn_linears: torch.nn.init.zeros_(m.bias)
        for m in self.l_risk_linears: torch.nn.init.zeros_(m.bias)
    
    def get_l2_weight_sum(self):
        return torch.stack([p.norm(p=2) for n, p in self.named_parameters() if 'weight' in n]).sum()
        
    def forward(self, inputs, mask):
        risk_reduced = []
        attn_scores_raw = []
        linear_mask = mask
        
        for channel_index, input_channel in enumerate(inputs):
            risk_reduced.append(self.l_risk_linears[channel_index](input_channel))
            attn_score = self.l_attn_linears[channel_index](input_channel) / self.l_feature_factor[channel_index].to(input_channel.device)
            attn_scores_raw.append(attn_score)
        
        risk_scores = torch.cat(risk_reduced, axis=1)
        risk_weights = linear_mask * self.tanh(risk_scores)
        attn_scores_raw = torch.cat(attn_scores_raw, axis=1)
        
        batch_size = attn_scores_raw.shape[0]
        n_modalities = attn_scores_raw.shape[1]
        
        # Compute all differences at once
        ovo_differences = []
        for i in range(n_modalities):
            score_i = attn_scores_raw[:, i:i+1]
            others_mask = linear_mask.clone()
            others_mask[:, i] = 0
            score_others = attn_scores_raw.clone()
            score_others[:, i] = 0
            n_others = others_mask.sum(dim=1, keepdim=True)
            n_others = torch.clamp(n_others, min=1)
            mean_others = (score_others * others_mask).sum(dim=1, keepdim=True) / n_others
            ovo_diff = score_i - mean_others
            ovo_differences.append(ovo_diff)
        
        ovo_differences_tensor = torch.cat(ovo_differences, dim=1)
        ovo_differences_masked = ovo_differences_tensor.clone()
        ovo_differences_masked[linear_mask == 0] = -1e9
        
        # Softmax: the attention weights sum to 1 from the start
        attn_weight = self.softmax(ovo_differences_masked)
        attn_weight = attn_weight * linear_mask
        attn_weight = attn_weight / (attn_weight.sum(dim=1, keepdim=True) + 1e-9)
        
        attn_norm = attn_weight.norm(p=2, dim=1).mean()
        risk_norm = risk_scores.norm(p=2, dim=1).mean()
        
        if self.attention_gate_enabled: 
            total_risk = torch.sum(risk_weights * attn_weight, dim=1)
        else:
            total_risk = torch.sum(risk_weights, dim=1)
        
        mixing_matrix = attn_weight.unsqueeze(2).expand(-1, -1, n_modalities) * attn_weight.unsqueeze(1).expand(-1, n_modalities, -1)
        
        return total_risk, risk_weights, mixing_matrix, attn_norm, risk_norm


class MultiModalDynamicModel(nn.Module):
    def __init__(self, epochs=100, alpha=1.0, beta=1.0, lr=0.01, hidden_factor = 2, class_weight='balanced', print_on=50, cross_modality_enabled=False, no_scale=[], attention_gate_enabled=True):
        super(MultiModalDynamicModel, self).__init__()
        self.epochs  = epochs
        self.alpha   = alpha
        self.beta    = beta
        self.lr      = lr
        self.class_weight  = class_weight
        self.print_on = print_on
        self.cross_modality_enabled = cross_modality_enabled
        self.noscale=no_scale
        self.attention_gate_enabled = attention_gate_enabled
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    def response_zscore(self, input, target=None):

        if self.training:
            threshold = find_optimal_cutoff(target.detach(), input.detach())
            threshold = torch.tensor(threshold).to(self.device)
#             print (classification_report(target.long().detach(), (input > threshold).long().detach()))

            self.mu  = threshold
            self.std = input.std(dim=0)
        else:
            pass
#             print (f"Using fitted threshold, var: {self.mu.item():.2f}, {self.std.item():.2f}")

        return (input - self.mu) / self.std
        
    def fit(self, l_X_INPUTS, arr_MASK, vector_Y):
        self.train()
        
        l_X_INPUTS = copy.deepcopy(l_X_INPUTS)
        arr_MASK   = copy.deepcopy(arr_MASK)
        vector_Y   = copy.deepcopy(vector_Y)
                        
        self.dyam = AttentionMatrix(cross_modality_enabled=self.cross_modality_enabled, attention_gate_enabled=self.attention_gate_enabled)
        self.l_scalers = []
        
        for i, X in enumerate(l_X_INPUTS):
            
            # Make sure X contains numeric columns only
            # If X is a DataFrame, keep only its numeric columns
            if isinstance(X, pd.DataFrame):
                X = X.select_dtypes(include=[np.number]).values
            elif isinstance(X, np.ndarray):
                # Check whether there are non-numeric values
                try:
                    X = X.astype(np.float64)
                except (ValueError, TypeError):
                    # On error, try converting column by column
                    X_clean = []
                    for col_idx in range(X.shape[1]):
                        try:
                            col_data = pd.to_numeric(X[:, col_idx], errors='coerce')
                            if not col_data.isna().all():
                                X_clean.append(col_data.values)
                        except:
                            pass
                    if len(X_clean) > 0:
                        X = np.column_stack(X_clean)
                    else:
                        raise ValueError(f"Modality {i} has no valid numeric column")
            
            if i in self.noscale: 
                l_X_INPUTS[i] = torch.tensor(np.nan_to_num(X)).float().to(self.device)
            else:
                scaler  = RobustScaler() #PowerTransformer() #StandardScaler()        
                l_X_INPUTS[i] = torch.tensor(np.nan_to_num(scaler.fit_transform(X))).float().to(self.device)
                self.l_scalers.append ( scaler )
            self.dyam.add_channel (X)

            
        self.dyam.setup_matrix()
        self.to(self.device)
                
        mask    = torch.tensor(arr_MASK).float().to(self.device)
        targets = torch.tensor(vector_Y).float().to(self.device) # Need to be float with BCE

        self.criterion = nn.BCEWithLogitsLoss(pos_weight=sum(targets==0) / sum(targets==1))
        self.optimizer = torch.optim.Adam(self.parameters(), lr=self.lr)

        dataset = MaskedMultiModalLoader (l_X_INPUTS, mask, targets)
        loader  = DataLoader(dataset, batch_size=256, shuffle=True, drop_last=False )
        n_batch = len(loader)
        
        for i in range(self.epochs + 1):
            for b_inputs, b_mask, b_labels in loader:
                self.optimizer.zero_grad()

                output, risk_scores, mixing_matrix, ar2, rr2 = self.dyam(b_inputs, b_mask)

                loss   = self.criterion(output, b_labels)       
                l2     = self.dyam.get_l2_weight_sum()

        #             if (i % self.print_on)==0: print (f"Epoch: {i}, Loss: {loss.item():.2f}, L2: {l2.item():.2f}, AR2: {ar2.item():.2f}, RR2: {rr2.item():.2f}")

                total_loss = (loss + (self.alpha * l2) + (self.beta * ar2)) / n_batch
                total_loss.backward()

                self.optimizer.step()
            
        #  Final fit
        output, risk_scores, mixing_matrix, ar2, rr2 = self.dyam(l_X_INPUTS, mask)

        return self.response_zscore(output, targets).detach().cpu().numpy()

    def get_coefs(self, modality_list, modality_mask):
        coefs = torch.cat([x.weight.flatten() for x in self.dyam.l_risk_linears], dim=0).flatten().detach().cpu().numpy()

        columns = []
        for i, df in enumerate(modality_list): columns.extend(df.add_prefix("risk___" + modality_mask.columns[i] + '__').columns)

        df_coef = pd.DataFrame([coefs, np.sign(coefs)], columns=columns, index=['coef', 'sign'])

        return df_coef


    def predict_proba(self, l_X_INPUTS, arr_MASK):
        self.eval()
        
        l_X_INPUTS = copy.deepcopy(l_X_INPUTS)
        arr_MASK   = copy.deepcopy(arr_MASK)
        
        for i, X in enumerate(l_X_INPUTS):
            # Make sure X contains numeric columns only
            if isinstance(X, pd.DataFrame):
                X = X.select_dtypes(include=[np.number]).values
            elif isinstance(X, np.ndarray):
                try:
                    X = X.astype(np.float64)
                except (ValueError, TypeError):
                    X_clean = []
                    for col_idx in range(X.shape[1]):
                        try:
                            col_data = pd.to_numeric(X[:, col_idx], errors='coerce')
                            if not col_data.isna().all():
                                X_clean.append(col_data.values)
                        except:
                            pass
                    if len(X_clean) > 0:
                        X = np.column_stack(X_clean)
                    else:
                        raise ValueError(f"Modality {i} has no valid numeric column")
            
            if i in self.noscale: 
                l_X_INPUTS[i] = torch.tensor(np.nan_to_num(X)).float().to(self.device)
            else:
                l_X_INPUTS[i] = torch.tensor(np.nan_to_num(self.l_scalers[i].transform(X))).float().to(self.device)
                    
        mask = torch.tensor(arr_MASK).float().to(self.device)

        output, risk_scores, mixing_matrix, ar2, rr2 = self.dyam(l_X_INPUTS, mask)
        
        return self.response_zscore(output).detach().cpu().numpy()
    
    def get_summary_scores(self, l_X_INPUTS, arr_MASK):
        self.eval()
        
        l_X_INPUTS = copy.deepcopy(l_X_INPUTS)
        arr_MASK   = copy.deepcopy(arr_MASK)
        
        for i, X in enumerate(l_X_INPUTS):
            # Make sure X contains numeric columns only
            if isinstance(X, pd.DataFrame):
                X = X.select_dtypes(include=[np.number]).values
            elif isinstance(X, np.ndarray):
                try:
                    X = X.astype(np.float64)
                except (ValueError, TypeError):
                    X_clean = []
                    for col_idx in range(X.shape[1]):
                        try:
                            col_data = pd.to_numeric(X[:, col_idx], errors='coerce')
                            if not col_data.isna().all():
                                X_clean.append(col_data.values)
                        except:
                            pass
                    if len(X_clean) > 0:
                        X = np.column_stack(X_clean)
                    else:
                        raise ValueError(f"Modality {i} has no valid numeric column")
            
            if i in self.noscale: 
                l_X_INPUTS[i] = torch.tensor(np.nan_to_num(X)).float().to(self.device)
            else:
                l_X_INPUTS[i] = torch.tensor(np.nan_to_num(self.l_scalers[i].transform(X))).float().to(self.device)
                    
        mask = torch.tensor(arr_MASK).float().to(self.device)
        
        share_factor = mask.sum(dim=1, keepdim=True)

        output, risk_scores, mixing_matrix, ar2, rr2 = self.dyam(l_X_INPUTS, mask)
        
#         print (self.dyam.l_risk_linears[5].weight, self.dyam.l_risk_linears[5].bias)
#         print (self.dyam.l_attn_linears[35].weight, self.dyam.l_attn_linears[35].bias)
        
        attention_share = share_factor * mixing_matrix
        
#         print ("Validation risk scores:", risk_scores.detach().numpy())
#         print ("Validation attention:  ", attention_share.detach().numpy())
        
        return output.detach().cpu().numpy(), risk_scores.detach().cpu().numpy(), mixing_matrix.detach().cpu().numpy(), attention_share.detach().cpu().numpy()


class MultiModalDynamicModelOvO(nn.Module):
    """
    MultiModalDynamicModel with the One-Versus-Others attention mechanism
    
    Same as MultiModalDynamicModel but uses AttentionMatrixOvO instead of AttentionMatrix.
    """
    def __init__(self, epochs=100, alpha=1.0, beta=1.0, lr=0.01, hidden_factor = 2, class_weight='balanced', print_on=50, no_scale=[], attention_gate_enabled=True):
        super(MultiModalDynamicModelOvO, self).__init__()
        self.epochs  = epochs
        self.alpha   = alpha
        self.beta    = beta
        self.lr      = lr
        self.class_weight  = class_weight
        self.print_on = print_on
        self.noscale=no_scale
        self.attention_gate_enabled = attention_gate_enabled
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    def response_zscore(self, input, target=None):

        if self.training:
            threshold = find_optimal_cutoff(target.detach(), input.detach())
            threshold = torch.tensor(threshold).to(self.device)
            
            self.mu  = threshold
            self.std = input.std(dim=0)
        else:
            pass

        return (input - self.mu) / self.std
        
    def fit(self, l_X_INPUTS, arr_MASK, vector_Y):
        self.train()
        
        l_X_INPUTS = copy.deepcopy(l_X_INPUTS)
        arr_MASK   = copy.deepcopy(arr_MASK)
        vector_Y   = copy.deepcopy(vector_Y)
                        
        self.dyam = AttentionMatrixOvO(attention_gate_enabled=self.attention_gate_enabled)
        self.l_scalers = []
        
        for i, X in enumerate(l_X_INPUTS):
            
            # Make sure X contains numeric columns only
            # If X is a DataFrame, keep only its numeric columns
            if isinstance(X, pd.DataFrame):
                X = X.select_dtypes(include=[np.number]).values
            elif isinstance(X, np.ndarray):
                # Check whether there are non-numeric values
                try:
                    X = X.astype(np.float64)
                except (ValueError, TypeError):
                    # On error, try converting column by column
                    X_clean = []
                    for col_idx in range(X.shape[1]):
                        try:
                            col_data = pd.to_numeric(X[:, col_idx], errors='coerce')
                            if not col_data.isna().all():
                                X_clean.append(col_data.values)
                        except:
                            pass
                    if len(X_clean) > 0:
                        X = np.column_stack(X_clean)
                    else:
                        raise ValueError(f"Modality {i} has no valid numeric column")
            
            if i in self.noscale: 
                l_X_INPUTS[i] = torch.tensor(np.nan_to_num(X)).float().to(self.device)
            else:
                scaler  = RobustScaler()
                l_X_INPUTS[i] = torch.tensor(np.nan_to_num(scaler.fit_transform(X))).float().to(self.device)
                self.l_scalers.append ( scaler )
            self.dyam.add_channel (X)

            
        self.dyam.setup_matrix()
        self.to(self.device)
                
        mask    = torch.tensor(arr_MASK).float().to(self.device)
        targets = torch.tensor(vector_Y).float().to(self.device)

        self.criterion = nn.BCEWithLogitsLoss(pos_weight=sum(targets==0) / sum(targets==1))
        self.optimizer = torch.optim.Adam(self.parameters(), lr=self.lr)
        
        dataset = MaskedMultiModalLoader(l_X_INPUTS, mask, targets)
        loader  = DataLoader(dataset, batch_size=256, shuffle=True, drop_last=False)
        n_batch = len(loader)
        
        for i in range(self.epochs + 1):
            for b_inputs, b_mask, b_labels in loader:
                self.optimizer.zero_grad()

                output, risk_scores, mixing_matrix, ar2, rr2 = self.dyam(b_inputs, b_mask)

                loss   = self.criterion(output, b_labels)       
                l2     = self.dyam.get_l2_weight_sum()

                total_loss = (loss + (self.alpha * l2) + (self.beta * ar2)) / n_batch
                total_loss.backward()

                self.optimizer.step()
            
        #  Final fit
        output, risk_scores, mixing_matrix, ar2, rr2 = self.dyam(l_X_INPUTS, mask)

        return self.response_zscore(output, targets).detach().cpu().numpy()

    def get_coefs(self, modality_list, modality_mask):
        coefs = torch.cat([x.weight.flatten() for x in self.dyam.l_risk_linears], dim=0).flatten().detach().cpu().numpy()

        columns = []
        for i, df in enumerate(modality_list): columns.extend(df.add_prefix("risk___" + modality_mask.columns[i] + '__').columns)

        df_coef = pd.DataFrame([coefs, np.sign(coefs)], columns=columns, index=['coef', 'sign'])

        return df_coef

    def predict_proba(self, l_X_INPUTS, arr_MASK):
        self.eval()
        
        l_X_INPUTS = copy.deepcopy(l_X_INPUTS)
        arr_MASK   = copy.deepcopy(arr_MASK)
        
        for i, X in enumerate(l_X_INPUTS):
            # Make sure X contains numeric columns only
            if isinstance(X, pd.DataFrame):
                X = X.select_dtypes(include=[np.number]).values
            elif isinstance(X, np.ndarray):
                try:
                    X = X.astype(np.float64)
                except (ValueError, TypeError):
                    X_clean = []
                    for col_idx in range(X.shape[1]):
                        try:
                            col_data = pd.to_numeric(X[:, col_idx], errors='coerce')
                            if not col_data.isna().all():
                                X_clean.append(col_data.values)
                        except:
                            pass
                    if len(X_clean) > 0:
                        X = np.column_stack(X_clean)
                    else:
                        raise ValueError(f"Modality {i} has no valid numeric column")
            
            if i in self.noscale: 
                l_X_INPUTS[i] = torch.tensor(np.nan_to_num(X)).float().to(self.device)
            else:
                l_X_INPUTS[i] = torch.tensor(np.nan_to_num(self.l_scalers[i].transform(X))).float().to(self.device)
                    
        mask = torch.tensor(arr_MASK).float().to(self.device)

        output, risk_scores, mixing_matrix, ar2, rr2 = self.dyam(l_X_INPUTS, mask)

        return self.response_zscore(output).detach().cpu().numpy()
    
    def get_summary_scores(self, l_X_INPUTS, arr_MASK):
        self.eval()
        
        l_X_INPUTS = copy.deepcopy(l_X_INPUTS)
        arr_MASK   = copy.deepcopy(arr_MASK)
        
        for i, X in enumerate(l_X_INPUTS):
            # Make sure X contains numeric columns only
            if isinstance(X, pd.DataFrame):
                X = X.select_dtypes(include=[np.number]).values
            elif isinstance(X, np.ndarray):
                try:
                    X = X.astype(np.float64)
                except (ValueError, TypeError):
                    X_clean = []
                    for col_idx in range(X.shape[1]):
                        try:
                            col_data = pd.to_numeric(X[:, col_idx], errors='coerce')
                            if not col_data.isna().all():
                                X_clean.append(col_data.values)
                        except:
                            pass
                    if len(X_clean) > 0:
                        X = np.column_stack(X_clean)
                    else:
                        raise ValueError(f"Modality {i} has no valid numeric column")
            
            if i in self.noscale: 
                l_X_INPUTS[i] = torch.tensor(np.nan_to_num(X)).float().to(self.device)
            else:
                l_X_INPUTS[i] = torch.tensor(np.nan_to_num(self.l_scalers[i].transform(X))).float().to(self.device)
                    
        mask = torch.tensor(arr_MASK).float().to(self.device)
        
        share_factor = mask.sum(dim=1, keepdim=True)

        output, risk_scores, mixing_matrix, ar2, rr2 = self.dyam(l_X_INPUTS, mask)
        
        # The OvO mixing_matrix is already 3-D [batch_size, n_modalities, n_modalities]
        attention_share = share_factor.unsqueeze(2) * mixing_matrix
        
        return output.detach().cpu().numpy(), risk_scores.detach().cpu().numpy(), mixing_matrix.detach().cpu().numpy(), attention_share.detach().cpu().numpy()


class MultiModalDynamicModelOvO_Softmax(nn.Module):
    """
    MultiModalDynamicModel with OvO attention using softmax.

    Same as `MultiModalDynamicModelOvO` but uses `AttentionMatrixOvO_Softmax`
    instead of `AttentionMatrixOvO` (sigmoid).
    """
    def __init__(self, epochs=100, alpha=1.0, beta=1.0, lr=0.01, hidden_factor=2,
                 class_weight='balanced', print_on=50, no_scale=[], attention_gate_enabled=True):
        super(MultiModalDynamicModelOvO_Softmax, self).__init__()
        self.epochs = epochs
        self.alpha = alpha
        self.beta = beta
        self.lr = lr
        self.class_weight = class_weight
        self.print_on = print_on
        self.noscale = no_scale
        self.attention_gate_enabled = attention_gate_enabled
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    def response_zscore(self, input, target=None):
        if self.training:
            threshold = find_optimal_cutoff(target.detach(), input.detach())
            threshold = torch.tensor(threshold).to(self.device)
            self.mu = threshold
            self.std = input.std(dim=0)
        return (input - self.mu) / self.std

    def fit(self, l_X_INPUTS, arr_MASK, vector_Y):
        self.train()
        l_X_INPUTS = copy.deepcopy(l_X_INPUTS)
        arr_MASK = copy.deepcopy(arr_MASK)
        vector_Y = copy.deepcopy(vector_Y)

        self.dyam = AttentionMatrixOvO_Softmax(attention_gate_enabled=self.attention_gate_enabled)
        self.l_scalers = []

        for i, X in enumerate(l_X_INPUTS):
            if isinstance(X, pd.DataFrame):
                X = X.select_dtypes(include=[np.number]).values
            elif isinstance(X, np.ndarray):
                try:
                    X = X.astype(np.float64)
                except (ValueError, TypeError):
                    X_clean = []
                    for col_idx in range(X.shape[1]):
                        try:
                            col_data = pd.to_numeric(X[:, col_idx], errors='coerce')
                            if not col_data.isna().all():
                                X_clean.append(col_data.values)
                        except Exception:
                            pass
                    if len(X_clean) > 0:
                        X = np.column_stack(X_clean)
                    else:
                        raise ValueError(f"Modality {i} has no valid numeric column")

            if i in self.noscale:
                l_X_INPUTS[i] = torch.tensor(np.nan_to_num(X)).float().to(self.device)
            else:
                scaler = RobustScaler()
                l_X_INPUTS[i] = torch.tensor(np.nan_to_num(scaler.fit_transform(X))).float().to(self.device)
                self.l_scalers.append(scaler)
            self.dyam.add_channel(X)

        self.dyam.setup_matrix()
        self.to(self.device)
        mask = torch.tensor(arr_MASK).float().to(self.device)
        targets = torch.tensor(vector_Y).float().to(self.device)

        self.criterion = nn.BCEWithLogitsLoss(pos_weight=sum(targets == 0) / sum(targets == 1))
        self.optimizer = torch.optim.Adam(self.parameters(), lr=self.lr)

        dataset = MaskedMultiModalLoader(l_X_INPUTS, mask, targets)
        loader = DataLoader(dataset, batch_size=256, shuffle=True, drop_last=False)
        n_batch = len(loader)

        for _ in range(self.epochs + 1):
            for b_inputs, b_mask, b_labels in loader:
                self.optimizer.zero_grad()
                output, risk_scores, mixing_matrix, ar2, rr2 = self.dyam(b_inputs, b_mask)
                loss = self.criterion(output, b_labels)
                l2 = self.dyam.get_l2_weight_sum()
                total_loss = (loss + (self.alpha * l2) + (self.beta * ar2)) / n_batch
                total_loss.backward()
                self.optimizer.step()

        output, risk_scores, mixing_matrix, ar2, rr2 = self.dyam(l_X_INPUTS, mask)
        return self.response_zscore(output, targets).detach().cpu().numpy()

    def get_coefs(self, modality_list, modality_mask):
        coefs = torch.cat([x.weight.flatten() for x in self.dyam.l_risk_linears], dim=0).flatten().detach().cpu().numpy()
        columns = []
        for i, df in enumerate(modality_list):
            columns.extend(df.add_prefix("risk___" + modality_mask.columns[i] + '__').columns)
        df_coef = pd.DataFrame([coefs, np.sign(coefs)], columns=columns, index=['coef', 'sign'])
        return df_coef

    def predict_proba(self, l_X_INPUTS, arr_MASK):
        self.eval()
        l_X_INPUTS = copy.deepcopy(l_X_INPUTS)
        arr_MASK = copy.deepcopy(arr_MASK)

        for i, X in enumerate(l_X_INPUTS):
            if isinstance(X, pd.DataFrame):
                X = X.select_dtypes(include=[np.number]).values
            elif isinstance(X, np.ndarray):
                try:
                    X = X.astype(np.float64)
                except (ValueError, TypeError):
                    X_clean = []
                    for col_idx in range(X.shape[1]):
                        try:
                            col_data = pd.to_numeric(X[:, col_idx], errors='coerce')
                            if not col_data.isna().all():
                                X_clean.append(col_data.values)
                        except Exception:
                            pass
                    if len(X_clean) > 0:
                        X = np.column_stack(X_clean)
                    else:
                        raise ValueError(f"Modality {i} has no valid numeric column")

            if i in self.noscale:
                l_X_INPUTS[i] = torch.tensor(np.nan_to_num(X)).float().to(self.device)
            else:
                l_X_INPUTS[i] = torch.tensor(np.nan_to_num(self.l_scalers[i].transform(X))).float().to(self.device)

        mask = torch.tensor(arr_MASK).float()
        output, risk_scores, mixing_matrix, ar2, rr2 = self.dyam(l_X_INPUTS, mask)
        return self.response_zscore(output).detach().cpu().numpy()

    def get_summary_scores(self, l_X_INPUTS, arr_MASK):
        self.eval()
        l_X_INPUTS = copy.deepcopy(l_X_INPUTS)
        arr_MASK = copy.deepcopy(arr_MASK)

        for i, X in enumerate(l_X_INPUTS):
            if isinstance(X, pd.DataFrame):
                X = X.select_dtypes(include=[np.number]).values
            elif isinstance(X, np.ndarray):
                try:
                    X = X.astype(np.float64)
                except (ValueError, TypeError):
                    X_clean = []
                    for col_idx in range(X.shape[1]):
                        try:
                            col_data = pd.to_numeric(X[:, col_idx], errors='coerce')
                            if not col_data.isna().all():
                                X_clean.append(col_data.values)
                        except Exception:
                            pass
                    if len(X_clean) > 0:
                        X = np.column_stack(X_clean)
                    else:
                        raise ValueError(f"Modality {i} has no valid numeric column")

            if i in self.noscale:
                l_X_INPUTS[i] = torch.tensor(np.nan_to_num(X)).float().to(self.device)
            else:
                l_X_INPUTS[i] = torch.tensor(np.nan_to_num(self.l_scalers[i].transform(X))).float().to(self.device)

        mask = torch.tensor(arr_MASK).float()
        share_factor = mask.sum(dim=1, keepdim=True)
        output, risks, attentions, _, _ = self.dyam(l_X_INPUTS, mask)
        attention_share = share_factor * attentions
        return output.detach().numpy(), risks.detach().numpy(), attentions.detach().numpy(), attention_share.detach().numpy()


class GatedMultimodalUnitFusion(nn.Module):
    def __init__(self, num_modalities, encoded_feature_dim):
        super().__init__()
        self.num_modalities = num_modalities
        self.gating_networks = nn.ModuleList()

        for _ in range(num_modalities):
            self.gating_networks.append(
                nn.Sequential(
                    nn.Linear(encoded_feature_dim, 1),
                    nn.Sigmoid()
                )
            )

    def forward(self, encoded_features, individual_risk_predictors):
        gated_risks = []
        all_gate_values = []

        for i in range(self.num_modalities):
            h_i = encoded_features[i]

            gate_value_i = self.gating_networks[i](h_i)
            all_gate_values.append(gate_value_i)

            gated_h_i = gate_value_i * h_i

            risk_i = individual_risk_predictors[i](gated_h_i)
            gated_risks.append(risk_i)

        total_risk = torch.sum(torch.cat(gated_risks, dim=1), dim=1)

        risk_weights_output = torch.cat(gated_risks, dim=1)
        attn_weight_output = torch.cat(all_gate_values, dim=1)

        attn_norm_val = torch.tensor(0.0, device=total_risk.device)
        for gate_net in self.gating_networks:
            for param in gate_net.parameters():
                if param.requires_grad:
                    attn_norm_val += param.norm(p=2)

        risk_norm_val = torch.tensor(0.0, device=total_risk.device)
        for risk_pred in individual_risk_predictors:
            for param in risk_pred.parameters():
                if param.requires_grad:
                    risk_norm_val += param.norm(p=2)

        # Return gate values (attentions) directly for downstream summary/visualization.
        # Shapes:
        # - total_risk: (batch,)
        # - risk_weights_output: (batch, n_modalities)
        # - attn_weight_output (gate values): (batch, n_modalities)
        return total_risk, risk_weights_output, attn_weight_output, attn_norm_val, risk_norm_val


class MultiModalDynamicModelGMU(nn.Module):
    def __init__(self, epochs=100, alpha=1.0, beta=1.0, lr=0.01, hidden_dims=16,
                 class_weight='balanced', print_on=50, no_scale=[], attention_gate_enabled=True):
        super(MultiModalDynamicModelGMU, self).__init__()
        self.epochs  = epochs
        self.alpha   = alpha
        self.beta    = beta
        self.lr      = lr
        self.class_weight  = class_weight
        self.print_on = print_on
        self.noscale=no_scale
        self.attention_gate_enabled = attention_gate_enabled
        self.hidden_dims = hidden_dims

        self.feature_encoders = nn.ModuleList()
        self.risk_predictors = nn.ModuleList()
        self.num_modalities = 0
        self.l_scalers = []
        self.gmu_fusion_module = None
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    def response_zscore(self, input, target=None):
        if self.training:
            threshold = find_optimal_cutoff(target.detach(), input.detach())
            threshold = torch.tensor(threshold).to(self.device)
            self.mu  = threshold
            self.std = input.std(dim=0)
        return (input - self.mu) / self.std

    def fit(self, l_X_INPUTS, arr_MASK, vector_Y):
        self.train()

        l_X_INPUTS = copy.deepcopy(l_X_INPUTS)
        arr_MASK   = copy.deepcopy(arr_MASK)
        vector_Y   = copy.deepcopy(vector_Y)

        self.num_modalities = len(l_X_INPUTS)

        self.feature_encoders = nn.ModuleList()
        self.risk_predictors = nn.ModuleList()
        self.l_scalers = []

        for i, X_modality_raw in enumerate(l_X_INPUTS):
            if isinstance(X_modality_raw, pd.DataFrame):
                X_cleaned = X_modality_raw.select_dtypes(include=[np.number]).values
            elif isinstance(X_modality_raw, np.ndarray):
                try:
                    X_cleaned = X_modality_raw.astype(np.float64)
                except (ValueError, TypeError):
                    X_clean_cols = []
                    for col_idx in range(X_modality_raw.shape[1]):
                        try:
                            col_data = pd.to_numeric(X_modality_raw[:, col_idx], errors='coerce')
                            if not col_data.isna().all():
                                X_clean_cols.append(col_data.values)
                        except:
                            pass
                    if len(X_clean_cols) > 0:
                        X_cleaned = np.column_stack(X_clean_cols)
                    else:
                        raise ValueError(f"Modality {i} has no valid numeric columns after cleaning.")
            else:
                raise ValueError(f"Unsupported input type for modality {i}: {type(X_modality_raw)}")

            if i in self.noscale: 
                l_X_INPUTS[i] = torch.tensor(np.nan_to_num(X_cleaned)).float().to(self.device)
                input_dim = X_cleaned.shape[1]
            else:
                scaler  = RobustScaler()
                l_X_INPUTS[i] = torch.tensor(np.nan_to_num(scaler.fit_transform(X_cleaned))).float().to(self.device)
                self.l_scalers.append ( scaler )
                input_dim = X_cleaned.shape[1]

            self.feature_encoders.append(
                nn.Sequential(
                    nn.Linear(input_dim, self.hidden_dims),
                    nn.ReLU(),
                    nn.Dropout(0.5) 
                )
            )
            self.risk_predictors.append(
                nn.Linear(self.hidden_dims, 1)
            )

        self.gmu_fusion_module = GatedMultimodalUnitFusion(self.num_modalities, self.hidden_dims)
        self.to(self.device)

        mask    = torch.tensor(arr_MASK).float().to(self.device)
        targets = torch.tensor(vector_Y).float().to(self.device)

        self.criterion = nn.BCEWithLogitsLoss(pos_weight=sum(targets==0) / sum(targets==1))
        self.optimizer = torch.optim.Adam(self.parameters(), lr=self.lr)

        dataset = MaskedMultiModalLoader (l_X_INPUTS, mask, targets)
        loader  = DataLoader(dataset, batch_size=256, shuffle=True, drop_last=False )
        n_batch = len(loader)

        for i in range(self.epochs + 1):
            for b_inputs, b_mask, b_labels in loader:
                self.optimizer.zero_grad()

                output, risk_scores_output, gate_values, attn_norm_val, risk_norm_val = self.forward(b_inputs)

                loss   = self.criterion(output, b_labels)       
                l2     = self.get_l2_weight_sum()

                total_loss = (loss + (self.alpha * l2) + (self.beta * attn_norm_val) + (self.beta * risk_norm_val)) / n_batch
                total_loss.backward()

                self.optimizer.step()

        output, risk_scores_output, gate_values, _, _ = self.forward(l_X_INPUTS)

        return self.response_zscore(output, targets).detach().cpu().numpy()

    def get_l2_weight_sum(self):
        l2_sum = torch.tensor(0.0, device=next(self.parameters()).device)
        for param in self.parameters():
            if param.requires_grad:
                l2_sum += param.norm(p=2)
        return l2_sum

    def forward(self, x):
        encoded_features = []
        for i in range(self.num_modalities):
            encoded_features.append(self.feature_encoders[i](x[i]))

        total_risk, risk_weights_output, gate_values, attn_norm_val, risk_norm_val = self.gmu_fusion_module(
            encoded_features, self.risk_predictors
        )

        return total_risk, risk_weights_output, gate_values, attn_norm_val, risk_norm_val

    def get_coefs(self, modality_list, modality_mask):
        coefs = []
        columns = []
        for i, risk_pred_linear in enumerate(self.risk_predictors):
            coefs.extend(risk_pred_linear.weight.flatten().detach().cpu().numpy())
            columns.extend([f"risk___{modality_mask.columns[i]}__hidden_feat_{j}" for j in range(self.hidden_dims)])

        df_coef = pd.DataFrame([coefs, np.sign(coefs)], columns=columns, index=['coef', 'sign'])
        return df_coef

    def predict_proba(self, l_X_INPUTS, arr_MASK):
        self.eval()

        l_X_INPUTS = copy.deepcopy(l_X_INPUTS)
        arr_MASK   = copy.deepcopy(arr_MASK)

        for i, X_modality_raw in enumerate(l_X_INPUTS):
            if isinstance(X_modality_raw, pd.DataFrame):
                X_cleaned = X_modality_raw.select_dtypes(include=[np.number]).values
            elif isinstance(X_modality_raw, np.ndarray):
                try:
                    X_cleaned = X_modality_raw.astype(np.float64)
                except (ValueError, TypeError):
                    X_clean_cols = []
                    for col_idx in range(X_modality_raw.shape[1]):
                        try:
                            col_data = pd.to_numeric(X_modality_raw[:, col_idx], errors='coerce')
                            if not col_data.isna().all():
                                X_clean_cols.append(col_data.values)
                        except:
                            pass
                    if len(X_clean_cols) > 0:
                        X_cleaned = np.column_stack(X_clean_cols)
                    else:
                        raise ValueError(f"Modality {i} has no valid numeric columns after cleaning.")
            else:
                raise ValueError(f"Unsupported input type for modality {i}: {type(X_modality_raw)}")

            if i in self.noscale: 
                l_X_INPUTS[i] = torch.tensor(np.nan_to_num(X_cleaned)).float().to(self.device)
            else:
                l_X_INPUTS[i] = torch.tensor(np.nan_to_num(self.l_scalers[i].transform(X_cleaned))).float()

        mask = torch.tensor(arr_MASK).float()

        output, _, _, _, _ = self.forward(l_X_INPUTS)

        return self.response_zscore(output).detach().cpu().numpy()

    def get_summary_scores(self, l_X_INPUTS, arr_MASK):
        self.eval()

        l_X_INPUTS = copy.deepcopy(l_X_INPUTS)
        arr_MASK   = copy.deepcopy(arr_MASK)

        for i, X_modality_raw in enumerate(l_X_INPUTS):
            if isinstance(X_modality_raw, pd.DataFrame):
                X_cleaned = X_modality_raw.select_dtypes(include=[np.number]).values
            elif isinstance(X_modality_raw, np.ndarray):
                try:
                    X_cleaned = X_modality_raw.astype(np.float64)
                except (ValueError, TypeError):
                    X_clean_cols = []
                    for col_idx in range(X_modality_raw.shape[1]):
                        try:
                            col_data = pd.to_numeric(X_modality_raw[:, col_idx], errors='coerce')
                            if not col_data.isna().all():
                                X_clean_cols.append(col_data.values)
                        except:
                            pass
                    if len(X_clean_cols) > 0:
                        X_cleaned = np.column_stack(X_clean_cols)
                    else:
                        raise ValueError(f"Modality {i} has no valid numeric columns after cleaning.")
            else:
                raise ValueError(f"Unsupported input type for modality {i}: {type(X_modality_raw)}")

            if i in self.noscale: 
                l_X_INPUTS[i] = torch.tensor(np.nan_to_num(X_cleaned)).float().to(self.device)
            else:
                l_X_INPUTS[i] = torch.tensor(np.nan_to_num(self.l_scalers[i].transform(X_cleaned))).float()

        mask = torch.tensor(arr_MASK).float()

        share_factor = mask.sum(dim=1, keepdim=True)

        output, risks, attentions, _, _ = self.forward(l_X_INPUTS)

        attention_share = share_factor * attentions 

        return output.detach().numpy(), risks.detach().numpy(), attentions.detach().numpy(), attention_share.detach().numpy()
def get_summary_df(d_summarys):
    df = pd.DataFrame(d_summarys).T.dropna()
    df['score_norm'] = (df['score'] - df['score'].min()) / (df['score'].max() - df['score'].min())
    df['error'] = abs(df['label'] - df['score_norm'])
    df = df.sort_values(['label', 'score'])
    return df


def generate_panel_figure(df):

    print (len(df), df.columns)

    print (classification_report(df['label'], df['score'] > 0))

    for fx in df.columns[df.columns.str.contains('risk')]:

        auc, ci = auc_roc_ci((df['label']), df[fx], 0.95)
        print ("Post-fit [{0}] AUC = {1:.3f} +/- {2:.3f} 95% CL".format(fx, auc, (ci[1] - ci[0]) / 2.0) )

    plt.figure(figsize=(15, 20))

    low_err  = df['error'] <  0.5
    high_err = df['error'] >= 0.5

    print (sum(low_err), sum(high_err))

    plt.subplot(1,3,1)

    sns.heatmap(df.loc[:, ['score','label']], cmap="vlag", center=0)
    plt.subplot(1,3,2)
    sns.heatmap(df.loc[:, df.columns.str.contains('risk')], cmap="vlag")
    plt.subplot(1,3,3)

    df[df==0] = np.nan
    sns.heatmap(df.loc[:, df.columns.str.contains('attn')])
    plt.tight_layout()

def generate_lifelines_qcut(df, df_clinical, col='score', custom_bins=None, swap=False, panel=None):
    print ("Running quartile KM fit on", col)

    df_clinical =  df_clinical.loc[df.index]

    plt.figure(figsize=(8,8))

    if custom_bins:
        q1 = df[col].between(custom_bins[0], custom_bins[1])
        q2 = df[col].between(custom_bins[1], custom_bins[2])
        q3 = df[col].between(custom_bins[2], custom_bins[3])
        q4 = df[col].between(custom_bins[3], custom_bins[4])

    else:
        q1 = pd.qcut(df[col], 4, labels=False) == 0
        q2 = pd.qcut(df[col], 4, labels=False) == 1
        q3 = pd.qcut(df[col], 4, labels=False) == 2
        q4 = pd.qcut(df[col], 4, labels=False) == 3

    if swap:
        q1, q2, q3, q4 = q4, q3, q2, q1

    results = logrank_test(
        df_clinical.loc[q1,'pfs'], 
        df_clinical.loc[q4,'pfs'], 
        event_observed_A=df_clinical.loc[q1,'pfs_censor'], 
        event_observed_B=df_clinical.loc[q4,'pfs_censor'])

    pvalue_q1_q4= (np.log10(results.p_value))

    results = logrank_test(
        df_clinical.loc[q1,'pfs'], 
        df_clinical.loc[q2,'pfs'], 
        event_observed_A=df_clinical.loc[q1,'pfs_censor'], 
        event_observed_B=df_clinical.loc[q2,'pfs_censor'])

    pvalue_q1_q2= (np.log10(results.p_value))

    results = logrank_test(
        df_clinical.loc[q3,'pfs'], 
        df_clinical.loc[q4,'pfs'], 
        event_observed_A=df_clinical.loc[q3,'pfs_censor'], 
        event_observed_B=df_clinical.loc[q4,'pfs_censor'])

    pvalue_q3_q4= (np.log10(results.p_value))

    results = logrank_test(
        df_clinical.loc[q2,'pfs'], 
        df_clinical.loc[q3,'pfs'], 
        event_observed_A=df_clinical.loc[q2,'pfs_censor'], 
        event_observed_B=df_clinical.loc[q3,'pfs_censor'])

    pvalue_q2_q3= (np.log10(results.p_value))

    kmf_low = KaplanMeierFitter()
    kmf_low.fit(df_clinical.loc[q1, 'pfs'],  event_observed=df_clinical.loc[q1]['pfs_censor'], label="Q1")
    kmf_low.plot(show_censors=True, c=sns.color_palette("husl", 4)[0], linewidth=2.5, censor_styles={'ms': 5, 'marker': 's'})
    plt.xlim(-1,12)
    apply_style()
    
    kmf_q2 = KaplanMeierFitter()
    kmf_q2.fit(df_clinical.loc[q2, 'pfs'],  event_observed=df_clinical.loc[q2]['pfs_censor'], label="Q2")
    kmf_q2.plot(show_censors=True, c=sns.color_palette("husl", 4)[1], linewidth=2.5, censor_styles={'ms': 5, 'marker': 's'})
    plt.xlim(-1,12)
    apply_style()
        
    kmf_q3 = KaplanMeierFitter()
    kmf_q3.fit(df_clinical.loc[q3, 'pfs'], event_observed=df_clinical.loc[q3]['pfs_censor'], label="Q3")
    kmf_q3.plot(show_censors=True, c=sns.color_palette("husl", 4)[2], linewidth=2.5, censor_styles={'ms': 5, 'marker': 's'})
    plt.xlim(-1,12)
    apply_style()

    kmf_high = KaplanMeierFitter()
    kmf_high.fit(df_clinical.loc[q4, 'pfs'], event_observed=df_clinical.loc[q4]['pfs_censor'], label="Q4")
    ax = kmf_high.plot(show_censors=True, c=sns.color_palette("husl", 4)[3], linewidth=2.5, censor_styles={'ms': 5, 'marker': 's'})
    plt.xlim(-1,12)
    apply_style()
    plt.xlabel('PFS (months)')

    df_summary = pd.concat(
        (kmf_low.event_table.add_prefix('Q1__'), 
        kmf_q2.event_table.add_prefix('Q2__'), 
        kmf_q3.event_table.add_prefix('Q3__'), 
        kmf_high.event_table.add_prefix('Q4__')), axis=1)
    if panel is not None:
        df_summary.to_excel(f'./excel/{panel}.xlsx', sheet_name=panel)

    from matplotlib.legend_handler import HandlerBase

    class AnyObjectHandlerQ1(HandlerBase):
        def create_artists(self, legend, orig_handle, x0, y0, width, height, fontsize, trans):
            l1 = plt.Line2D([x0,y0+width], [0.7*height,0.7*height], linewidth=2.5, color=sns.color_palette("husl", 4)[0])
            l2 = plt.Line2D([x0,y0+width], [0.3*height,0.3*height], linewidth=2.5, color=sns.color_palette("husl", 4)[3])
            return [l1, l2]
    class AnyObjectHandlerQ2(HandlerBase):
        def create_artists(self, legend, orig_handle, x0, y0, width, height, fontsize, trans):
            l1 = plt.Line2D([x0,y0+width], [0.7*height,0.7*height], linewidth=2.5, color=sns.color_palette("husl", 4)[0])
            l2 = plt.Line2D([x0,y0+width], [0.3*height,0.3*height], linewidth=2.5, color=sns.color_palette("husl", 4)[1])
            return [l1, l2]

    class AnyObjectHandlerQ3(HandlerBase):
        def create_artists(self, legend, orig_handle, x0, y0, width, height, fontsize, trans):
            l1 = plt.Line2D([x0,y0+width], [0.7*height,0.7*height], linewidth=2.5, color=sns.color_palette("husl", 4)[1])
            l2 = plt.Line2D([x0,y0+width], [0.3*height,0.3*height], linewidth=2.5, color=sns.color_palette("husl", 4)[2])
            return [l1, l2]

    class AnyObjectHandlerQ4(HandlerBase):
        def create_artists(self, legend, orig_handle, x0, y0, width, height, fontsize, trans):
            l1 = plt.Line2D([x0,y0+width], [0.7*height,0.7*height], linewidth=2.5, color=sns.color_palette("husl", 4)[2])
            l2 = plt.Line2D([x0,y0+width], [0.3*height,0.3*height], linewidth=2.5, color=sns.color_palette("husl", 4)[3])
            return [l1, l2]

    plt.legend([
            AnyObjectHandlerQ1, 
            AnyObjectHandlerQ2,
            AnyObjectHandlerQ3,
            AnyObjectHandlerQ4,
        ], 
        [
            rf'Q1 vs. Q4 log$_{{10}}(p) = {pvalue_q1_q4:.2f}$', 
            rf'Q1 vs. Q2 log$_{{10}}(p) = {pvalue_q1_q2:.2f}$',
            rf'Q2 vs. Q3 log$_{{10}}(p) = {pvalue_q2_q3:.2f}$',
            rf'Q3 vs. Q4 log$_{{10}}(p) = {pvalue_q3_q4:.2f}$',
        ], 
        handler_map={
            AnyObjectHandlerQ1: AnyObjectHandlerQ1(), 
            AnyObjectHandlerQ2: AnyObjectHandlerQ2(),
            AnyObjectHandlerQ3: AnyObjectHandlerQ3(),
            AnyObjectHandlerQ4: AnyObjectHandlerQ4(),
        },
        prop={'size': FONT_BASE['size']*.75},
        frameon=False
    )


    add_at_risk_counts(kmf_low, kmf_high, ax=ax)
    
    print (results)


def generate_lifelines_tcut(df, df_clinical, col='score'):

    df_clinical =  df_clinical.loc[df.index]

    plt.figure(figsize=(8, 8))
    q1 = pd.qcut(df[col], 3, labels=False) == 0
    q2 = pd.qcut(df[col], 3, labels=False) == 1
    q3 = pd.qcut(df[col], 3, labels=False) == 2

    kmf_low = KaplanMeierFitter()
    kmf_low.fit(df_clinical.loc[q1, 'pfs'],  event_observed=df_clinical.loc[q1]['pfs_censor'], label="Q1")
    kmf_low.plot(show_censors=True, c=sns.color_palette("husl", 4)[0], censor_styles={'ms': 5, 'marker': 's'})
    plt.xlim(0,12)
    apply_style()
    
    kmf_q2 = KaplanMeierFitter()
    kmf_q2.fit(df_clinical.loc[q2, 'pfs'],  event_observed=df_clinical.loc[q2]['pfs_censor'], label="Q2")
    kmf_q2.plot(show_censors=True, c=sns.color_palette("husl", 4)[1], censor_styles={'ms': 5, 'marker': 's'})
    plt.xlim(0,12)
    apply_style()
        
    kmf_q3 = KaplanMeierFitter()
    kmf_q3.fit(df_clinical.loc[q3, 'pfs'], event_observed=df_clinical.loc[q3]['pfs_censor'], label="Q3")
    ax = kmf_q3.plot(show_censors=True, c=sns.color_palette("husl", 4)[2], censor_styles={'ms': 5, 'marker': 's'})
    plt.xlim(0,12)
    apply_style()

    plt.xlabel('PFS (months)')




    results = logrank_test(
        df_clinical.loc[q1,'pfs'], 
        df_clinical.loc[q4,'pfs'], 
        event_observed_A=df_clinical.loc[q1,'pfs_censor'], 
        event_observed_B=df_clinical.loc[q4,'pfs_censor'])

    print (results)

def generate_lifelines_binary(df, df_clinical, col='score', threshold=0, panel=None):
    print ("Running binary KM fit on", col)

    df_clinical =  df_clinical.loc[df.index]

    if threshold == 'median':
        threshold = df[col].median()
    if threshold == 'mean':
        threshold = df[col].mean()
    if threshold == 'auc':
         threshold = find_optimal_cutoff(df_clinical['label'], df[col])[0]

    print ("Threshold=", threshold)
    plt.figure(figsize=(8,8))
    q1 = df[col] >  threshold
    q2 = df[col] <= threshold


    kmf_low = KaplanMeierFitter()
    kmf_low.fit(df_clinical.loc[q1, 'pfs'],  event_observed=df_clinical.loc[q1]['pfs_censor'], label="Above Threshold")
    ax = kmf_low.plot(show_censors=True, c='#a6bddb', linewidth=2.5, censor_styles={'ms': 5, 'marker': 's'})
    apply_style()

    kmf_high = KaplanMeierFitter()
    kmf_high.fit(df_clinical.loc[q2, 'pfs'],  event_observed=df_clinical.loc[q2]['pfs_censor'], label="Below Threshold")
    ax = kmf_high.plot(show_censors=True, c='#0570b0', linewidth=2.5, censor_styles={'ms': 5, 'marker': 's'})
    apply_style()

    df_summary = pd.concat((kmf_low.event_table.add_prefix('below_threshold__'), kmf_high.event_table.add_prefix('above_threshold__')), axis=1)
    if panel is not None:
        df_summary.to_excel(f'./excel/{panel}.xlsx', sheet_name=panel)

    plt.xlabel('PFS (months)')

    results = logrank_test(
        df_clinical.loc[q1,'pfs'], 
        df_clinical.loc[q2,'pfs'], 
        event_observed_A=df_clinical.loc[q1,'pfs_censor'], 
        event_observed_B=df_clinical.loc[q2,'pfs_censor'])

    pvalue_bin= (np.log10(results.p_value))


    from matplotlib.legend_handler import HandlerBase

    class AnyObjectHandlerBin(HandlerBase):
        def create_artists(self, legend, orig_handle, x0, y0, width, height, fontsize, trans):
            l1 = plt.Line2D([x0,y0+width], [0.7*height,0.7*height], linewidth=2.5, color='#a6bddb')
            l2 = plt.Line2D([x0,y0+width], [0.3*height,0.3*height], linewidth=2.5, color='#0570b0')
            return [l1, l2]

    plt.legend([
            AnyObjectHandlerBin, 
        ], 
        [
            rf'Above/Below Thershold log$_{{10}}(p) = {pvalue_bin:.2f}$', 
        ], 
        handler_map={
            AnyObjectHandlerBin: AnyObjectHandlerBin(), 
        },
        prop={'size': FONT_BASE['size']*.75},
        frameon=False
    )
    print (results)
    add_at_risk_counts(kmf_low, kmf_high, ax=ax)

    df_clinical['pfs']

        

def l1_filter_features_list(modality_list, df_input, df_outcome, exclude_index, position, robustness_cutoff=0.15, outlier_cutoff=6, l1_strength=1.0):


    features, df_coef = select_radiomics_features_elastic(df_input.drop(index=exclude_index, errors='ignore'), df_outcome, robustness_cutoff=robustness_cutoff, outlier_cutoff=outlier_cutoff, l1_strength=l1_strength) 
    modality_list[position] = modality_list[position][features]
    return df_coef

def l1_filter_features_df(df_modality, df_input, df_outcome, exclude_index, robustness_cutoff=0.15, outlier_cutoff=6, l1_strength=1.0):

    features, df_coef = select_radiomics_features_elastic(df_input.drop(index=exclude_index, errors='ignore'), df_outcome, robustness_cutoff=robustness_cutoff, outlier_cutoff=outlier_cutoff, l1_strength=l1_strength) 
    # print (df_coef)
    return df_modality[features]
    return df_coef

def generate_l1_plot(modality_list_in, modality_mask, outcomes, pos, filter, folds=10):

    kf = KFold(n_splits=folds, random_state=0, shuffle=True)
    for fold, (train, test) in enumerate(tqdm(list(kf.split(outcomes.index)), file=sys.stdout)):
        modality_list = [df.copy(deep=True) for df in modality_list_in]

        train_px = outcomes.index[train]
        valid_px  = outcomes.index[test]

        df = l1_filter_features_list(modality_list, filter['l1_selection_df'], outcomes, valid_px, pos, **filter['kwargs'])
        
def set_global_seed(seed=42):
    import torch
    import numpy as np
    import random
    import os
    os.environ['PYTHONHASHSEED'] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def train(modality_list_in, modality_mask, outcomes, l1_dfs_filter, model_params, folds=10, seed=42):
    set_global_seed(seed)
#     The train function trains the multimodal model (MultiModalDynamicModel) with cross-validation over several feature types (modalities) at once. Step by step:

# Initialise the result variables:

# l_v_scores, l_v_labels: predicted scores and true labels of every sample across the folds.
# d_summarys_all: dictionary with the details of every sample (label, predicted score, fold, risk, attention, share).
# df_coef_agg: model coefficients aggregated over the folds.
# Number of folds:

# If folds is 'LOO' (leave-one-out), the number of folds equals the number of samples.
# Cross-validation setup:

# Create a KFold object to split the data into folds.
# Loop over the cross-validation folds:

# Copy the list of feature DataFrames of each modality.
# Split the data into a training set (train_px) and a test set (valid_px).
# Apply the feature filter (if any) to each modality with l1_filter_features_list.
# Extract the features, mask and labels of the training and test sets.
# Train the model:

# Create a MultiModalDynamicModel with the given parameters.
# Train it on the training data.
# Get the model coefficients and add them to df_coef_agg.
# Predict and store the results:

# Predict the scores of the test set.
# Store the predicted scores and the true labels.
# Get the risk, attention and share of each modality and store them in d_summarys_all for every sample.
# AUC and confidence interval:

# If both classes (0 and 1) are present, compute the AUC and its confidence interval with auc_roc_ci.
# Print the AUC after the last fold.
# Return:

# A DataFrame with the predictions and a DataFrame with the model coefficients of the folds.
# Purpose:
# Trains and evaluates the multimodal model with cross-validation, controls feature selection for each modality, and stores the model coefficients and the detailed predictions (risk, attention, share) of every sample. Suited to multimodal medical data analysis, where the stability and meaning of each feature need to be checked.
    l_v_scores = []
    l_v_labels = []
    d_summarys_all = {}

    if folds=='LOO':
        folds=len(outcomes.index)

    df_coef_agg = pd.DataFrame()

    kf = KFold(n_splits=folds, random_state=0, shuffle=True)
    for fold, (train, test) in enumerate(tqdm(list(kf.split(outcomes.index)), file=sys.stdout)):
        
        modality_list = [df.copy(deep=True) for df in modality_list_in]

        train_px = outcomes.index[train]
        valid_px  = outcomes.index[test]

        for pos, filter in l1_dfs_filter.items():
            l1_filter_features_list(modality_list, filter['l1_selection_df'], outcomes, valid_px, pos, **filter['kwargs'])

        train_feature_inputs = [df.loc[train_px].values for df in modality_list]
        valid_feature_inputs = [df.loc[valid_px].values for df in modality_list]

        train_feature_mask   = modality_mask.loc[train_px].astype(int).values
        valid_feature_mask   = modality_mask.loc[valid_px].astype(int).values
        
        train_labels = outcomes.loc[train_px, 'label']
        valid_labels = outcomes.loc[valid_px, 'label'].values

        clf    = MultiModalDynamicModel(**model_params)
        scores = clf.fit(train_feature_inputs, train_feature_mask, train_labels)

        df_coef = clf.get_coefs(modality_list, modality_mask)

        df_coef_agg = pd.concat([df_coef_agg, df_coef])

        
        valid_scores = clf.predict_proba(valid_feature_inputs, valid_feature_mask)
            
        l_v_scores.extend(valid_scores)
        l_v_labels.extend(valid_labels)
        
        score, risks, attentions, shares = clf.get_summary_scores(valid_feature_inputs, valid_feature_mask)

        for idx, px in enumerate(valid_px):
            d_summarys_all[px] = {}

            d_summarys_all[px]['label'] = valid_labels[idx]
            d_summarys_all[px]['score'] = valid_scores[idx]
            d_summarys_all[px]['fold'] = fold
        
            for i,risk in enumerate(risks[idx]):
                d_summarys_all[px][f'risk_{modality_mask.columns[i]}'] = risk
            for i,attn in enumerate(attentions[idx]):
                d_summarys_all[px][f'attn_{modality_mask.columns[i]}'] = attn
            for i,share in enumerate(shares[idx]):
                d_summarys_all[px][f'share_{modality_mask.columns[i]}'] = share 
            
        if 1.0 in l_v_labels and 0.0 in l_v_labels:
            auc, ci = auc_roc_ci(l_v_labels, l_v_scores, 0.95)
    print ("Fold [{0}] AUC = {1:.3f} +/- {2:.3f} 95% CL".format(fold + 1, auc, (ci[1] - ci[0]) / 2.0) )
    
    return get_summary_df(d_summarys_all), df_coef_agg


def train_ovo(modality_list_in, modality_mask, outcomes, l1_dfs_filter, model_params, folds=10, seed=42):
    set_global_seed(seed)
    """
    train function with the OvO (One-Versus-Others) attention model
    
    Same as train() but uses MultiModalDynamicModelOvO instead of MultiModalDynamicModel.
    """
    l_v_scores = []
    l_v_labels = []
    d_summarys_all = {}

    if folds=='LOO':
        folds=len(outcomes.index)

    df_coef_agg = pd.DataFrame()

    kf = KFold(n_splits=folds, random_state=0, shuffle=True)
    for fold, (train, test) in enumerate(tqdm(list(kf.split(outcomes.index)), file=sys.stdout)):
        
        modality_list = [df.copy(deep=True) for df in modality_list_in]

        train_px = outcomes.index[train]
        valid_px  = outcomes.index[test]

        for pos, filter in l1_dfs_filter.items():
            l1_filter_features_list(modality_list, filter['l1_selection_df'], outcomes, valid_px, pos, **filter['kwargs'])

        train_feature_inputs = [df.loc[train_px].values for df in modality_list]
        valid_feature_inputs = [df.loc[valid_px].values for df in modality_list]

        train_feature_mask   = modality_mask.loc[train_px].astype(int).values
        valid_feature_mask   = modality_mask.loc[valid_px].astype(int).values
        
        train_labels = outcomes.loc[train_px, 'label']
        valid_labels = outcomes.loc[valid_px, 'label'].values

        # Remove cross_modality_enabled because MultiModalDynamicModelOvO does not support it
        model_params_ovo = {k: v for k, v in model_params.items() if k != 'cross_modality_enabled'}
        clf    = MultiModalDynamicModelOvO(**model_params_ovo)
        scores = clf.fit(train_feature_inputs, train_feature_mask, train_labels)

        df_coef = clf.get_coefs(modality_list, modality_mask)

        df_coef_agg = pd.concat([df_coef_agg, df_coef])

        
        valid_scores = clf.predict_proba(valid_feature_inputs, valid_feature_mask)
            
        l_v_scores.extend(valid_scores)
        l_v_labels.extend(valid_labels)
        
        score, risks, attentions, shares = clf.get_summary_scores(valid_feature_inputs, valid_feature_mask)

        for idx, px in enumerate(valid_px):
            d_summarys_all[px] = {}

            d_summarys_all[px]['label'] = valid_labels[idx]
            d_summarys_all[px]['score'] = valid_scores[idx]
            d_summarys_all[px]['fold'] = fold
        
            for i,risk in enumerate(risks[idx]):
                d_summarys_all[px][f'risk_{modality_mask.columns[i]}'] = risk
            for i,attn in enumerate(attentions[idx]):
                d_summarys_all[px][f'attn_{modality_mask.columns[i]}'] = attn
            for i,share in enumerate(shares[idx]):
                d_summarys_all[px][f'share_{modality_mask.columns[i]}'] = share 
            
        if 1.0 in l_v_labels and 0.0 in l_v_labels:
            auc, ci = auc_roc_ci(l_v_labels, l_v_scores, 0.95)
    print ("OvO Fold [{0}] AUC = {1:.3f} +/- {2:.3f} 95% CL".format(fold + 1, auc, (ci[1] - ci[0]) / 2.0) )
    
    return get_summary_df(d_summarys_all), df_coef_agg


def train_ovo_softmax(modality_list_in, modality_mask, outcomes, l1_dfs_filter, model_params, folds=10):
    """
    train function with the OvO softmax model (One-Versus-Others with softmax).

    Same as `train_ovo()` but uses `MultiModalDynamicModelOvO_Softmax`
    instead of `MultiModalDynamicModelOvO` (sigmoid).
    """
    l_v_scores = []
    l_v_labels = []
    d_summarys_all = {}

    if folds == 'LOO':
        folds = len(outcomes.index)

    df_coef_agg = pd.DataFrame()

    kf = KFold(n_splits=folds, shuffle=True, random_state=42)
    for fold, (train, test) in enumerate(tqdm(list(kf.split(outcomes.index)), file=sys.stdout)):
        modality_list = [df.copy(deep=True) for df in modality_list_in]

        train_px = outcomes.index[train]
        valid_px = outcomes.index[test]

        for pos, filter in l1_dfs_filter.items():
            l1_filter_features_list(modality_list, filter['l1_selection_df'], outcomes, valid_px, pos, **filter['kwargs'])

        if any(len(modality_df.columns) == 0 for modality_df in modality_list):
            continue

        train_feature_inputs = [df.loc[train_px].values for df in modality_list]
        valid_feature_inputs = [df.loc[valid_px].values for df in modality_list]

        train_feature_mask = modality_mask.loc[train_px].astype(int).values
        valid_feature_mask = modality_mask.loc[valid_px].astype(int).values

        train_labels = outcomes.loc[train_px, 'label']
        valid_labels = outcomes.loc[valid_px, 'label'].values

        model_params_ovo = {k: v for k, v in model_params.items() if k != 'cross_modality_enabled'}
        clf = MultiModalDynamicModelOvO_Softmax(**model_params_ovo)
        _ = clf.fit(train_feature_inputs, train_feature_mask, train_labels)

        valid_scores = clf.predict_proba(valid_feature_inputs, valid_feature_mask)
        risks, attentions, shares, _ = clf.get_summary_scores(valid_feature_inputs, valid_feature_mask)

        df_coef = pd.DataFrame(clf.get_coefs(modality_list, modality_mask))
        df_coef_agg = pd.concat([df_coef_agg, df_coef])

        if 1.0 in valid_labels and 0.0 in valid_labels:
            auc, ci = auc_roc_ci(valid_labels, valid_scores, 0.95)
            print("Fold [%d] OvO Softmax AUC = %.3f +/- %.3f 95%% CL" %
                  (fold + 1, auc, (ci[1] - ci[0]) / 2.0))

        l_v_scores.extend(valid_scores)
        l_v_labels.extend(valid_labels)

        for px, score, label, risk, attn, share in zip(valid_px, valid_scores, valid_labels, risks, attentions, shares):
            d_summarys_all[px] = {
                'label': label,
                'score': score,
                'fold': fold + 1,
                'risk': risk,
                'attention': attn,
                'share': share,
            }

    return get_summary_df(d_summarys_all), df_coef_agg


def train_gmu(modality_list_in, modality_mask, outcomes, l1_dfs_filter, model_params, folds=10):
    """
    Train function for GMU (Gated Multimodal Units).

    Same as `train_ovo_softmax()` but uses `MultiModalDynamicModelGMU`.
    Trong GMU:
    - `attentions` are the **gate values** (sigmoid) of each modality (batch, n_modalities)
    - `shares` = gate values * number of present modalities (share_factor)
    """
    l_v_scores = []
    l_v_labels = []
    d_summarys_all = {}

    if folds == 'LOO':
        folds = len(outcomes.index)

    df_coef_agg = pd.DataFrame()

    kf = KFold(n_splits=folds, shuffle=True, random_state=42)
    for fold, (train, test) in enumerate(tqdm(list(kf.split(outcomes.index)), file=sys.stdout)):
        modality_list = [df.copy(deep=True) for df in modality_list_in]

        train_px = outcomes.index[train]
        valid_px = outcomes.index[test]

        for pos, filter in l1_dfs_filter.items():
            l1_filter_features_list(modality_list, filter['l1_selection_df'], outcomes, valid_px, pos, **filter['kwargs'])

        if any(len(modality_df.columns) == 0 for modality_df in modality_list):
            continue

        train_feature_inputs = [df.loc[train_px].values for df in modality_list]
        valid_feature_inputs = [df.loc[valid_px].values for df in modality_list]

        train_feature_mask = modality_mask.loc[train_px].astype(int).values
        valid_feature_mask = modality_mask.loc[valid_px].astype(int).values

        train_labels = outcomes.loc[train_px, 'label']
        valid_labels = outcomes.loc[valid_px, 'label'].values

        model_params_gmu = {k: v for k, v in model_params.items() if k != 'cross_modality_enabled'}
        clf = MultiModalDynamicModelGMU(**model_params_gmu)
        _ = clf.fit(train_feature_inputs, train_feature_mask, train_labels)

        valid_scores = clf.predict_proba(valid_feature_inputs, valid_feature_mask)
        output, risks, attentions, shares = clf.get_summary_scores(valid_feature_inputs, valid_feature_mask)

        df_coef = pd.DataFrame(clf.get_coefs(modality_list, modality_mask))
        df_coef_agg = pd.concat([df_coef_agg, df_coef])

        if 1.0 in valid_labels and 0.0 in valid_labels:
            auc, ci = auc_roc_ci(valid_labels, valid_scores, 0.95)
            print("Fold [%d] GMU AUC = %.3f +/- %.3f 95%% CL" %
                  (fold + 1, auc, (ci[1] - ci[0]) / 2.0))

        l_v_scores.extend(valid_scores)
        l_v_labels.extend(valid_labels)

        for px, score, label, risk, attn, share in zip(valid_px, valid_scores, valid_labels, risks, attentions, shares):
            d_summarys_all[px] = {
                'label': label,
                'score': score,
                'fold': fold + 1,
                'risk': risk,
                'attention': attn,
                'share': share,
            }

    return get_summary_df(d_summarys_all), df_coef_agg

def train_subsample(modality_list_in, modality_mask, outcomes, l1_dfs_filter, model_params):
    """ShuffleSplit CV with MultiModalDynamicModel. Always 20 splits, 10% test. Returns list of (auc, ci, scores, labels)."""
    l_aucs_res = []

    kf = ShuffleSplit(n_splits=20, test_size=0.1, random_state=42)

    for fold, (train, test) in enumerate(tqdm(list(kf.split(outcomes.index)), file=sys.stdout)):

        modality_list = [df.copy(deep=True) for df in modality_list_in]

        train_px = outcomes.index[train]
        valid_px  = outcomes.index[test]

        for pos, filter in l1_dfs_filter.items():
            l1_filter_features_list(modality_list, filter['l1_selection_df'], outcomes, valid_px, pos, **filter['kwargs'])

        empty_flag = any(len(df.columns) == 0 for df in modality_list)
        if empty_flag:
            continue

        train_feature_inputs = [df.loc[train_px].values for df in modality_list]
        valid_feature_inputs = [df.loc[valid_px].values for df in modality_list]

        train_feature_mask   = modality_mask.loc[train_px].astype(int).values
        valid_feature_mask   = modality_mask.loc[valid_px].astype(int).values

        train_labels = outcomes.loc[train_px, 'label']
        valid_labels = outcomes.loc[valid_px, 'label'].values

        clf    = MultiModalDynamicModel(**model_params)
        clf.fit(train_feature_inputs, train_feature_mask, train_labels)

        valid_scores = clf.predict_proba(valid_feature_inputs, valid_feature_mask)

        if 1.0 in valid_labels and 0.0 in valid_labels:
            auc, ci = auc_roc_ci(valid_labels, valid_scores, 0.95)
            l_aucs_res.append((auc, ci, valid_scores, valid_labels))

    print(f"Subsample - Mean AUC: {np.array(l_aucs_res)[:, 0].mean():.4f}")
    return l_aucs_res


def train_subsample_ovo(modality_list_in, modality_mask, outcomes, l1_dfs_filter, model_params, folds=10):
    """
    train_subsample function with the OvO (One-Versus-Others) attention model
    
    Same as train_subsample() but uses MultiModalDynamicModelOvO instead of MultiModalDynamicModel.
    Uses ShuffleSplit to split the data randomly 20 times with test_size=0.1.
    """
    if folds=='LOO':
        folds=len(outcomes.index)

    l_aucs_res = []

    kf = ShuffleSplit(n_splits=20, test_size=0.1, random_state=42)

    for fold, (train, test) in enumerate(tqdm(list(kf.split(outcomes.index)), file=sys.stdout)):
        
        modality_list = [df.copy(deep=True) for df in modality_list_in]

        train_px = outcomes.index[train]
        valid_px  = outcomes.index[test]

        for pos, filter in l1_dfs_filter.items():
            l1_filter_features_list(modality_list, filter['l1_selection_df'], outcomes, valid_px, pos, **filter['kwargs'])

        empty_flag = False
        for modality_df in modality_list:
            if len(modality_df.columns)==0: empty_flag = True

        if empty_flag: continue

        train_feature_inputs = [df.loc[train_px].values for df in modality_list]
        valid_feature_inputs = [df.loc[valid_px].values for df in modality_list]

        train_feature_mask   = modality_mask.loc[train_px].astype(int).values
        valid_feature_mask   = modality_mask.loc[valid_px].astype(int).values
        
        train_labels = outcomes.loc[train_px, 'label']
        valid_labels = outcomes.loc[valid_px, 'label'].values

        # Remove cross_modality_enabled because MultiModalDynamicModelOvO does not support it
        model_params_ovo = {k: v for k, v in model_params.items() if k != 'cross_modality_enabled'}
        clf    = MultiModalDynamicModelOvO(**model_params_ovo)
        scores = clf.fit(train_feature_inputs, train_feature_mask, train_labels)
        
        valid_scores = clf.predict_proba(valid_feature_inputs, valid_feature_mask)
            
        if 1.0 in valid_labels and 0.0 in valid_labels:
            auc, ci = auc_roc_ci(valid_labels, valid_scores, 0.95)
            l_aucs_res.append ( ( auc, ci, valid_scores, valid_labels) )
    
    print (f"OvO Subsample - Mean AUC: {np.array(l_aucs_res)[:, 0].mean():.4f}")
    return l_aucs_res


def train_eval_all(modality_list_in, modality_mask, outcomes, l1_dfs_filter, model_params, train_px, valid_px):
    l_v_scores = []
    l_v_labels = []
    d_summarys_all = {}

    modality_list = [df.copy(deep=True) for df in modality_list_in]

    for pos, filter in l1_dfs_filter.items():
        drop_rad_px = valid_px
        if len(valid_px.difference(train_px))==0: drop_rad_px = []
        df_coef = l1_filter_features_list(modality_list, filter['l1_selection_df'], outcomes, drop_rad_px, pos, **filter['kwargs'])

    train_feature_inputs = [df.loc[train_px].values for df in modality_list]
    valid_feature_inputs = [df.loc[valid_px].values for df in modality_list]

    train_feature_mask   = modality_mask.loc[train_px].astype(int).values
    valid_feature_mask   = modality_mask.loc[valid_px].astype(int).values
    
    train_labels = outcomes.loc[train_px, 'label']
    valid_labels = outcomes.loc[valid_px, 'label'].values

    print (f"Training on {len(train_labels)} patients and testing on {len(valid_labels)} patients")

    clf    = MultiModalDynamicModel(**model_params)
    scores = clf.fit(train_feature_inputs, train_feature_mask, train_labels)
    
    valid_scores = clf.predict_proba(valid_feature_inputs, valid_feature_mask)
        
    l_v_scores.extend(valid_scores)
    l_v_labels.extend(valid_labels)
    
    score, risks, attentions, shares = clf.get_summary_scores(valid_feature_inputs, valid_feature_mask)

    for idx, px in enumerate(valid_px):
        d_summarys_all[px] = {}

        d_summarys_all[px]['label'] = valid_labels[idx]
        d_summarys_all[px]['score'] = valid_scores[idx]
    
        for i,risk in enumerate(risks[idx]):
            d_summarys_all[px][f'risk_{modality_mask.columns[i]}'] = risk
        for i,attn in enumerate(attentions[idx]):
            d_summarys_all[px][f'attn_{modality_mask.columns[i]}'] = attn
        for i,share in enumerate(shares[idx]):
            d_summarys_all[px][f'share_{modality_mask.columns[i]}'] = share 
        
        
    if 1.0 in l_v_labels and 0.0 in l_v_labels:
        auc, ci = auc_roc_ci(l_v_labels, l_v_scores, 0.95)
    print ("Fold [{0}] AUC = {1:.3f} +/- {2:.3f} 95% CL".format(0 + 1, auc, (ci[1] - ci[0]) / 2.0) )
    
    return get_summary_df(d_summarys_all)

def average_models(summary_dfs_in, models_to_average):
    l_df_score = [summary_dfs_in[model][['score']] for model in models_to_average]
    df_score = pd.concat(l_df_score, axis=1).mean(axis=1).rename('score')

    l_df_label = [summary_dfs_in[model][['label']] for model in models_to_average]
    df_label = pd.concat(l_df_label, axis=1).mean(axis=1).rename('label')

    # Calculate average AUC (only if all models have the column)
    has_auc = all('auc' in summary_dfs_in[m].columns for m in models_to_average)
    if has_auc:
        l_df_auc = [summary_dfs_in[model][['auc']] for model in models_to_average]
        df_auc = pd.concat(l_df_auc, axis=1).mean(axis=1).rename('auc')
    else:
        df_auc = None

    dfs_mock_mods = []
    for model in models_to_average:
        df_mod = summary_dfs_in[model][['score']].rename(columns={'score':f'risk_{model.lower()}'})
        df_mod[f'attn_{model.lower()}'] = 1.0
        dfs_mock_mods.append(df_mod)

    df_mock_mod = pd.concat(dfs_mock_mods, axis=1).fillna(0)

    pieces = [df_score, df_label] + ([df_auc] if has_auc else []) + [df_mock_mod]
    df = pd.concat(pieces, axis=1)

    df['score_norm'] = (df['score'] - df['score'].min()) / (df['score'].max() - df['score'].min())
    df['error'] = abs(df['label'] - df['score_norm'])
    df = df.sort_values(['label', 'score'])
    return df


def train_LR_eval_all(df, outcomes, train_px, valid_px, filter=None):

    l_v_scores = []
    l_v_labels = []
    d_summarys_all = {}

    modality_df = df.copy(deep=True)

    if filter is not None:
        modality_df  = l1_filter_features_df(modality_df, filter['l1_selection_df'], outcomes, valid_px, **filter['kwargs'])

    train_px = modality_df.index.intersection(train_px)
    valid_px = modality_df.index.intersection(valid_px)
    
    train_feature_inputs = modality_df.loc[train_px].values
    valid_feature_inputs = modality_df.loc[valid_px].values
    
    train_labels = outcomes.loc[train_px, 'label']
    valid_labels = outcomes.loc[valid_px, 'label'].values

    print (f"Training on {len(train_labels)} patients and testing on {len(valid_labels)} patients")

    for fx in modality_df.columns:
        pval = ttest_ind(modality_df.loc[train_px, fx], modality_df.loc[valid_px, fx], equal_var=True).pvalue
        if  pval < 0.05:
            print (pval, ":", fx)

    scaler  = RobustScaler()
    scaler.fit(train_feature_inputs)
    X_train = scaler.transform(train_feature_inputs)
    X_valid = scaler.transform(valid_feature_inputs)

    clf     =  LogisticRegression(penalty='elasticnet', max_iter=2500, solver='saga', l1_ratio=0.5, C=0.1, class_weight='balanced')
    clf.fit(X_train, train_labels)
    valid_scores = clf.predict_proba(X_valid)[:,1] - 0.5
        
    l_v_scores.extend(valid_scores)
    l_v_labels.extend(valid_labels)
    
    for idx, px in enumerate(valid_px):
        d_summarys_all[px] = {}

        d_summarys_all[px]['label'] = valid_labels[idx]
        d_summarys_all[px]['score'] = valid_scores[idx]
        
    if 1.0 in l_v_labels and 0.0 in l_v_labels:
        auc, ci = auc_roc_ci(l_v_labels, l_v_scores, 0.95)

    print ("Fold [{0}] AUC = {1:.3f} +/- {2:.3f} 95% CL".format("Test", auc, (ci[1] - ci[0]) / 2.0) )
    
    return get_summary_df(d_summarys_all)



def get_lesion_dfs(df_by_site, df_outcomes, index_col='global_lesion_id'):

    df_lesions = df_by_site.copy(deep=True)

    df_lesions['global_lesion_id'] = df_lesions.index.get_level_values(0) + '-' + df_lesions['lesion_index'].astype(str)

    df_lesions = df_lesions.loc[df_lesions.index.isin(['filtered-radiomics'], level='job_tag')]

    df_lesions_data     = df_outcomes.join(df_lesions, how='inner')[df_lesions.columns].reset_index().set_index(index_col)
    df_lesions_outcomes = df_outcomes.join(df_lesions, how='inner').reset_index()[[index_col, 'label']].set_index(index_col).append(df_outcomes[['label']])

    reindex_data = df_outcomes.index.intersection (df_lesions_data.index)
    reindex_outcomes = df_outcomes.index.intersection (df_lesions_outcomes.index)

    df_lesions_data = df_lesions_data.loc[reindex_data]
    df_lesions_outcomes = df_lesions_outcomes.loc[reindex_outcomes]

    return df_lesions_data, df_lesions_outcomes



def train_MILR(df, outcomes, filter=None, n_splits=10, cv_index=None, model_params=None, return_metrics=False):
    if model_params is None: model_params = {}
    l_v_scores = []
    l_v_labels = []
    d_summarys_all = {}

    if cv_index is None:
        cv_index = outcomes.index

    kf = KFold(n_splits=n_splits, random_state=0, shuffle=True)
    for fold, (train, test) in enumerate(tqdm(list(kf.split( cv_index )), file=sys.stdout)):
        
        modality_df = df.copy(deep=True)

        train_px  = cv_index[train]
        valid_px  = cv_index[test]

        if filter is not None:
            modality_df  = l1_filter_features_df(modality_df, filter['l1_selection_df'], outcomes, valid_px, **filter['kwargs'])


        df_train_data   = modality_df.loc[modality_df.index.isin(train_px)]
        df_valid_data   = modality_df.loc[modality_df.index.isin(valid_px)]

        df_train_labels = outcomes.loc[train_px]

        clf = MultiLesionModel(input_size=len(modality_df.columns), **model_params)
        clf.fit(df_train_data, df_train_labels)

        df_scores = clf.predict_proba(df_train_data)

        # auc, ci = auc_roc_ci(outcomes.loc[df_scores.index, 'label'], df_scores['score'], 0.95)
        # print ("Train [{0}] AUC = {1:.3f} +/- {2:.3f} 95% CL".format(fold + 1, auc, (ci[1] - ci[0]) / 2.0) )

        df_scores = clf.predict_proba(df_valid_data)
        l_v_scores.extend(list(df_scores['score']))
        l_v_labels.extend(list(outcomes.loc[df_scores.index, 'label']))
    
        for idx, px in enumerate(valid_px):
            d_summarys_all[px] = {}

            d_summarys_all[px]['label'] = outcomes.loc[px, 'label']
            d_summarys_all[px]['score'] = df_scores.loc[px,  'score']
    
    auc, ci = auc_roc_ci(l_v_labels, l_v_scores, 0.95)
    low_ci = ci[0]

    print ("Agg [{0}] AUC = {1:.3f} +/- {2:.3f} 95% CL".format(fold + 1, auc, (ci[1] - ci[0]) / 2.0) )

    if return_metrics:
        return auc, low_ci
    else:
        return get_summary_df(d_summarys_all)

def train_MILR_subsample(df, outcomes, filter=None, n_splits=10, cv_index=None, model_params=None, return_metrics=False):
    if model_params is None: model_params = {}

    l_aucs_res = []

    if cv_index is None:
        cv_index = outcomes.index

    kf = ShuffleSplit(n_splits=20, test_size=0.1, random_state=42)
    for fold, (train, test) in enumerate(tqdm(list(kf.split( cv_index )), file=sys.stdout)):
        
        modality_df = df.copy(deep=True)

        train_px  = cv_index[train]
        valid_px  = cv_index[test]

        if filter is not None:
            modality_df  = l1_filter_features_df(modality_df, filter['l1_selection_df'], outcomes, valid_px, **filter['kwargs'])


        df_train_data   = modality_df.loc[modality_df.index.isin(train_px)]
        df_valid_data   = modality_df.loc[modality_df.index.isin(valid_px)]

        df_train_labels = outcomes.loc[train_px]

        clf = MultiLesionModel(input_size=len(modality_df.columns), **model_params)
        clf.fit(df_train_data, df_train_labels)
        
        df_scores = clf.predict_proba(df_valid_data)
        valid_scores = list(df_scores['score'])
        valid_labels = list(outcomes.loc[df_scores.index, 'label'])
    
        if 1.0 in valid_labels and 0.0 in valid_labels:
            auc, ci = auc_roc_ci(valid_labels, valid_scores, 0.95)
            l_aucs_res.append ( ( auc, ci, valid_scores, valid_labels) )
    
    print (np.array(l_aucs_res)[:, 0].mean())
    return l_aucs_res


def train_MILR_eval_all(df, outcomes, train_px, valid_px, filter=None, cv_index=None, model_params=None):
    print (f"Training on {len(train_px)} patients and testing in {len(valid_px)} patients!")

    if model_params is None: model_params = {}
    l_v_scores = []
    l_v_labels = []
    d_summarys_all = {}

    modality_df = df.copy(deep=True)

    if filter is not None:
        print ("Filtering:")
        modality_df  = l1_filter_features_df(modality_df, filter['l1_selection_df'], outcomes, valid_px, **filter['kwargs'])

    print ("Overlap:", train_px.intersection(valid_px))

    df_train_data   = modality_df.loc[modality_df.index.isin(train_px)]
    df_valid_data   = modality_df.loc[modality_df.index.isin(valid_px)]

    df_train_labels = outcomes.loc[train_px]

    clf = MultiLesionModel(input_size=len(modality_df.columns), **model_params)
    clf.fit(df_train_data, df_train_labels)

    df_scores = clf.predict_proba(df_train_data)

    auc, ci = auc_roc_ci(outcomes.loc[df_scores.index, 'label'], df_scores['score'], 0.95)
    print ("Train [{0}] AUC = {1:.3f} +/- {2:.3f} 95% CL".format('Train', auc, (ci[1] - ci[0]) / 2.0) )

    df_scores = clf.predict_proba(df_valid_data)
    l_v_scores.extend(list(df_scores['score']))
    l_v_labels.extend(list(outcomes.loc[df_scores.index, 'label']))

    auc, ci = auc_roc_ci(outcomes.loc[df_scores.index, 'label'], df_scores['score'], 0.95)
    print ("Valid [{0}] AUC = {1:.3f} +/- {2:.3f} 95% CL N={3}".format('Test', auc, (ci[1] - ci[0]) / 2.0, len(l_v_scores) ) )

    auc, ci = auc_roc_ci(l_v_labels, l_v_scores, 0.95)

    low_ci = ci[0]

    print ("Agg [{0}] AUC = {1:.3f} +/- {2:.3f} 95% CL".format("Test", auc, (ci[1] - ci[0]) / 2.0) )

    for idx, px in enumerate(valid_px):
        d_summarys_all[px] = {}

        d_summarys_all[px]['label'] = outcomes.loc[px, 'label']
        d_summarys_all[px]['score'] = df_scores.loc[px,  'score']


    return get_summary_df(d_summarys_all)
    # return auc, low_ci



def get_LR_auc_dist(df, outcomes, filter=None, n_splits=25, cv_index=None):
    l_v_scores = []
    l_v_labels = []
    d_summarys_all = {}

    if cv_index is None:
        cv_index = outcomes.index

    kf = ShuffleSplit(n_splits=n_splits, test_size=.247, random_state=0)

    aucs = []

    for fold, (train, test) in enumerate(tqdm(list(kf.split( cv_index )), file=sys.stdout)):
        
        modality_df = df.copy(deep=True)

        train_px = cv_index[train]
        valid_px  = cv_index[test]

        if filter is not None:
            modality_df  = l1_filter_features_df(modality_df, filter['l1_selection_df'], outcomes, valid_px, **filter['kwargs'])

        train_feature_inputs = modality_df.loc[train_px].values
        valid_feature_inputs = modality_df.loc[valid_px].values
        
        train_labels = outcomes.loc[train_px, 'label']
        valid_labels = outcomes.loc[valid_px, 'label'].values

        scaler  = RobustScaler()
        scaler.fit(train_feature_inputs)
        X_train = scaler.transform(train_feature_inputs)
        X_valid = scaler.transform(valid_feature_inputs)

        clf     =  LogisticRegression(penalty='elasticnet', max_iter=2500, solver='saga', l1_ratio=0.5, C=0.1, class_weight='balanced')
        clf.fit(X_train, train_labels)
        valid_scores = clf.predict_proba(X_valid)[:,1] - 0.5
       
        auc, ci = auc_roc_ci(valid_labels, valid_scores, 0.95)

        aucs.append(auc)
                
    return aucs

def gen_folds(df_cohort, outcomes, n_splits=10):

    cv_index = outcomes.index

    kf = KFold(n_splits=n_splits, random_state=0, shuffle=True)

    for fold, (train, test) in enumerate(tqdm(list(kf.split( cv_index )), file=sys.stdout)):
        
        train_px = cv_index[train]
        valid_px  = cv_index[test]

        df_cohort.loc[train_px, f'fold_{fold}'] = 'train'
        df_cohort.loc[valid_px, f'fold_{fold}'] = 'check'

    return df_cohort[df_cohort['cohort'].eq('discovery')]


def train_LR_subsample(df, outcomes, filter=None, n_samples=20, cv_index=None, get_coef_data=False):

    if cv_index is None:
        cv_index = outcomes.index

    kf = ShuffleSplit(n_splits=n_samples, test_size=0.2, random_state=42)

    n_features = []

    df_coef_agg = pd.DataFrame()

    l_aucs_res = []

    for fold, (train, test) in enumerate(tqdm(list(kf.split( cv_index )), file=sys.stdout)):
        
        modality_df = df.copy(deep=True)

        train_px = cv_index[train]
        valid_px  = cv_index[test]

        if filter is not None:
            modality_df  = l1_filter_features_df(modality_df, filter['l1_selection_df'], outcomes, valid_px, **filter['kwargs'])

        if len(modality_df.columns)==0: continue

        n_features.append(len(modality_df.columns)) 

        train_feature_inputs = modality_df.loc[train_px].values
        valid_feature_inputs = modality_df.loc[valid_px].values
        
        train_labels = outcomes.loc[train_px, 'label']
        valid_labels = outcomes.loc[valid_px, 'label'].values

        scaler  = RobustScaler()
        scaler.fit(train_feature_inputs)
        X_train = scaler.transform(train_feature_inputs)
        X_valid = scaler.transform(valid_feature_inputs)

        clf     =  LogisticRegression(penalty='elasticnet', max_iter=2500, solver='saga', l1_ratio=0.5, C=0.1, class_weight='balanced')
        clf.fit(X_train, train_labels)

        df_coef = pd.DataFrame([clf.coef_[0], np.sign(clf.coef_[0])], columns=modality_df.columns, index=['coef', 'sign'])

        df_coef_agg = pd.concat([df_coef_agg, df_coef])

        valid_scores = clf.predict_proba(X_valid)[:,1] - 0.5
            
        if 1.0 in valid_labels and 0.0 in valid_labels:
            auc, ci = auc_roc_ci(valid_labels, valid_scores, 0.95)
            l_aucs_res.append ( ( auc, ci, valid_scores, valid_labels) )
   
    print (np.array(l_aucs_res)[:, 0].mean())

    return l_aucs_res


def train_LR(df, outcomes, filter=None, n_splits=10, cv_index=None, label_col='label', get_coef_data=False):
    l_v_scores = []
    l_v_labels = []
    d_summarys_all = {}

    if cv_index is None:
        cv_index = outcomes.index

    kf = KFold(n_splits=n_splits, random_state=0, shuffle=True)

    n_features = []

    df_coef_agg = pd.DataFrame()

    for fold, (train, test) in enumerate(tqdm(list(kf.split( cv_index )), file=sys.stdout)):
        
        modality_df = df.copy(deep=True)
        # Ensure numeric-only features and handle non-numeric gracefully
        try:
            modality_df = clean_data_for_xgboost(modality_df)
        except Exception:
            # Fallback to selecting numeric columns only
            modality_df = modality_df.select_dtypes(include=[np.number])

        train_px = cv_index[train]
        valid_px  = cv_index[test]

        if filter is not None:
            modality_df  = l1_filter_features_df(modality_df, filter['l1_selection_df'], outcomes, valid_px, **filter['kwargs'])

        # Impute missing values with median per column (using training medians only)
        modality_df = modality_df.replace([np.inf, -np.inf], np.nan)
        train_medians = modality_df.loc[train_px].median()
        modality_df = modality_df.fillna(train_medians)

        n_features.append(len(modality_df.columns)) 

        train_feature_inputs = modality_df.loc[train_px].values
        valid_feature_inputs = modality_df.loc[valid_px].values
        
        train_labels = outcomes.loc[train_px, label_col]
        valid_labels = outcomes.loc[valid_px, label_col].values

        scaler  = RobustScaler()
        scaler.fit(train_feature_inputs)
        X_train = scaler.transform(train_feature_inputs)
        X_valid = scaler.transform(valid_feature_inputs)

        clf     =  LogisticRegression(penalty='elasticnet', max_iter=2500, solver='saga', l1_ratio=0.5, C=0.1, class_weight='balanced')
        clf.fit(X_train, train_labels)

        df_coef = pd.DataFrame([clf.coef_[0], np.sign(clf.coef_[0])], columns=modality_df.columns, index=['coef', 'sign'])

        df_coef_agg = pd.concat([df_coef_agg, df_coef])

        valid_scores = clf.predict_proba(X_valid)[:,1] - 0.5
            
        l_v_scores.extend(valid_scores)
        l_v_labels.extend(valid_labels)
        
        # Calculate AUC for this fold
        if 1.0 in valid_labels and 0.0 in valid_labels:
            fold_auc, _ = auc_roc_ci(valid_labels, valid_scores, 0.95)
        else:
            fold_auc = 0.5  # Default AUC if no positive/negative samples
        
        for idx, px in enumerate(valid_px):
            d_summarys_all[px] = {}

            d_summarys_all[px]['label'] = valid_labels[idx]
            d_summarys_all[px]['score'] = valid_scores[idx]
            d_summarys_all[px]['fold'] = fold
            d_summarys_all[px]['auc'] = fold_auc

            
        if 1.0 in l_v_labels and 0.0 in l_v_labels:
            auc, ci = auc_roc_ci(l_v_labels, l_v_scores, 0.95)
    print ("Fold [{0}] AUC = {1:.3f} +/- {2:.3f} 95% CL".format(fold + 1, auc, (ci[1] - ci[0]) / 2.0) )
    print ("Avg N features:", np.mean(n_features))

    return get_summary_df(d_summarys_all), df_coef_agg


def train_XGBoost(df, outcomes, filter=None, n_splits=10, cv_index=None, label_col='label', 
                  feature_engineering=True, early_stopping_rounds=50):
    """
    Train XGBoost model with advanced feature engineering for multi-modal data
    
    Parameters:
    -----------
    df : pd.DataFrame
        Feature matrix
    outcomes : pd.DataFrame
        Target labels
    filter : dict, optional
        Feature selection filter
    n_splits : int
        Number of CV folds
    cv_index : array-like, optional
        Custom CV indices
    label_col : str
        Label column name
    feature_engineering : bool
        Whether to apply feature engineering
    early_stopping_rounds : int
        Early stopping rounds for XGBoost
    
    Returns:
    --------
    summary_df : pd.DataFrame
        Cross-validation results
    feature_importance_df : pd.DataFrame
        Feature importance scores
    """
    try:
        import xgboost as xgb
        XGBOOST_AVAILABLE = True
    except ImportError:
        print("Warning: XGBoost not installed. Using Random Forest as alternative.")
        XGBOOST_AVAILABLE = False
        from sklearn.ensemble import RandomForestClassifier
    
    from sklearn.preprocessing import StandardScaler, PowerTransformer
    from sklearn.feature_selection import SelectKBest, f_classif
    from sklearn.decomposition import PCA
    
    l_v_scores = []
    l_v_labels = []
    d_summarys_all = {}
    feature_importance_list = []

    if cv_index is None:
        cv_index = outcomes.index

    kf = KFold(n_splits=n_splits, random_state=0, shuffle=True)
    n_features = []

    for fold, (train, test) in enumerate(tqdm(list(kf.split(cv_index)), file=sys.stdout)):
        
        modality_df = df.copy(deep=True)
        train_px = cv_index[train]
        valid_px = cv_index[test]

        # Apply feature selection if filter provided
        if filter is not None:
            modality_df = l1_filter_features_df(modality_df, filter['l1_selection_df'], 
                                              outcomes, valid_px, **filter['kwargs'])

        # Feature Engineering
        if feature_engineering:
            modality_df = apply_feature_engineering(modality_df, train_px, valid_px)
        
        # Clean data for XGBoost (convert object columns to numeric)
        modality_df = clean_data_for_xgboost(modality_df)
        
        n_features.append(len(modality_df.columns))

        # Prepare data
        train_features = modality_df.loc[train_px]
        valid_features = modality_df.loc[valid_px]
        
        train_labels = outcomes.loc[train_px, label_col]
        valid_labels = outcomes.loc[valid_px, label_col].values

        # Handle missing values: use training medians only
        train_medians = train_features.median()
        train_features = train_features.fillna(train_medians)
        valid_features = valid_features.fillna(train_medians)

        # Advanced preprocessing
        train_features_processed, valid_features_processed = preprocess_features(
            train_features, valid_features, train_labels, enable_power_transform=False
        )

        if XGBOOST_AVAILABLE:
            # XGBoost parameters optimized for medical data (improved)
            xgb_params = {
                'objective': 'binary:logistic',
                'eval_metric': 'auc',
                'max_depth': 4,  # Slightly increased for more complexity
                'learning_rate': 0.1,  # Increased for faster convergence
                'n_estimators': 500,  # Increased for better performance
                'subsample': 0.9,  # Increased for more data usage
                'colsample_bytree': 0.9,  # Increased for more features
                'colsample_bylevel': 0.9,  # Increased for more features
                'reg_alpha': 0.5,  # Balanced L1 regularization
                'reg_lambda': 2.0,  # Reduced L2 regularization
                'min_child_weight': 3,  # Added to prevent overfitting
                'gamma': 0.1,  # Added minimum loss reduction
                'random_state': 42,
                'n_jobs': -1,
                'scale_pos_weight': len(train_labels[train_labels == 0]) / len(train_labels[train_labels == 1])
            }

            # Train XGBoost (without early stopping for compatibility)
            clf = xgb.XGBClassifier(**xgb_params)
            clf.fit(train_features_processed, train_labels)
        else:
            # Use Random Forest as alternative
            rf_params = {
                'n_estimators': 200,
                'max_depth': 10,
                'min_samples_split': 5,
                'min_samples_leaf': 2,
                'max_features': 'sqrt',
                'random_state': 42,
                'n_jobs': -1,
                'class_weight': 'balanced'
            }
            
            clf = RandomForestClassifier(**rf_params)
            clf.fit(train_features_processed, train_labels)

        # Get feature importance
        # Use the actual feature names from processed data
        actual_features = train_features_processed.columns
        importance_df = pd.DataFrame({
            'feature': actual_features,
            'importance': clf.feature_importances_,
            'fold': fold
        })
        feature_importance_list.append(importance_df)

        # Predict probabilities
        valid_scores = clf.predict_proba(valid_features_processed)[:, 1] - 0.5
        
        l_v_scores.extend(valid_scores)
        l_v_labels.extend(valid_labels)
        
        # Calculate AUC for current fold
        if 1.0 in valid_labels and 0.0 in valid_labels:
            fold_auc, _ = auc_roc_ci(valid_labels, valid_scores, 0.95)
        else:
            fold_auc = 0.5  # Default AUC if no positive/negative samples
        
        # Store results
        for idx, px in enumerate(valid_px):
            d_summarys_all[px] = {
                'label': valid_labels[idx],
                'score': valid_scores[idx],
                'fold': fold,
                'auc': fold_auc
            }

        # Calculate and print overall AUC
        if 1.0 in l_v_labels and 0.0 in l_v_labels:
            auc, ci = auc_roc_ci(l_v_labels, l_v_scores, 0.95)
            model_name = "XGBoost" if XGBOOST_AVAILABLE else "Random Forest"
            print(f"Fold [{fold + 1}] {model_name} AUC = {auc:.3f} +/- {(ci[1] - ci[0]) / 2.0:.3f} 95% CL")

    print(f"Avg N features: {np.mean(n_features):.1f}")
    
    # Aggregate feature importance
    feature_importance_df = pd.concat(feature_importance_list, ignore_index=True)
    feature_importance_agg = feature_importance_df.groupby('feature')['importance'].agg(['mean', 'std']).reset_index()
    feature_importance_agg = feature_importance_agg.sort_values('mean', ascending=False)

    return get_summary_df(d_summarys_all), feature_importance_agg


def clean_data_for_xgboost(df):
    """
    Clean data for XGBoost by converting object columns to numeric
    """
    df_clean = df.copy()
    
    # Convert object columns to numeric
    for col in df_clean.columns:
        if df_clean[col].dtype == 'object':
            try:
                # Try to convert to numeric
                df_clean[col] = pd.to_numeric(df_clean[col], errors='coerce')
            except:
                # If conversion fails, drop the column
                print(f"Dropping non-numeric column: {col}")
                df_clean = df_clean.drop(columns=[col])
    # Drop columns that are entirely NaN after conversion
    all_nan_cols = [c for c in df_clean.columns if df_clean[c].isna().all()]
    if len(all_nan_cols) > 0:
        df_clean = df_clean.drop(columns=all_nan_cols)
    
    return df_clean


def apply_feature_engineering(df, train_px, valid_px):
    """
    Apply advanced feature engineering techniques
    """
    df_eng = df.copy()
    
    # First, handle infinity and NaN values
    df_eng = df_eng.replace([np.inf, -np.inf], np.nan)
    df_eng = df_eng.fillna(df_eng.median())
    
    # 1. Statistical features
    numeric_cols = df_eng.select_dtypes(include=[np.number]).columns
    top_features = []  # Initialize top_features
    
    # Add polynomial features for top correlated features
    if len(numeric_cols) > 0:
        # Calculate correlation with target (if available)
        corr_threshold = 0.1
        top_features = numeric_cols[:min(10, len(numeric_cols))]  # Top 10 features
        
        for col in top_features:
            if col in df_eng.columns:
                # Square features
                df_eng[f'{col}_squared'] = df_eng[col] ** 2
                # Log transform (handle zeros)
                df_eng[f'{col}_log'] = np.log1p(np.abs(df_eng[col]))
                # Square root
                df_eng[f'{col}_sqrt'] = np.sqrt(np.abs(df_eng[col]))
    
    # 2. Interaction features between top features
    if len(top_features) >= 2:
        for i, col1 in enumerate(top_features[:5]):
            for col2 in top_features[i+1:6]:
                if col1 in df_eng.columns and col2 in df_eng.columns:
                    df_eng[f'{col1}_x_{col2}'] = df_eng[col1] * df_eng[col2]
    
    # 3. Binning for continuous variables
    for col in numeric_cols[:5]:  # Top 5 numeric features
        if col in df_eng.columns and df_eng[col].nunique() > 10:
            try:
                df_eng[f'{col}_binned'] = pd.qcut(df_eng[col], q=4, duplicates='drop', labels=False)
            except Exception as e:
                print(f"Binning failed for {col}: {e}")
                # Use simple binning as fallback
                df_eng[f'{col}_binned'] = pd.cut(df_eng[col], bins=4, labels=False)
    
    # Final cleanup: handle any remaining infinity values
    df_eng = df_eng.replace([np.inf, -np.inf], np.nan)
    df_eng = df_eng.fillna(df_eng.median())
    
    return df_eng


def preprocess_features(train_features, valid_features, train_labels, enable_power_transform: bool = False):
    """
    Advanced preprocessing pipeline
    """
    # Keep numeric columns only to avoid string/object leakage into transforms
    train_numeric = train_features.select_dtypes(include=[np.number])
    valid_numeric = valid_features.select_dtypes(include=[np.number])

    # 1. Handle outliers using IQR method (numeric only)
    train_processed = handle_outliers(train_numeric)
    valid_processed = handle_outliers(valid_numeric, reference_df=train_numeric)
    
    # 2. Check for infinity and NaN values (only for numeric columns)
    numeric_train = train_processed.select_dtypes(include=[np.number])
    numeric_valid = valid_processed.select_dtypes(include=[np.number])
    
    print(f"Before PowerTransform - Train: inf={np.isinf(numeric_train).sum().sum()}, NaN={train_processed.isna().sum().sum()}")
    print(f"Before PowerTransform - Valid: inf={np.isinf(numeric_valid).sum().sum()}, NaN={valid_processed.isna().sum().sum()}")
    
    # Replace infinity with NaN
    train_processed = train_processed.replace([np.inf, -np.inf], np.nan)
    valid_processed = valid_processed.replace([np.inf, -np.inf], np.nan)
    
    # Fill NaN values with TRAIN medians only
    train_medians = train_processed.median()
    train_processed = train_processed.fillna(train_medians)
    valid_processed = valid_processed.fillna(train_medians)
    
    # 3. Optionally clip extremes and apply PowerTransform for skewed columns
    if enable_power_transform:
        numeric_cols = train_processed.columns
        # Robust clipping to avoid extreme magnitudes that may break transforms
        q_low = train_processed.quantile(0.001)
        q_high = train_processed.quantile(0.999)
        train_processed = train_processed.clip(lower=q_low, upper=q_high, axis=1)
        valid_processed = valid_processed.clip(lower=q_low, upper=q_high, axis=1)

        skewed_cols = []
        for col in numeric_cols:
            if train_processed[col].skew() > 1.0 or train_processed[col].skew() < -1.0:
                skewed_cols.append(col)
        
        if len(skewed_cols) > 0:
            try:
                pt = PowerTransformer(method='yeo-johnson')
                train_processed[skewed_cols] = pt.fit_transform(train_processed[skewed_cols])
                valid_processed[skewed_cols] = pt.transform(valid_processed[skewed_cols])
                
                # Check for infinity after transformation (only for numeric columns)
                numeric_train_after = train_processed.select_dtypes(include=[np.number])
                numeric_valid_after = valid_processed.select_dtypes(include=[np.number])
                print(f"After PowerTransform - Train: inf={np.isinf(numeric_train_after).sum().sum()}, max_abs={np.nanmax(np.abs(numeric_train_after.values))}")
                print(f"After PowerTransform - Valid: inf={np.isinf(numeric_valid_after).sum().sum()}, max_abs={np.nanmax(np.abs(numeric_valid_after.values))}")
                
                # Replace any remaining infinity values and re-impute with training medians
                train_processed = train_processed.replace([np.inf, -np.inf], np.nan)
                valid_processed = valid_processed.replace([np.inf, -np.inf], np.nan)
                train_medians = train_processed.median()
                train_processed = train_processed.fillna(train_medians)
                valid_processed = valid_processed.fillna(train_medians)
                
            except Exception as e:
                print(f"PowerTransform failed: {e}")
                print("Skipping PowerTransform...")
    
    # 4. Feature selection using statistical tests
    if len(train_processed.columns) > 50:  # Only if we have many features
        try:
            selector = SelectKBest(score_func=f_classif, k=min(50, len(train_processed.columns)))
            train_selected = selector.fit_transform(train_processed, train_labels)
            valid_selected = selector.transform(valid_processed)
            
            selected_features = train_processed.columns[selector.get_support()]
            train_processed = pd.DataFrame(train_selected, columns=selected_features, index=train_processed.index)
            valid_processed = pd.DataFrame(valid_selected, columns=selected_features, index=valid_processed.index)
        except Exception as e:
            print(f"Feature selection failed: {e}")
            print("Using all features...")
    
    return train_processed, valid_processed


def handle_outliers(df, reference_df=None):
    """
    Handle outliers using IQR method
    """
    df_clean = df.copy()
    numeric_cols = df_clean.select_dtypes(include=[np.number]).columns
    
    # First, handle infinity and NaN values
    df_clean = df_clean.replace([np.inf, -np.inf], np.nan)
    df_clean = df_clean.fillna(df_clean.median())
    
    for col in numeric_cols:
        if reference_df is not None:
            # Use reference_df for calculating bounds, but handle infinity first
            ref_clean = reference_df[col].replace([np.inf, -np.inf], np.nan)
            ref_clean = ref_clean.fillna(ref_clean.median())
            Q1 = ref_clean.quantile(0.25)
            Q3 = ref_clean.quantile(0.75)
        else:
            Q1 = df_clean[col].quantile(0.25)
            Q3 = df_clean[col].quantile(0.75)
        
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        
        # Cap outliers instead of removing them
        df_clean[col] = df_clean[col].clip(lower_bound, upper_bound)
    
    return df_clean


def train_XGBoost_optimized(df, outcomes, filter=None, n_splits=10, cv_index=None, label_col='label'):
    """
    Train XGBoost with optimized parameters for better performance
    """
    try:
        import xgboost as xgb
        XGBOOST_AVAILABLE = True
    except ImportError:
        print("Warning: XGBoost not installed. Using Random Forest as alternative.")
        XGBOOST_AVAILABLE = False
        from sklearn.ensemble import RandomForestClassifier
    
    from sklearn.preprocessing import StandardScaler, PowerTransformer
    from sklearn.feature_selection import SelectKBest, f_classif
    
    l_v_scores = []
    l_v_labels = []
    d_summarys_all = {}
    feature_importance_list = []

    if cv_index is None:
        cv_index = outcomes.index

    kf = KFold(n_splits=n_splits, random_state=0, shuffle=True)
    n_features = []

    for fold, (train, test) in enumerate(tqdm(list(kf.split(cv_index)), file=sys.stdout)):
        
        modality_df = df.copy(deep=True)
        train_px = cv_index[train]
        valid_px = cv_index[test]

        # Apply feature selection if filter provided
        if filter is not None:
            modality_df = l1_filter_features_df(modality_df, filter['l1_selection_df'], 
                                              outcomes, valid_px, **filter['kwargs'])
        
        n_features.append(len(modality_df.columns))

        # Prepare data
        train_features = modality_df.loc[train_px]
        valid_features = modality_df.loc[valid_px]
        
        train_labels = outcomes.loc[train_px, label_col]
        valid_labels = outcomes.loc[valid_px, label_col].values

        # Handle missing values
        train_features = train_features.fillna(train_features.median())
        valid_features = valid_features.fillna(train_features.median())

        # Simple preprocessing
        scaler = StandardScaler()
        train_features_scaled = scaler.fit_transform(train_features)
        valid_features_scaled = scaler.transform(valid_features)

        if XGBOOST_AVAILABLE:
            # Optimized XGBoost parameters
            xgb_params = {
                'objective': 'binary:logistic',
                'eval_metric': 'auc',
                'max_depth': 3,  # Shallow trees
                'learning_rate': 0.2,  # Higher learning rate
                'n_estimators': 100,  # Fewer trees
                'subsample': 0.8,
                'colsample_bytree': 0.8,
                'reg_alpha': 1.0,  # Strong L1 regularization
                'reg_lambda': 1.0,  # L2 regularization
                'min_child_weight': 5,  # Prevent overfitting
                'gamma': 0.5,  # Minimum loss reduction
                'random_state': 42,
                'n_jobs': -1,
                'scale_pos_weight': len(train_labels[train_labels == 0]) / len(train_labels[train_labels == 1])
            }

            clf = xgb.XGBClassifier(**xgb_params)
            clf.fit(train_features_scaled, train_labels)
        else:
            # Random Forest alternative
            rf_params = {
                'n_estimators': 100,
                'max_depth': 5,
                'min_samples_split': 10,
                'min_samples_leaf': 5,
                'max_features': 'sqrt',
                'random_state': 42,
                'n_jobs': -1,
                'class_weight': 'balanced'
            }
            
            clf = RandomForestClassifier(**rf_params)
            clf.fit(train_features_scaled, train_labels)

        # Get feature importance
        importance_df = pd.DataFrame({
            'feature': modality_df.columns,
            'importance': clf.feature_importances_,
            'fold': fold
        })
        feature_importance_list.append(importance_df)

        # Predict probabilities
        valid_scores = clf.predict_proba(valid_features_scaled)[:, 1] - 0.5
        
        l_v_scores.extend(valid_scores)
        l_v_labels.extend(valid_labels)
        
        # Store results
        for idx, px in enumerate(valid_px):
            d_summarys_all[px] = {
                'label': valid_labels[idx],
                'score': valid_scores[idx],
                'fold': fold
            }

        # Calculate AUC for current fold
        if 1.0 in l_v_labels and 0.0 in l_v_labels:
            auc, ci = auc_roc_ci(l_v_labels, l_v_scores, 0.95)
            model_name = "XGBoost" if XGBOOST_AVAILABLE else "Random Forest"
            print(f"Fold [{fold + 1}] {model_name} AUC = {auc:.3f} +/- {(ci[1] - ci[0]) / 2.0:.3f} 95% CL")

    print(f"Avg N features: {np.mean(n_features):.1f}")
    
    # Aggregate feature importance
    feature_importance_df = pd.concat(feature_importance_list, ignore_index=True)
    feature_importance_agg = feature_importance_df.groupby('feature')['importance'].agg(['mean', 'std']).reset_index()
    feature_importance_agg = feature_importance_agg.sort_values('mean', ascending=False)

    return get_summary_df(d_summarys_all), feature_importance_agg


def train_RandomForest(df, outcomes, filter=None, n_splits=10, cv_index=None, label_col='label', 
                      feature_engineering=True, n_estimators=200, max_depth=10):
    """
    Train Random Forest model with optimized parameters for medical data
    
    Parameters:
    -----------
    df : pd.DataFrame
        Feature matrix
    outcomes : pd.DataFrame
        Target labels
    filter : dict, optional
        Feature selection filter
    n_splits : int
        Number of CV folds
    cv_index : array-like, optional
        Custom CV indices
    label_col : str
        Label column name
    feature_engineering : bool
        Whether to apply feature engineering
    n_estimators : int
        Number of trees in the forest
    max_depth : int
        Maximum depth of the trees
    
    Returns:
    --------
    summary_df : pd.DataFrame
        Cross-validation results
    feature_importance_df : pd.DataFrame
        Feature importance scores
    """
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.preprocessing import StandardScaler, RobustScaler
    from sklearn.feature_selection import SelectKBest, f_classif
    
    l_v_scores = []
    l_v_labels = []
    d_summarys_all = {}
    feature_importance_list = []

    if cv_index is None:
        cv_index = outcomes.index

    kf = KFold(n_splits=n_splits, random_state=0, shuffle=True)
    n_features = []

    for fold, (train, test) in enumerate(tqdm(list(kf.split(cv_index)), file=sys.stdout)):
        
        modality_df = df.copy(deep=True)
        train_px = cv_index[train]
        valid_px = cv_index[test]

        # Apply feature selection if filter provided
        if filter is not None:
            modality_df = l1_filter_features_df(modality_df, filter['l1_selection_df'], 
                                              outcomes, valid_px, **filter['kwargs'])

        # Feature Engineering
        if feature_engineering:
            modality_df = apply_feature_engineering(modality_df, train_px, valid_px)
        
        # Clean data for XGBoost (convert object columns to numeric)
        modality_df = clean_data_for_xgboost(modality_df)
        
        n_features.append(len(modality_df.columns))

        # Prepare data
        train_features = modality_df.loc[train_px]
        valid_features = modality_df.loc[valid_px]
        
        train_labels = outcomes.loc[train_px, label_col]
        valid_labels = outcomes.loc[valid_px, label_col].values

        # Handle missing values
        train_features = train_features.fillna(train_features.median())
        valid_features = valid_features.fillna(train_features.median())

        # Preprocessing
        train_features_processed, valid_features_processed = preprocess_features(
            train_features, valid_features, train_labels, enable_power_transform=False
        )

        # Random Forest parameters optimized for medical data
        rf_params = {
            'n_estimators': n_estimators,
            'max_depth': max_depth,
            'min_samples_split': 5,
            'min_samples_leaf': 2,
            'max_features': 'sqrt',  # Use sqrt of features
            'bootstrap': True,
            'oob_score': True,
            'random_state': 42,
            'n_jobs': -1,
            'class_weight': 'balanced'  # Handle class imbalance
        }

        # Train Random Forest
        clf = RandomForestClassifier(**rf_params)
        clf.fit(train_features_processed, train_labels)

        # Get feature importance
        actual_features = train_features_processed.columns
        importance_df = pd.DataFrame({
            'feature': actual_features,
            'importance': clf.feature_importances_,
            'fold': fold
        })
        feature_importance_list.append(importance_df)

        # Predict probabilities
        valid_scores = clf.predict_proba(valid_features_processed)[:, 1] - 0.5
        
        l_v_scores.extend(valid_scores)
        l_v_labels.extend(valid_labels)
        
        # Store results
        for idx, px in enumerate(valid_px):
            d_summarys_all[px] = {
                'label': valid_labels[idx],
                'score': valid_scores[idx],
                'fold': fold
            }

        # Calculate AUC for current fold
        if 1.0 in l_v_labels and 0.0 in l_v_labels:
            auc, ci = auc_roc_ci(l_v_labels, l_v_scores, 0.95)
            print(f"Fold [{fold + 1}] Random Forest AUC = {auc:.3f} +/- {(ci[1] - ci[0]) / 2.0:.3f} 95% CL")

    print(f"Avg N features: {np.mean(n_features):.1f}")
    
    # Aggregate feature importance
    feature_importance_df = pd.concat(feature_importance_list, ignore_index=True)
    feature_importance_agg = feature_importance_df.groupby('feature')['importance'].agg(['mean', 'std']).reset_index()
    feature_importance_agg = feature_importance_agg.sort_values('mean', ascending=False)

    return get_summary_df(d_summarys_all), feature_importance_agg


def train_LinearRegression(
    df: pd.DataFrame,
    outcomes: pd.DataFrame,
    filter=None,
    n_splits: int = 10,
    cv_index=None,
    label_col: str = 'label',
) -> tuple:
    """Train a Linear Regression model (continuous output) with CV.

    Produces scores from linear predictions; suitable for AUC computation.
    """
    from sklearn.linear_model import LinearRegression
    from sklearn.preprocessing import RobustScaler

    l_v_scores: list[float] = []
    l_v_labels: list[float] = []
    d_summarys_all: dict = {}

    if cv_index is None:
        cv_index = outcomes.index

    kf = KFold(n_splits=n_splits, random_state=0, shuffle=True)
    n_features = []

    for fold, (train, test) in enumerate(tqdm(list(kf.split(cv_index)), file=sys.stdout)):
        modality_df = df.copy(deep=True)
        # Ensure numeric-only data
        try:
            modality_df = clean_data_for_xgboost(modality_df)
        except Exception:
            modality_df = modality_df.select_dtypes(include=[np.number])

        train_px = cv_index[train]
        valid_px = cv_index[test]

        if filter is not None:
            modality_df = l1_filter_features_df(
                modality_df, filter['l1_selection_df'], outcomes, valid_px, **filter['kwargs']
            )

        # Impute with training medians only
        modality_df = modality_df.replace([np.inf, -np.inf], np.nan)
        train_medians = modality_df.loc[train_px].median()
        modality_df = modality_df.fillna(train_medians)

        n_features.append(len(modality_df.columns))

        train_features = modality_df.loc[train_px]
        valid_features = modality_df.loc[valid_px]
        train_labels = outcomes.loc[train_px, label_col]
        valid_labels = outcomes.loc[valid_px, label_col].values

        scaler = RobustScaler()
        X_train = scaler.fit_transform(train_features)
        X_valid = scaler.transform(valid_features)

        reg = LinearRegression()
        reg.fit(X_train, train_labels)

        # Use raw prediction as score, center roughly around 0 using -0.5 like other models
        valid_scores = reg.predict(X_valid) - 0.5

        l_v_scores.extend(valid_scores)
        l_v_labels.extend(valid_labels)

        if 1.0 in valid_labels and 0.0 in valid_labels:
            fold_auc, _ = auc_roc_ci(valid_labels, valid_scores, 0.95)
        else:
            fold_auc = 0.5

        for idx, px in enumerate(valid_px):
            d_summarys_all[px] = {
                'label': valid_labels[idx],
                'score': valid_scores[idx],
                'fold': fold,
                'auc': fold_auc,
            }

        if 1.0 in l_v_labels and 0.0 in l_v_labels:
            auc, ci = auc_roc_ci(l_v_labels, l_v_scores, 0.95)
            print(
                f"Fold [{fold + 1}] Linear Regression AUC = {auc:.3f} +/- {(ci[1] - ci[0]) / 2.0:.3f} 95% CL"
            )

    print(f"Avg N features: {np.mean(n_features):.1f}")
    return get_summary_df(d_summarys_all), None

def train_SVM(
    df: pd.DataFrame,
    outcomes: pd.DataFrame,
    filter=None,
    n_splits: int = 10,
    cv_index=None,
    label_col: str = 'label',
    kernel: str = 'rbf',
) -> tuple:
    """Train an SVM classifier with probability outputs.

    Uses similar preprocessing as XGB/RF helpers and returns a summary DataFrame.
    """
    from sklearn.svm import SVC

    l_v_scores = []
    l_v_labels = []
    d_summarys_all = {}

    if cv_index is None:
        cv_index = outcomes.index

    kf = KFold(n_splits=n_splits, random_state=0, shuffle=True)
    n_features = []

    for fold, (train, test) in enumerate(tqdm(list(kf.split(cv_index)), file=sys.stdout)):
        modality_df = df.copy(deep=True)
        train_px = cv_index[train]
        valid_px = cv_index[test]

        # Optional filter
        if filter is not None:
            modality_df = l1_filter_features_df(modality_df, filter['l1_selection_df'], outcomes, valid_px, **filter['kwargs'])

        # Clean and numeric-only
        modality_df = clean_data_for_xgboost(modality_df)

        # Split
        train_features = modality_df.loc[train_px]
        valid_features = modality_df.loc[valid_px]
        train_labels = outcomes.loc[train_px, label_col]
        valid_labels = outcomes.loc[valid_px, label_col].values

        # Impute with training medians only
        train_medians = train_features.median()
        train_features = train_features.fillna(train_medians)
        valid_features = valid_features.fillna(train_medians)

        # Preprocess via existing pipeline (without power transform)
        train_features_processed, valid_features_processed = preprocess_features(
            train_features, valid_features, train_labels, enable_power_transform=False
        )

        # Scale (standard)
        scaler = StandardScaler()
        train_features_scaled = scaler.fit_transform(train_features_processed)
        valid_features_scaled = scaler.transform(valid_features_processed)

        n_features.append(train_features_processed.shape[1])

        # Train SVM
        model = SVC(kernel=kernel, probability=True, class_weight='balanced', random_state=42)
        model.fit(train_features_scaled, train_labels)

        # Predict probabilities
        valid_scores = model.predict_proba(valid_features_scaled)[:, 1] - 0.5

        l_v_scores.extend(valid_scores)
        l_v_labels.extend(valid_labels)

        # Fold AUC
        if 1.0 in valid_labels and 0.0 in valid_labels:
            fold_auc, _ = auc_roc_ci(valid_labels, valid_scores, 0.95)
        else:
            fold_auc = 0.5

        # Store
        for idx, px in enumerate(valid_px):
            d_summarys_all[px] = {
                'label': valid_labels[idx],
                'score': valid_scores[idx],
                'fold': fold,
                'auc': fold_auc,
            }

        if 1.0 in l_v_labels and 0.0 in l_v_labels:
            auc, ci = auc_roc_ci(l_v_labels, l_v_scores, 0.95)
            print(
                f"Fold [{fold + 1}] SVM {kernel.upper()} AUC = {auc:.3f} +/- {(ci[1] - ci[0]) / 2.0:.3f} 95% CL"
            )

    print(f"Avg N features: {np.mean(n_features):.1f}")
    return get_summary_df(d_summarys_all), None

def rf_pca(df, hue_series, palette=None, plot=True, hold=False, init=True, marker=None, transform=None, hue_order=None, save_name=None, color=None, legend_name=''):
    df = df.reset_index().set_index('main_index').drop(columns=["job_tag", "lesion_index", "site"], errors='ignore')

    n_com = 2
    
    fx_to_use = df

    if transform is None:
        scaler = PowerTransformer()
        pca = PCA(n_components=n_com, whiten=True)
        print ("Running PCA()")
        # pca = MDS()
        df_pca = pd.DataFrame(pca.fit_transform(scaler.fit_transform(fx_to_use)), columns=[f'pc{i}' for i in range(n_com)], index=fx_to_use.index)
    else:
        scaler, pca = transform
        df_pca = pd.DataFrame(pca.transform(scaler.transform(fx_to_use)), columns=[f'pc{i}' for i in range(n_com)], index=fx_to_use.index)

    if hue_series is not None:
        hue_series = hue_series.values

    if plot:
        if init: plt.figure(figsize=(8,8))    
        sns.scatterplot(df_pca['pc0'], df_pca['pc1'], hue=hue_series, hue_order=hue_order, palette=palette, marker=marker, color=color)
        plt.legend(title=legend_name, loc='bottom right')#, bbox_to_anchor=(1, 0.5))
        # plt.xlim(-2, 4)
        # plt.ylim(-2, 4)
        plt.xlabel("Principal Component 1")
        plt.ylabel("Principal Component 2")
        if save_name is not None: plt.savefig(save_name)
        # if not hold: plt.show()
                
    return scaler, pca

def rf_pca_V2(df, hue_series, transform=None):
    df = df.reset_index().set_index('main_index').drop(columns=["job_tag", "lesion_index", "site"], errors='ignore')

    n_com = 2
    
    fx_to_use = df

    if transform is None:
        scaler = PowerTransformer()
        pca = PCA(n_components=n_com, whiten=True)
        print ("Running PCA()")
        # pca = MDS()
        df_pca = pd.DataFrame(pca.fit_transform(scaler.fit_transform(fx_to_use)), columns=[f'pc{i}' for i in range(n_com)], index=fx_to_use.index)
    else:
        scaler, pca = transform
        df_pca = pd.DataFrame(pca.transform(scaler.transform(fx_to_use)), columns=[f'pc{i}' for i in range(n_com)], index=fx_to_use.index)

    print (len(df_pca), len(hue_series))         
    return pd.concat([df_pca, hue_series], axis=1)

def rf_features(df, hue_series, fx, palette=None, plot=True, hold=False, init=True, marker=None, transform=None, save_name=None):
    df = df.reset_index().set_index('main_index').drop(columns=["job_tag", "lesion_index", "site"], errors='ignore')

    n_com = 2
    df = df[list(fx)]
    if transform is None:
        scaler = PowerTransformer()
        df = pd.DataFrame(scaler.fit_transform(df), columns=df.columns, index=df.index)
    else:
        scaler = transform
        df = pd.DataFrame(scaler.transform(df), columns=df.columns, index=df.index)

    
    if plot:
        if init: plt.figure(figsize=(8,8))    
        sns.scatterplot(df[fx[0]], df[fx[1]], hue=hue_series.values, palette=palette, marker=marker)
        plt.legend(title=hue_series.name)
        # plt.xlim(-2, 4)
        # plt.ylim(-2, 4)
        if save_name is not None: plt.savefig(save_name)
        if not hold: plt.show()
            

def generate_pca_figure_clusters(df, lesion_ids=None):
    df_rand = df[df.index.isin(['pertubation-radiomics'], level='job_tag')]
    df_filt = df[df.index.isin(['filtered-radiomics'], level='job_tag')]

    df_rand_ALL = df_rand[df_rand.index.isin(['PC', 'PL', 'LN'], level='site')]
    df_filt_ALL = df_filt[df_filt.index.isin(['PC', 'PL', 'LN'], level='site')]

    df_rand_ALL['global_lesion_id'] = df_rand_ALL.index.get_level_values(0) + '-' + df_rand_ALL['lesion_index'].astype(str)
    df_filt_ALL['global_lesion_id'] = df_filt_ALL.index.get_level_values(0) + '-' + df_filt_ALL['lesion_index'].astype(str)

    if lesion_ids is None:
        lesion_ids = np.random.default_rng(4).choice(df_rand_ALL.set_index('global_lesion_id').index.unique(), size=20, replace=False)

    df_rand_sub = df_rand_ALL[df_rand_ALL['global_lesion_id'].isin(lesion_ids)]
    df_filt_sub = df_filt_ALL[df_filt_ALL['global_lesion_id'].isin(lesion_ids)]

    transform = rf_pca(
        df_rand_ALL.drop(columns=['global_lesion_id']),
        hue_series=df_rand_ALL['global_lesion_id'],
        plot=False,
    )
    # return df_ALL
    transform = rf_pca(
        df_rand_sub.drop(columns=['global_lesion_id']),
        transform = transform,
        hue_series=df_rand_sub['global_lesion_id'],
        plot=True,
        hold=True
    )

    transform = rf_pca(
        df_filt_sub.drop(columns=['global_lesion_id']),
        transform = transform,
        hue_series=None,
        plot=True,
        init=False,
        color='k'
    )

    apply_style()


def generate_pca_figure_1d(df, df_outcome, lesion_ids=None, color=None, replace_id=None):
    df_rand = df[df.index.isin(['pertubation-radiomics'], level='job_tag')]
    df_filt = df[df.index.isin(['filtered-radiomics'], level='job_tag')]

    # outlier_counts,  sel_fx_outlier = select_outlier_stable_features(df, cutoff=6)
    # variance_scores, sel_fx_robust  = select_by_interlesion_variance(df, cutoff=0.15)
    # fx_to_use = sorted(set(sel_fx_outlier).intersection(set(sel_fx_robust)))

    fx_to_use, df_coef = select_radiomics_features_elastic(df.reset_index().set_index('main_index'), df_outcome, robustness_cutoff=0.15, outlier_cutoff=6, l1_strength=0.1) 
    print (len(fx_to_use))

    df_rand_ALL = df_rand[df_rand.index.isin(['PC', 'PL', 'LN'], level='site')]
    df_filt_ALL = df_filt[df_filt.index.isin(['PC', 'PL', 'LN'], level='site')]

    df_rand_ALL['global_lesion_id'] = df_rand_ALL.index.get_level_values(0) + '-' + df_rand_ALL['lesion_index'].astype(str)
    df_filt_ALL['global_lesion_id'] = df_filt_ALL.index.get_level_values(0) + '-' + df_filt_ALL['lesion_index'].astype(str)

    if lesion_ids is None:
        lesion_ids = np.random.default_rng(4).choice(df_rand_ALL.set_index('global_lesion_id').index.unique(), size=20, replace=False)

    
    
    df_rand_sub = df_rand_ALL[df_rand_ALL['global_lesion_id'].isin(lesion_ids)]
    df_filt_sub = df_filt_ALL[df_filt_ALL['global_lesion_id'].isin(lesion_ids)]

    transform = rf_pca(
        df_filt_ALL.drop(columns=['global_lesion_id'])[fx_to_use],
        hue_series=df_filt_ALL['global_lesion_id'],
        plot=False,
    )

    df_rand_sub = df_rand_sub.reset_index().set_index('global_lesion_id').drop(columns=["main_index", "job_tag", "lesion_index", "site"], errors='ignore')
    df_filt_sub = df_filt_sub.reset_index().set_index('global_lesion_id').drop(columns=["main_index", "job_tag", "lesion_index", "site"], errors='ignore')

    scaler, pca = transform
    df_rand_sub = pd.DataFrame(pca.transform(scaler.transform(df_rand_sub[fx_to_use])), columns=[f'pc{i}' for i in range(2)], index=df_rand_sub.index).reset_index()
    df_filt_sub = pd.DataFrame(pca.transform(scaler.transform(df_filt_sub[fx_to_use])), columns=[f'pc{i}' for i in range(2)], index=df_filt_sub.index)

    return df_rand_sub, df_filt_sub
    # # return df_rand_sub

    # plt.figure(figsize=(4,4))
    # sns.violinplot(data=df_rand_sub, y='global_lesion_id', x='pc0', color=color, label='Pertubations')

    # if replace_id: lesion_id = replace_id
    # else: lesion_id = lesion_ids[0]

    # plt.plot([df_filt_sub['pc0'], df_filt_sub['pc0']], [-0.5, 0.5], color='k', linestyle='--', label=f'Original [{lesion_id}]')
    # plt.legend()
    # plt.xlabel('Principal Component 1')
    # plt.ylabel('')
    # plt.yticks([])

    # return df_rand_sub

def generate_genomic_lr_fig(df_genomic, df_outcomes, panel='4B'):
    df_genomic_relabled = df_genomic.copy(deep=True)
    df_genomic_relabled.columns = [col.replace("driver_binarized", "Mutation").replace(": AMP_binarized", " Amplification") for col in df_genomic_relabled.columns]

    df_nontmb = df_genomic.loc[:, ~df_genomic.columns.str.contains('TMB')]
    df_tmb    = df_genomic.loc[:,  df_genomic.columns.str.contains('TMB')]

    df_nontmb_relabled = df_nontmb
    df_nontmb_relabled.columns = [col.replace("driver_binarized", "Mutation").replace(": AMP_binarized", " Amplification") for col in df_nontmb_relabled.columns]

    _, gen_coefs_N = train_LR(df_nontmb_relabled, df_outcomes.loc[df_tmb.index], None, get_coef_data=True)
    _, gen_coefs_H = train_LR(df_genomic_relabled, df_outcomes.loc[df_genomic.index], get_coef_data=True)

    gen_coefs_N = gen_coefs_N[['EGFR Mutation', 'STK11 Mutation']]
    gen_coefs_H = gen_coefs_H[['EGFR Mutation', 'STK11 Mutation', 'TMB']]

    gen_coefs_N['Fit'] = 'Fit Without TMB'
    gen_coefs_H['Fit'] = 'Fit With TMB'

    df_gen_data = pd.concat( [
        gen_coefs_N.loc['coef'].melt(id_vars='Fit'),
        gen_coefs_H.loc['coef'].melt(id_vars='Fit')
    ])

    if panel is not None:
        df_gen_data.to_excel('./excel/4B.xlsx', sheet_name='4B')

    plt.figure(figsize=(10,6))
    ax = sns.violinplot(data=df_gen_data, x='variable', y='value', hue='Fit', cut=0, palette=sns.color_palette("GnBu", 3))
    pairs = [
        [('EGFR Mutation', 'Fit Without TMB'), ('EGFR Mutation', 'Fit With TMB')],
        [('STK11 Mutation', 'Fit Without TMB'), ('STK11 Mutation', 'Fit With TMB')],
    ]

    annotator = Annotator(ax, pairs, data=df_gen_data, x='variable', y='value', hue='Fit')
    annotator.configure(test='Mann-Whitney', text_format='star')
    annotator.apply_and_annotate()

    plt.legend(frameon=False)
    plt.ylim(None,0.6)
    apply_style()
    plt.xlabel(None)

    plt.ylabel("LR Coefficient")

def filter_dict(old_dict, keys):
    new_dict = {}
    for key in keys:
        if key in old_dict.keys():
            new_dict[key] = copy.deepcopy(old_dict[key])

    return new_dict

def check_modality_counts(df_mask_disc, df_outcome_disc, df_mask_test, df_outcome_test):
    df_disc = df_mask_disc.join(df_outcome_disc)
    df_test = df_mask_test.join(df_outcome_test)

    for mod in df_mask_test.columns:
        print (mod)
        print ( df_disc[df_disc[mod]]['label'].mean() )
        print ( df_test[df_test[mod]]['label'].mean() )


def generate_pca_comparision(df_std, df_alt, df_std_clinical, df_alt_clinical, sites, filter=None):

    df_std = df_std[df_std.index.isin(['pertubation-radiomics'], level='job_tag')]
    df_alt = df_alt[df_alt.index.isin(['pertubation-radiomics'], level='job_tag')]

    df_std_site  = df_std[df_std.index.isin(sites, level='site')]
    df_alt_site  = df_alt[df_alt.index.isin(sites, level='site')]


    transform = rf_pca(
        df_std,
        hue_series=None,
        plot=False,
    )

    rf_pca(
        df_std_site,
        hue_series=df_std_clinical.loc[df_std_site.index.get_level_values(0),'label'].replace({1:'POD-Disc', 0:'PR/CR-Disc'}), 
        hue_order=['POD-Disc', 'PR/CR-Disc'],
        transform = transform,
        palette='PuBu',
        hold=True
    )

    rf_pca(
        df_alt_site,
        hue_series=df_alt_clinical.loc[df_alt_site.index.get_level_values(0),'label'].replace({1:'POD-Valid', 0:'PR/CR-Valid'}), 
        hue_order=['POD-Valid', 'PR/CR-Valid'],
        transform = transform,
        palette='OrRd',
        init=False
    )

def generate_pca_figure(df, df_clinical):
    df = df[df.index.isin(['pertubation-radiomics'], level='job_tag')]

    df_ALL = df[df.index.isin(['PC', 'PL', 'LN'], level='site')]
    df_PC  = df[df.index.isin(['PC'], level='site')]
    df_PL  = df[df.index.isin(['PL'], level='site')]
    df_LN  = df[df.index.isin(['LN'], level='site')]

    print (df_clinical.loc[df_PC.index.get_level_values(0),'label'].mean())
    print (df_clinical.loc[df_PL.index.get_level_values(0),'label'].mean())
    print (df_clinical.loc[df_LN.index.get_level_values(0),'label'].mean())

    transform = rf_pca(
        df_ALL,
        hue_series=df_clinical.loc[df_ALL.index.get_level_values(0),'label'],
        plot=False,
    )

    rf_pca(
        df_PC,
        hue_series=df_clinical.loc[df_PC.index.get_level_values(0),'label'].replace({1:'SD/PD Parenchymal Lesions', 0:'PR/CR Parenchymal Lesions'}), 
        transform = transform,
        palette='PuBu',
        hue_order=['PR/CR Parenchymal Lesions', 'SD/PD Parenchymal Lesions'],
        hold=True
    )
    rf_pca(
        df_PL,
        hue_series=df_clinical.loc[df_PL.index.get_level_values(0),'label'].replace({1:'SD/PD Pleural Lesions', 0:'PR/CR Pleural Lesions'}),
        transform = transform,
        palette='YlGn',
        hold=True,
        hue_order=['PR/CR Pleural Lesions', 'SD/PD Pleural Lesions'],

        init=False,

    )
    rf_pca(
        df_LN,
        hue_series=df_clinical.loc[df_LN.index.get_level_values(0),'label'].replace({1:'SD/PD Nodal Lesions', 0:'PR/CR Nodal Lesions'}),
        transform = transform,
        palette='OrRd',
        init=False,
        hue_order=['PR/CR Nodal Lesions', 'SD/PD Nodal Lesions'],

        save_name="site_responders_breakdown.pdf"

    )

    apply_style()


def generate_pca_figure_V2(df, df_clinical):
    df = df.reset_index().set_index(['main_index', 'job_tag', 'site'])
    print (df.index)
    df = df[df.index.isin(['pertubation-radiomics'], level='job_tag')]

    df_ALL = df[df.index.isin(['PC', 'PL', 'LN'], level='site')]
    df_PC  = df[df.index.isin(['PC'], level='site')]
    df_PL  = df[df.index.isin(['PL'], level='site')]
    df_LN  = df[df.index.isin(['LN'], level='site')]

    print (df_clinical.loc[df_PC.index.get_level_values(0),'label'].mean())
    print (df_clinical.loc[df_PL.index.get_level_values(0),'label'].mean())
    print (df_clinical.loc[df_LN.index.get_level_values(0),'label'].mean())

    transform = rf_pca(
        df_ALL,
        hue_series=df_clinical.loc[df_ALL.index.get_level_values(0),'label'],
        plot=False,
    )

    df_pca_pc = rf_pca_V2(
        df_PC,
        hue_series=df_clinical.loc[df_PC.index.get_level_values(0),'label'].replace({1:'SD/PD', 0:'PR/CR'}), 
        transform = transform,
    )
    df_pca_pl = rf_pca_V2(
        df_PL,
        hue_series=df_clinical.loc[df_PL.index.get_level_values(0),'label'].replace({1:'SD/PD', 0:'PR/CR'}),
        transform = transform
    )
    df_pca_ln = rf_pca_V2(
        df_LN,
        hue_series=df_clinical.loc[df_LN.index.get_level_values(0),'label'].replace({1:'SD/PD', 0:'PR/CR'}),
        transform = transform
    )

    df_pca_pc_all = rf_pca_V2(
        df_PC,
        hue_series=df_clinical.loc[df_PC.index.get_level_values(0),'label'].replace({1:'All', 0:'All'}), 
        transform = transform,
    )
    df_pca_pl_all = rf_pca_V2(
        df_PL,
        hue_series=df_clinical.loc[df_PL.index.get_level_values(0),'label'].replace({1:'All', 0:'All'}),
        transform = transform
    )
    df_pca_ln_all = rf_pca_V2(
        df_LN,
        hue_series=df_clinical.loc[df_LN.index.get_level_values(0),'label'].replace({1:'All', 0:'All'}),
        transform = transform
    )
    df_pca_pc['site'] = 'Parencymal'
    df_pca_pl['site'] = 'Pleural'
    df_pca_ln['site'] = 'Nodal'

    df_pca_pc_all['site'] = 'Parencymal'
    df_pca_pl_all['site'] = 'Pleural'
    df_pca_ln_all['site'] = 'Nodal'
    # plt.figure(figsize=(10,10))
    df = pd.concat([df_pca_pc, df_pca_pl, df_pca_ln])

    print (df)
    # sns.scatterplot(df['pc0'], df['pc1'], hue=df['label'])
    # apply_style()

    plt.figure(figsize=(8,8))
    df = pd.concat([df, df_pca_pc_all, df_pca_pl_all, df_pca_ln_all], axis=0)
    print (df.to_excel('./excel/2C.xlsx', sheet_name='2C'))
    ax = sns.violinplot(data=df,  x='site', y='pc0', hue='label', cut=0, hue_order=['PR/CR', 'SD/PD', 'All'], split=False, palette=['#a6bddb', '#0570b0', '#341C8D'])

    print (df.groupby(['site', 'label']).count())

    pairs = [
        [('Parencymal', 'SD/PD'), ('Parencymal', 'PR/CR')],
        [('Pleural', 'SD/PD'), ('Pleural', 'PR/CR')],
        [('Nodal', 'SD/PD'), ('Nodal', 'PR/CR')],

        [('Parencymal', 'All'), ('Pleural', 'All')],
        [('Parencymal', 'All'), ('Nodal', 'All')],
        [('Nodal', 'All'), ('Pleural', 'All')],
    ]
    annotator = Annotator(ax, pairs, data=df, x='site', y='pc0', hue='label', cut=0, palette='YlOrRd')
    annotator.configure(test='Mann-Whitney', text_format='star')
    annotator.apply_and_annotate()

    plt.ylabel("Principal Component")
    plt.xlabel("Lesion Site")

    ax.get_legend().remove()

    plt.legend(loc='lower center',bbox_to_anchor=(0.5, 0.95), ncol=3, frameon=False)
    apply_style()

def check_pca_figure(df_disc, df_clinical_disc, df_test, df_clinical_test, site='PC'):
    df_disc = df_disc[df_disc.index.isin(['pertubation-radiomics'], level='job_tag')]
    df_test = df_test[df_test.index.isin(['pertubation-radiomics'], level='job_tag')]

    df_ALL = df_disc[df_disc.index.isin(['PC', 'PL', 'LN'], level='site')]
    df_PC_test  = df_test[df_test.index.isin([site], level='site')]
    df_PC_disc  = df_disc[df_disc.index.isin([site], level='site')]


    transform = rf_pca(
        df_ALL,
        hue_series=None,
        plot=False,
    )

    rf_pca(
        df_PC_disc,
        hue_series=df_clinical_disc.loc[df_PC_disc.index.get_level_values(0),'label'].replace({1:'Discovery POD-PC', 0:'Discovery PR/CR-PC'}), 
        transform = transform,
        palette='PuBu',
        hold=True
    )
  
    rf_pca(
        df_PC_test,
        hue_series=df_clinical_test.loc[df_PC_test.index.get_level_values(0),'label'].replace({1:'Test POD-PC', 0:'Test PR/CR-PC'}), 
        transform = transform,
        palette='OrRd',
        init=False,
    )
  

def check_features_figure(df_disc, df_clinical_disc, df_test, df_clinical_test, fx, site='PC'):
    df_disc = df_disc[df_disc.index.isin([RAD_JOB_TAG], level='job_tag')]
    df_test = df_test[df_test.index.isin([RAD_JOB_TAG], level='job_tag')]

    df_ALL = df_disc[df_disc.index.isin(['PC', 'PL', 'LN'], level='site')]
    df_PC_test  = df_test[df_test.index.isin([site], level='site')]
    df_PC_disc  = df_disc[df_disc.index.isin([site], level='site')]

    transform = rf_features(
        df_PC_disc,
        fx=fx,
        hue_series=None,
        plot=False,
    )
    rf_features(
        df_PC_disc,
        hue_series=df_clinical_disc.loc[df_PC_disc.index.get_level_values(0),'label'].replace({1:'Discovery POD-PC', 0:'Discovery PR/CR-PC'}), 
        fx=fx,
        transform = transform,
        palette='PuBu',
        hold=True
    )
  
    rf_features(
        df_PC_test,
        hue_series=df_clinical_test.loc[df_PC_test.index.get_level_values(0),'label'].replace({1:'Test POD-PC', 0:'Test PR/CR-PC'}), 
        fx=fx,
        transform = transform,
        palette='OrRd',
        init=False,
    )
  

def get_null_mean_error(model):
    if 'MILR' in model:
        csv_files = glob.glob('tests/null_permutation_MILR/*csv')
    else:
        csv_files = glob.glob('tests/null_permutation/*csv')

    if not csv_files:
        return 0.5, 0

    df_permutations = pd.concat([pd.read_csv(f).set_index('model') for f in csv_files])

    
    try:
        df_permutations = df_permutations.loc[[model]]
    except:
        return 0.5, 0

    model_mean  = df_permutations['auc'].mean()
    sem_error   =  df_permutations['auc'].sem()
    prop_error  = np.sqrt(df_permutations['error'].pow(2).mean())

    return model_mean, np.sqrt(sem_error**2 + prop_error**2)



from sklearn.metrics import roc_curve, auc

def generate_auc_fold_plot(labels, scores, title='Receiver operating characteristic', merge=True, average=True, figsize=(6,6), max_folds=10, names=None, extra_opts=None):
    """ Makes the nice fold-wise, average, and merged AUROC plots
    labels: a list of label arrays
    scores: a list of score arrays
    title: A title for the plot
    figsize: Figure size
    merge: Whether to merge the list of labels, scores in CV fashion (e.g. set to false for subsampling)
    max_folds: Maximum number of folds to show
    """
    if extra_opts is None: extra_opts = {}
        
    plt.figure(figsize=figsize)
    tprs = []
    aucs = []
    
    l_v_scores =[]
    l_v_labels = []

    mean_fpr = np.linspace(0, 1, 100)

    for i, (fold_labels, fold_scores) in enumerate(zip(labels, scores)):
        fpr, tpr, thresholds = roc_curve(fold_labels, fold_scores)
        tprs.append(np.interp(mean_fpr, fpr, tpr))
        tprs[-1][0] = 0.0
        roc_auc = auc(fpr, tpr)
        aucs.append(roc_auc)
        
        
        if names is not None:
            label = '%s (AUC = %0.2f), N=%d patients' % (names[i], roc_auc, len(fold_labels))
            opts = {'alpha':1.0, 'lw':1}
            opts.update(extra_opts.get(names[i], {}))
        else:
            label = 'Fold %d (AUC = %0.2f), N=%d patients' % (i + 1, roc_auc, len(fold_labels))
            opts = {'alpha':0.5, 'lw':1}
            alpha = 0.5
            
        if max_folds is None or i < max_folds: 
            plt.plot(fpr, tpr, **opts,  label=label)
        else:
            plt.plot(fpr, tpr, **opts)

        # print ('Fold %d (AUC = %0.2f), N=%d' % (i + 1, roc_auc, len(fold_labels)))
        
        if merge:
            l_v_scores.extend(fold_scores)
            l_v_labels.extend(fold_labels)

    if merge:
        fpr, tpr, thresholds = roc_curve(l_v_labels, l_v_scores)
        tprs[-1][0] = 0.0
        roc_auc = auc(fpr, tpr)
        aucs.append(roc_auc)
        plt.plot(fpr, tpr, lw=2, color='k', label='Merged ROC (AUC = %0.2f), N=%d patients' % (roc_auc, len(l_v_labels)))

    if average: 
        mean_tpr = np.mean(tprs, axis=0)
        mean_tpr[-1] = 1.0
        mean_auc = auc(mean_fpr, mean_tpr)
        std_auc = np.std(aucs)
        plt.plot(mean_fpr, mean_tpr, color='b',
                 label=r'Mean ROC (AUC = %0.2f $\pm$ %0.2f), N=%d folds' % (mean_auc, std_auc, len (tprs)),
                 lw=2, alpha=.8)

        std_tpr = np.std(tprs, axis=0)
        tprs_upper = np.minimum(mean_tpr + std_tpr, 1)
        tprs_lower = np.maximum(mean_tpr - std_tpr, 0)
        plt.fill_between(mean_fpr, tprs_lower, tprs_upper, color='grey', alpha=.2,
                         label=r'$\pm$ 1 std. dev.')

    plt.plot([0, 1], [0, 1], linestyle='--', lw=2, color='r',label='Chance', alpha=.8)

    plt.xlim([-0.05, 1.05])
    plt.ylim([-0.05, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(title)
    plt.legend(loc="lower right")
    plt.savefig(f'vector_figs/sup_{title}.svg', bbox_inches='tight')
    plt.close()


def generate_auc_plot_V2(d_summarys_dfs, models, annot_list=None, show_errors=False, ss_aucs = None, panel= None):
  
    if ss_aucs is None: ss_aucs = {}

    xnames = []
    aucs = []
    errs = []
    colors = []
    sigmas = []

    null_bottoms = []
    null_tops = []
    null_heights = []
    null_means = []

    ss_means = []
    ss_tops = []
    ss_bottoms = []
    ss_heights = []
    ss_meds = []

    for num, model in enumerate(models.keys()):

        if model in d_summarys_dfs.keys():
            df = d_summarys_dfs[model]
            auc, ci = auc_roc_ci((df['label']), df['score'], 0.95)

            print (f" >>> {model}, AUC={auc:.2f}, 95% CI {ci[0]:.2f}-{ci[1]:.2f}")

            if 'fold' in df:
                folds = df['fold'].unique()
                folds.sort()
                score_list = [df.loc[df.fold==fold, 'score'] for fold in folds]
                label_list = [df.loc[df.fold==fold, 'label'] for fold in folds]
                generate_auc_fold_plot(label_list, score_list, title=f'ROC 10-CV {model}', merge=True, max_folds= None, figsize=(12, 12))

        else:
            auc, ci = 0, (0, 0)
        # print (auc, ci)
        xnames.append(f"{model}")
        aucs.append (auc)
        errs.append ((ci[1]-ci[0]) / 2.0)
        colors.append(models[model]['color'])

        null_mean, null_err = get_null_mean_error(model)
        null_bottoms.append (null_mean-null_err)
        null_heights.append (2 * null_err)
        null_means.append (null_mean)
        null_tops.append( null_mean + null_err)

        if model in d_summarys_dfs.keys():

            auc, ci = auc_roc_ci((df['label']), df['score'], 0.68)
            sigma_deviation = np.abs(auc - null_mean) / ((((ci[1]-ci[0]) / 2.0) + null_err) / 2.0) 
        else:
            sigma_deviation = 0

        sigmas.append( sigma_deviation )

        if ss_aucs.get(model, None) is not None:
            ss_mean, ss_err = np.array(ss_aucs.get(model))[:, 0].mean(), ( np.array(ss_aucs.get(model))[:, 0] ).std()

            ss_med = np.median (np.array(ss_aucs.get(model))[:, 0])

            ss_labels = np.array(ss_aucs.get(model))[:, 3]
            ss_scores = np.array(ss_aucs.get(model))[:, 2]

            generate_auc_fold_plot(ss_labels, ss_scores, title=f'ROC Subsample {model}', merge=False, max_folds= 10, figsize=(12, 12))
        else:
            ss_mean, ss_err, ss_med = 0, 0, 0

        ss_means.append(ss_mean)
        ss_bottoms.append (ss_mean - ss_err )
        ss_tops.append (ss_mean + ss_err )
        ss_heights.append (2 * ss_err )
        ss_meds.append(ss_med)


    plt.figure(figsize=((len(models) + 1), 8))

    out = {
        'model': xnames,
        'auc': aucs,
        'auc_upper_95CI': np.array(aucs) + np.array(errs),
        'auc_lower_95CI': np.array(aucs) - np.array(errs),
    }
    
    if show_errors:
        out.update( {
            'null_upper_1sigma': null_tops,
            'null_lower_1sigma': null_bottoms,
            'subsample_upper_1sigma': ss_tops,
            'subsample_lower_1sigma': ss_bottoms,     
        }
        )

    print (panel)
    if panel is not None:
        print (pd.DataFrame(out))
        pd.DataFrame(out).to_excel(f'./excel/{panel}.xlsx', sheet_name=panel)

    bars = plt.bar(xnames, aucs, bottom=0., yerr=errs, color=colors, capsize=4, edgecolor = (0,0,0, 0.8))
    if show_errors:
        for i, bar in enumerate(bars): 
            bbox = bar.get_bbox()
            plt.plot([bbox.x0, bbox.x1],[bbox.y1, bbox.y1], color='k', lw=3)

            stars = '*' * min(int(sigmas[i]), 4)

            plt.text((bbox.x0+bbox.x1)/2.0, bbox.y1 + errs[i] + 0.005, stars, weight='bold', va='center', ha='center',  fontsize=FONT_BASE['size'] * 1.5)

    plt.xticks(rotation=35, ha='right')

    plt.ylim(0.5, 1)

    plt.ylabel("AUC")
    # plt.xlabel("Model")

    if annot_list:
        for section in annot_list:
            left = -1
            right  = -1
            for num, model in enumerate(models.keys()):
                if model == section['left']: left=num-0.5
                if model == section['right']: right=num-0.5
            if not left > -1 and right > -1: continue

            plt.plot([left, left], [0.5, 1], 'k--')
            plt.text((left+right)/2.0 + 0.5, 0.93, section['name'], weight='bold', va='bottom', ha='center')

    plt.xlim(-0.5, len(xnames) - 0.5 )


    if show_errors:
        bars = plt.bar(xnames, null_heights, bottom=null_bottoms, color='None', fc='None', hatch='//', edgecolor = (0,0,0, 0.8))
        for i, bar in enumerate(bars): 
            bbox = bar.get_bbox()
            bar.set_edgecolor('r')
            plt.plot([bbox.x0, bbox.x1],[null_means[i],null_means[i]], 'r--', lw=1)

    if ss_aucs is not None:
        bars = plt.bar(xnames, ss_heights, bottom=ss_bottoms, color='None', alpha=0.5, hatch='\\\\\\\\', edgecolor = (0,0,0, 0.8))
        for i, bar in enumerate(bars): 
            bbox = bar.get_bbox()
            # plt.plot([bbox.x0, bbox.x1],[ss_means[i],ss_means[i]], 'r', lw=3)
            # plt.plot([bbox.x0, bbox.x1],[ss_meds[i],ss_meds[i]], 'g',  lw=3)
            
    apply_style()
    # plt.errorbar(aucs, range(len(xnames)), xerr=errs, color='k', ecolor=colors, elinewidth=3, fmt='o')
    # plt.yticks(range(len(xnames)), xnames)
    # plt.ylim(-1,(len(models)))
    # if xlims:
    #     plt.xlim(xlims[0], xlims[1])
    # plt.ylim(0.45, None)
    return bars


from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score, accuracy_score 
def generate_metric_plot_V2(d_summarys_dfs, models, annot_list=None, panel=None):
    out = {}

    for metric in ['F1-score', 'Precision Score', 'Recall Score', 'AUC', 'Accuracy']:

        xnames = []
        aucs = []
        colors = []

        for num, model in enumerate(models.keys()):
        #     if not "fusion" in model: continue
            if model in d_summarys_dfs.keys():
                df = d_summarys_dfs[model]

                if metric == 'F1-score':
                    model_metric = f1_score(df['label'], np.where(df['score'] > 0, 1, 0))
                if metric == 'Precision Score':
                    model_metric = precision_score(df['label'], np.where(df['score'] > 0, 1, 0))
                if metric == 'Recall Score':
                    model_metric = recall_score(df['label'], np.where(df['score'] > 0, 1, 0))
                if metric == 'AUC':
                    model_metric = roc_auc_score(df['label'], df['score'])
                if metric == 'Accuracy':
                    model_metric = accuracy_score(df['label'], np.where(df['score'] > 0, 1, 0))
                print (f" >>> {model}, {metric}={model_metric:.2f}")

            else:
                auc, ci = 0, (0, 0)
            # print (auc, ci)
            xnames.append(f"{model}")
            aucs.append (model_metric)
            colors.append(models[model]['color'])

        plt.figure(figsize=((len(models) + 1), 8))

        out['Model'] = xnames
        out[metric] = aucs

        if panel is not None:
            print (pd.DataFrame(out))
            pd.DataFrame(out).to_excel(f'./excel/{panel}.xlsx', sheet_name=panel)

        bars = plt.bar(xnames, aucs, bottom=0., color=colors, capsize=4, edgecolor = (0,0,0, 0.8))
        for i, bar in enumerate(bars): 
            bbox = bar.get_bbox()
            plt.plot([bbox.x0, bbox.x1],[bbox.y1, bbox.y1], color='k', lw=3)
        plt.xticks(rotation=35, ha='right')

        plt.ylim(0., 1)

        plt.ylabel(metric)
        # plt.xlabel("Model")

        if annot_list:
            for section in annot_list:
                left = -1
                right  = -1
                for num, model in enumerate(models.keys()):
                    if model == section['left']: left=num-0.5
                    if model == section['right']: right=num-0.5
                if not left > -1 and right > -1: continue

                plt.plot([left, left], [0., 1], 'k--')
                plt.text((left+right)/2.0 + 0.5, 0.93, section['name'], weight='bold', va='bottom', ha='center')

        plt.xlim(-0.5, len(xnames) - 0.5 )
        apply_style()
        # plt.show()

        plt.savefig(f"vector_figs/{panel}-{metric}.svg", bbox_inches='tight')
        plt.show()
    return pd.DataFrame(out)


def build_model_modality_auc_table(summary_dfs: dict, label_col: str = 'label', score_col: str = 'score') -> pd.DataFrame:
    """Build a dynamic table with rows as model names and columns as modality/data types.

    The function parses keys in summary_dfs with the convention "<Model> <Modality>".
    Any new model following this naming will be added automatically.

    Returns a wide DataFrame where index are model names and columns are modality labels, values are AUC.
    """
    from sklearn.metrics import roc_auc_score

    model_to_modality_to_auc: dict[str, dict[str, float]] = {}

    for key, df in summary_dfs.items():
        # Expect keys like "LR Clinical", "XGB Rad-PC", "DyAM Gen", "RF IHC-A"
        if not isinstance(key, str) or ' ' not in key:
            # Skip entries that do not match the naming convention
            continue

        model_name, modality_label = key.split(' ', 1)

        # Validate required columns
        if not isinstance(df, pd.DataFrame):
            continue
        if label_col not in df.columns or score_col not in df.columns:
            continue

        labels = df[label_col]
        scores = df[score_col]

        # Guard against degenerate cases
        if len(labels) == 0 or len(scores) == 0:
            continue
        if labels.nunique() < 2:
            # AUC undefined when only one class present; skip
            continue
        try:
            auc_val = float(roc_auc_score(labels, scores))
        except Exception:
            continue

        if model_name not in model_to_modality_to_auc:
            model_to_modality_to_auc[model_name] = {}
        model_to_modality_to_auc[model_name][modality_label] = auc_val

    if len(model_to_modality_to_auc) == 0:
        return pd.DataFrame()

    # Collect all modalities to ensure consistent columns
    all_modalities = sorted({m for d in model_to_modality_to_auc.values() for m in d.keys()})

    rows = []
    index = []
    for model_name in sorted(model_to_modality_to_auc.keys()):
        row = [model_to_modality_to_auc[model_name].get(mod, pd.NA) for mod in all_modalities]
        rows.append(row)
        index.append(model_name)

    result = pd.DataFrame(rows, index=index, columns=all_modalities)
    result.index.name = 'Model'
    return result


def get_friendly_name_mappings():
    """Return (model_map, modality_map) for pretty naming in reports/Excel.

    You can extend these mappings without changing downstream code.
    """
    model_map = {
        'LR': 'LR',
        'XGB': 'XGBoost',
        'RF': 'Random Forest',
        'LinReg': 'Linear Regression',
        'SVM': 'SVM',
        'DyAM': 'DyAM',
        'MILR': 'MILR',
    }

    modality_map = {
        'rad_lesion_pc': 'Rad-PC',
        'rad_lesion_pl': 'Rad-PL',
        'rad_lesion_ln': 'Rad-LN',
        'rad_lesion_lu': 'Rad-LU',
        'path_ihc_pdl1': 'IHC-A',
        'path_ihc_glcm': 'IHC-G',
        'gen_driver_mut_amp': 'Gen',
        'gen_driver_non_tmb': 'NonTMB',
        'gen_driver_tmb': 'TMB',
        'cnl_pdl1_score': 'PDL1',
        'cnl_dem_labs': 'Clinical',
        'Multimodal-Average': 'Multimodal-Average',
        'Rad+IHC-A': 'Rad+IHC-A',
        'Rad+IHC-G': 'Rad+IHC-G',
        'Rad+Gen': 'Rad+Gen',
        'IHC-A+Gen': 'IHC-A+Gen',
        'IHC-G+Gen': 'IHC-G+Gen',
        'Rad+IHC-A+Gen': 'Rad+IHC-A+Gen',
        'Rad+IHC-G+Gen': 'Rad+IHC-G+Gen',
        'Rad+IHC-A+Gen+PDL1': 'Rad+IHC-A+Gen+PDL1',
        'Rad+IHC-G+Gen+PDL1': 'Rad+IHC-G+Gen+PDL1',
        'Rad+Path+Gen+TMB+PDL1 (Full Fit)': 'Rad+Path+Gen+TMB+PDL1 (Full Fit)',
        'TMB+PDL1': 'TMB+PDL1',
    }

    return model_map, modality_map


def apply_friendly_names(df_wide: pd.DataFrame) -> pd.DataFrame:
    """Apply friendly names to model index and modality columns of a wide table.

    - Index: convert base model tokens (first word) per mapping, then combine as "<Model> <Modality>" if needed.
    - Columns: map raw modality keys to short labels.
    """
    if df_wide is None or df_wide.empty:
        return df_wide

    model_map, modality_map = get_friendly_name_mappings()

    # Map columns (modalities)
    new_cols = []
    for col in df_wide.columns:
        new_cols.append(modality_map.get(col, col))
    df_named = df_wide.copy()
    df_named.columns = new_cols

    # Map index (base model tokens) but keep full index text when it already looks like a full name
    new_index = []
    for idx in df_named.index:
        if not isinstance(idx, str):
            new_index.append(idx)
            continue
        token = idx.split(' ')[0]
        mapped = model_map.get(token, token)
        # Replace only the leading token
        new_index.append(idx.replace(token, mapped, 1))
    df_named.index = new_index
    df_named.index.name = 'Model'
    return df_named

def make_rad_violin_plots(df):
    df = df.reset_index().set_index(['main_index', 'job_tag', 'lesion_index'])
    df = df[df.index.isin([RAD_JOB_TAG], level='job_tag')]

    hue_order= list(df.index.get_level_values('lesion_index').sort_values().unique().astype(int))

    print ("PC", df.query(f"lesion_index == 1 or lesion_index == 2")[['original_shape_MeshVolume', 'original_shape_MajorAxisLength', 'original_shape_MinorAxisLength', 'original_shape_Sphericity']].describe())
    print ("PL", df.query(f"lesion_index == 3 or lesion_index == 4")[['original_shape_MeshVolume', 'original_shape_MajorAxisLength', 'original_shape_MinorAxisLength', 'original_shape_Sphericity']].describe())
    print ("LN", df.query(f"lesion_index == 5 or lesion_index == 6")[['original_shape_MeshVolume', 'original_shape_MajorAxisLength', 'original_shape_MinorAxisLength', 'original_shape_Sphericity']].describe())

    plt.figure(figsize=(30,10))
    plt.subplot(1,3,1)
    melted = df.reset_index().drop(columns="main_index").melt(id_vars=['lesion_index'], var_name='RF', value_name='vals')
    
    melted = melted[ melted["RF"].isin(["original_shape_MinorAxisLength", "original_shape_MajorAxisLength"])]
    melted['lesion_index'] = melted['lesion_index'].astype(int)
    melted['vals'] = melted['vals'].astype(float)

    ax = sns.violinplot(data=melted, x="RF", y='vals', hue='lesion_index', hue_order=hue_order, scale='width',cut=0, palette='rainbow_r')
    plt.tight_layout()
    plt.legend(ncol=3)
    plt.subplot(1,3,2)
    melted = df.reset_index().drop(columns="main_index").melt(id_vars=['lesion_index'], var_name='RF', value_name='vals')

    melted = melted[ melted["RF"].isin(["original_shape_Sphericity"])]
    melted['lesion_index'] = melted['lesion_index'].astype(int)
    melted['vals'] = melted['vals'].astype(float)
    ax = sns.violinplot(data=melted, x="RF", y='vals', hue='lesion_index', hue_order=hue_order, scale='width',cut=0, palette='rainbow_r')
    plt.legend(ncol=3)

    plt.subplot(1,3,3)
    melted = df.reset_index().drop(columns="main_index").melt(id_vars=['lesion_index'], var_name='RF', value_name='vals')

    melted = melted[ melted["RF"].isin(["original_shape_MeshVolume"])]
    melted['lesion_index'] = melted['lesion_index'].astype(int)
    melted['vals'] = melted['vals'].astype(float)
    ax = sns.violinplot(data=melted, x="RF", y='vals', hue='lesion_index', hue_order=hue_order, scale='width',cut=0, palette='rainbow_r')
    plt.legend(ncol=3)
    plt.ylim(0, 100000)
    plt.show()

def make_path_violin_plots(df, df_clinical, ylims=None):

#    df.columns = [col.replace('pixel_original_', '').replace('channel_1_', '').replace('scale_None_', '').replace('glcm_Autocorrelation', 'GLCM autocorrelation').replace('glcm_None', 'Pixel intensity').replace('_', ' ') for col in df.columns]
    
    df.columns = [col.replace('original_pixels', 'original_pixels_PD-L1 Pixel Intensity') for col in df.columns]
    df.columns = [col.replace('_', '__') for col in df.columns]
    df.columns = [col.replace('lognorm__fit__p0', r'lognorm $P_0$') for col in df.columns]
    df.columns = [col.split('__')[2] + ' ' + col.split('__')[5] for col in df.columns]

    plt.figure(figsize=(20,5))
    scaler = StandardScaler()
    df = pd.DataFrame(scaler.fit_transform(df), columns=df.columns, index=df.index)

    df_clinical['Outcome'] = df_clinical['label'].replace({1:'SD/PD', 0:'PR/CR'})

    melted = df.join(df_clinical['Outcome']).melt(id_vars=['Outcome'], var_name='PD-L1 Quantification Feature', value_name='Normalized Value [A.U.]')
    print (melted)
    melted.to_excel('./excel/3B.xlsx', sheet_name='3B')
    ax = sns.violinplot(data=melted, x="PD-L1 Quantification Feature", y='Normalized Value [A.U.]',  cut=0, hue='Outcome',  hue_order=['PR/CR', 'SD/PD'], split=False, palette=['#a6bddb', '#0570b0'], orient='v')
    if ylims:
        plt.ylim(ylims[0], ylims[1])

    # ax.set_xticks(list(ax.get_xticks()))

    plt.xticks(list(ax.get_xticks()), rotation=30, ha='right')

    pairs = [
        [(col, 'SD/PD'), (col, 'PR/CR')] for col in df.columns
    ]

    annotator = Annotator(ax, pairs, data=melted, x="PD-L1 Quantification Feature", y='Normalized Value [A.U.]', hue='Outcome')
    annotator.configure(test='t-test_ind', text_format='star')

    annotator.apply_test()

    print ([annotation.data.pvalue for annotation in annotator.annotations] [0])

    annotator.annotations = np.array(annotator.annotations)[ [annotation.data.pvalue < 0.05 for annotation in annotator.annotations]  ] # only show signficant ones!

#     annotator.annotate()
    # plt.xlim(-1.5, None)
    plt.ylim(-5, 5)

    # annotator.apply_and_annotate()

    plt.legend(frameon=False, loc='lower left')
    apply_style()



def make_mask_violin_plots(df, df_clinical, ylims=None):

    plt.figure(figsize=(20,5))

    df_clinical['Outcome'] = df_clinical['label'].replace({1:'SD/PD', 0:'PR/CR'})

    melted = df.join(df_clinical['Outcome']).melt(id_vars=['Outcome'], var_name='Data Availability', value_name='Normalized Value [A.U.]')
    ax = sns.violinplot(data=melted, x="Data Availability", y='Normalized Value [A.U.]',  cut=0, hue='Outcome',  hue_order=['PR/CR', 'SD/PD'], split=False, palette=['#a6bddb', '#0570b0'], orient='v')
    if ylims:
        plt.ylim(ylims[0], ylims[1])

    # ax.set_xticks(list(ax.get_xticks()))

    plt.xticks(list(ax.get_xticks()), rotation=30, ha='right')

    pairs = [
        [(col, 'SD/PD'), (col, 'PR/CR')] for col in df.columns
    ]

    annotator = Annotator(ax, pairs, data=melted, x="Data Availability", y='Normalized Value [A.U.]', hue='Outcome')
    annotator.configure(test='Mann-Whitney', text_format='star', comparisons_correction='Benjamini-Yekutieli')

    annotator.apply_test()

    annotator.annotations = np.array(annotator.annotations)[ [annotation.data.corrected_significance for annotation in annotator.annotations]  ] # only show signficant ones!

    # annotator.annotate()

    # annotator.apply_and_annotate()

    plt.legend(frameon=False, loc='lower right')
    apply_style()

def apply_style(ax=None):
    if ax is None:
        ax = plt.gca()
    ax.spines['right'].set_color(None)
    ax.spines['top'].set_color(None)
    ax.spines['bottom'].set_linewidth(2)
    ax.spines['left'].set_linewidth(2)

def make_general_violin_plot(df, df_clinical, ylims=None, units=None):
    df = df.drop(columns=df.columns[df.columns.str.contains("nobs|min")])

    df.columns = [col.replace('pixel_original_', '').replace('scale_None_', '').replace('glcm_Autocorrelation_', 'GLCM Autocorrelation').replace('glcm_None_', 'Pixel Intensity').replace('_', ' ') for col in df.columns]

    plt.figure(figsize=(12,8))

    # scaler = PowerTransformer()
    # df = pd.DataFrame(scaler.fit_transform(df), columns=df.columns, index=df.index)

    # df = df.fillna(df.median()).astype(float)
    df = df.astype(float)

    print (df)

    df_clinical['Outcome'] = df_clinical['label'].replace({1:'SD/PD', 0:'PR/CR'})

    for i_plot, col in enumerate(df.columns):
        plt.subplot(1,3,i_plot + 1)

        df_by_col = df[[col]].dropna()



        melted = df_by_col.join(df_clinical['Outcome']).melt(id_vars=['Outcome'], var_name='Feature', value_name=col)

        print (len(melted))

        print (melted)
        ax = sns.violinplot(data=melted, x="Feature", y=col, cut=0, hue='Outcome',  hue_order=['PR/CR', 'SD/PD'], split=False, palette=['#a6bddb', '#0570b0'], orient='v')
        ax.get_legend().remove()
        if ylims:
            plt.ylim(ylims[0], ylims[1])

        pairs = [
            [(col, 'SD/PD'), (col, 'PR/CR')] for col in df_by_col.columns
        ]
        plt.xlabel(None)
        if units: plt.ylabel(units[i_plot])
        if col == 'Num. Lesions': plt.ylim (ylims[0], 5)
        annotator = Annotator(ax, pairs, data=melted, x="Feature", y=col, hue='Outcome')
        annotator.configure(test='Mann-Whitney', text_format='star', show_test_name=False)
        annotator.apply_and_annotate()
        apply_style()

    


def get_training_data(modal_list, modal_dict, df_mask, df_outcomes):
#     get_training_data extracts the inputs, the mask and the labels of the eligible samples from several feature sources (modalities), for model training.

# Step by step:

# Build the selection expression:

# select_expr is a logical expression that combines the mask columns of the modalities in modal_list with OR (|).
# Example: if modal_list = ['A', 'B'], select_expr is df_mask['A'] | df_mask['B'].
# Indices of the eligible samples:

# px_subset is the index of the samples that have at least one modality of modal_list (according to the mask).
# Extract the feature data:

# modality_INPUT_subset: list of the feature DataFrames of each modality, restricted to the samples in px_subset.
# modality_MASK_subset: mask DataFrame for the selected samples and modalities.
# outcomes_subset: outcome labels of the selected samples.
# Returns:

# Three objects: the list of input features, the mask and the labels of the eligible samples.
# Purpose:
# Gathers data from several feature sources, keeping only samples with valid data, to prepare model training or evaluation.
    
    # Check that all modalities are in modal_dict and df_mask
    missing_in_dict = [m for m in modal_list if m not in modal_dict]
    if missing_in_dict:
        raise KeyError(f"These modalities are not in modality_dict: {missing_in_dict}")
    
    missing_in_mask = [m for m in modal_list if m not in df_mask.columns]
    if missing_in_mask:
        raise KeyError(f"These modalities are not in df_mask: {missing_in_mask}. "
                      f"Make sure prepare_rad_modality_by_size or prepare_other_modalities was called first.")
    
    select_expr = ' | '.join([f"df_mask['{modality}']" for modality in modal_list])
    px_subset = eval(f"df_mask[({select_expr})].index")

    modality_INPUT_subset = [modal_dict[modality] for modality in modal_list]
    modality_MASK_subset  = df_mask.loc[px_subset, modal_list]
    outcomes_subset       = df_outcomes.loc[px_subset]

    return modality_INPUT_subset, modality_MASK_subset, outcomes_subset



def generate_alpine_plot(df, df_mask, x_axis="attn_gen_driver_mutations", aucs_to_show=None, label_mapping=None):
    if label_mapping is None: label_mapping = {}

    risk_cols = list(df.columns[df.columns.str.contains('risk')])
    print (risk_cols)

    aucs_to_show = copy.copy(aucs_to_show)

    if not aucs_to_show: aucs_to_show = risk_cols

    aucs_to_show.append('overall_score')

    x    = []
    N    = []
    ys   = {fx:[] for fx in risk_cols}
    yerr = {fx:[] for fx in risk_cols}

    ys['overall_score'] = []
    yerr['overall_score'] = []

    # for attn_cutoff in range(10):
    bbins = 9
    for qtile, attn_cutoff in enumerate(pd.qcut(df[df[x_axis]> 0][x_axis], bbins, retbins=True)[1]):
        if qtile==0: continue
    # for attn_cutoff in np.linspace(df[df[ATTN_SCORE]> 0][ATTN_SCORE].min(), df[ATTN_SCORE].max(), 10):
        
        df_below_cut = df[  (df[x_axis] <= attn_cutoff) ]

    #     print (classification_report(df_cut['label'], df_cut[col] > 0))
        if not (len(np.unique(df_below_cut['label']).astype(int)) == 2 and len(df_below_cut)>=10): continue

        # print (attn_cutoff, "N=", len(df_below_cut))
        print (qtile)
        x.append((100 / (bbins + 1)) * (qtile+1))
        N.append(len(df_below_cut))
        
        auc, ci = auc_roc_ci(df_below_cut['label'], df_below_cut['score'], 0.95)
        print (qtile, 'overall_score', auc, ci)

        if not ci[0] < 1.0 or not ci[1] < 1.0: 
            ci[0] = 0.0
            ci[1] = 0.0

        ys["overall_score"].append(auc)
        if auc == 0.5:
            yerr['overall_score'].append(0.)
        else:
            yerr['overall_score'].append((ci[1] - ci[0]) / 2.0)

        for fx in df.columns[df.columns.str.contains('risk')]:
            
            idx_modality = df_mask[df_mask[fx.replace('risk_', '')]].index.intersection(df_below_cut.index)
            
    #         print (idx_modality)
    #         auc, ci = auc_roc_ci(df_above_cut['label'], df_above_cut[fx], 0.95)
    #         print ("Post-fit Above [{0}] AUC = {1:.3f} +/- {2:.3f} 95% CL".format(fx, auc, (ci[1] - ci[0]) / 2.0) )
            try:
                auc, ci = auc_roc_ci(df_below_cut.loc[idx_modality, 'label'], df_below_cut.loc[idx_modality, fx], 0.95)
                print (qtile, fx, auc, ci)
    #             print ("Post-fit Below [{0}] AUC = {1:.3f} +/- {2:.3f} 95% CL N={3}".format(fx, auc, (ci[1] - ci[0]) / 2.0, len(df_below_cut.loc[idx_modality])))
            except:
                auc, ci = 0.5, (0.0, 0.0)
                
            if not ci[0] < 1.0 or not ci[1] < 1.0: 
                ci[0] = 0.0
                ci[1] = 0.0
        
            ys[fx].append(auc)
            if auc == 0.5:
                yerr[fx].append(0.0)
            else:
                yerr[fx].append((ci[1] - ci[0]) / 2.0)
            
    plt.figure(figsize=(8,8))
    # for key in ys.keys(): plt.errorbar(x, ys[key], yerr=yerr[fx], label=str(key), capsize=10)
    print (ys.keys())

    for i, key in enumerate(aucs_to_show): 
        # 300 represents number of points to make between T.min and T.max
        T = np.array(x)
        
        xnew = np.linspace(T.min(), T.max(), 100) 

        spl = make_interp_spline(x, ys[key], k=3)  # type: BSpline
        ynew = spl(xnew)
        
        up    = make_interp_spline(x, np.array(ys[key]) + np.array(yerr[key]), k=3)(xnew)
        down =  make_interp_spline(x, np.array(ys[key]) - np.array(yerr[key]), k=3)(xnew)

        if "risk" in key:
            c = sns.color_palette("Set2", len(aucs_to_show))[i]
        else:
            c = 'k'

        print (key, x, ys[key], yerr[key])
        # plt.plot(xnew, ynew,label=str(key), c=c)
        # plt.fill_between(xnew, up, down, color=c, alpha=0.05)
        # plt.plot(xnew, up , c=c, linestyle='--',  linewidth=1, alpha=0.2)
        # plt.plot(xnew, down , c=c, linestyle='--',  linewidth=1, alpha=0.2)

        plt.errorbar(x, ys[key], yerr=yerr[key], c=c, linestyle='--', marker='o', ms=10, capsize=3, label=label_mapping.get(str(key), str(key)))

    plt.xlabel(label_mapping.get(x_axis, x_axis) + " [Percentile]")
    plt.ylabel("Modality specific AUC of Post-fit risk scores")
    plt.xlim(-1, 101)
    # plt.ylim(0.0, 1.0)
    plt.legend(loc='lower right', frameon=False)
    apply_style()
    # plt.figure(figsize=(8,2))
    # plt.ylim(0,275)
    # plt.plot(x, N, label="Number of Patients", c='k')
    # plt.ylabel("Number of Patients in cut")
    # plt.xlabel("Cutoff")

    cph = CoxPHFitter()
    cph.fit(df, duration_col='pfs', event_col='pfs_censor')
    cph.print_summary()




def generate_alpine_plot_V2(df, df_outcomes, x_axes="attn_gen_driver_mutations", stat='auc', label_mapping=None, panel=None):
    
    if label_mapping is None: label_mapping = {}

    df_timelines = df_outcomes[['pfs', 'pfs_censor']]

    risk_cols = list(df.columns[df.columns.str.contains('risk')])
    attn_cols = list(df.columns[df.columns.str.contains('attn')])

    plt.figure(figsize=(8,8))

    df_origional = df.copy(deep=True)

    print (attn_cols)

    if stat=="hr": ylabel = "Hazard Ratio after Reweighting"
    if stat=="auc": ylabel = "AUC after Reweighting"
    if stat=="kmf": ylabel = "PFS ratio (Q1 vs. Q4) after Reweighting"

    out = {}
    
    for i, x_axis in enumerate(x_axes):
        recombs = []

        c = sns.color_palette("Set2", len(x_axes))[i]

        x = []
        ys = []
        yerr = []
        og_ys = []
        og_yerr = []

        for exp_factor in np.linspace(-2.5, 2.5, 15):

            factor = pow(10, exp_factor)

            df = df_origional.copy(deep=True)
            # df[x_axis] += factor
            df[x_axis] *= factor

            for attn_col in attn_cols:
                df[attn_col] = df[attn_col].div(df[attn_cols].sum(axis=1))

            df_recomb = (
                (df[attn_cols].rename(columns={attn_col: attn_col.replace('attn_', '') for attn_col in attn_cols})) 
            *  (df[risk_cols].rename(columns={risk_col: risk_col.replace('risk_', '') for risk_col in risk_cols})))\
                .sum(axis=1).rename('recomb_score')
            recombs.append(df_recomb)

            df_tmp = df_origional.join(df_recomb)

            if stat=="auc":
                auc, ci = auc_roc_ci(df_tmp['label'], df_tmp['score'], 0.68)
                og_ys.append(auc)
                og_yerr.append((ci[1] - ci[0]) / 2.0)

                auc, ci = auc_roc_ci(df_tmp['label'], df_tmp['recomb_score'], 0.68)

                ys.append(auc)
                yerr.append((ci[1] - ci[0]) / 2.0)
            if stat=="hr":
                cph = CoxPHFitter()

                df_recomb_std = (df_recomb- df_recomb.min()) / (df_recomb.max() - df_recomb.min())
                cph.fit(df_timelines.join(df_recomb_std), duration_col='pfs', event_col='pfs_censor')

                ys.append(cph.hazard_ratios_['recomb_score'])
                yerr.append(cph.standard_errors_['recomb_score'])

            if stat=="kmf":
                time = 4
                df_event_data = df_timelines.join(df_recomb)

                q1 = pd.qcut(df_event_data['recomb_score'], 4, labels=False) == 0
                q2 = pd.qcut(df_event_data['recomb_score'], 4, labels=False) == 1
                q3 = pd.qcut(df_event_data['recomb_score'], 4, labels=False) == 2
                q4 = pd.qcut(df_event_data['recomb_score'], 4, labels=False) == 3

                df_pred_low  = df_event_data['recomb_score'].le(0)
                df_pred_high = df_event_data['recomb_score'].ge(0)

                df_q1 = q1
                df_q2 = q4

                kmf_q1 = KaplanMeierFitter()
                kmf_q1.fit(df_event_data.loc[df_q1, 'pfs'],  event_observed=df_event_data.loc[df_q1]['pfs_censor'], label="Q1")

                kmf_q2 = KaplanMeierFitter()
                kmf_q2.fit(df_event_data.loc[df_q2, 'pfs'],  event_observed=df_event_data.loc[df_q2]['pfs_censor'], label="Q2")

                surv_func_low  = kmf_q1.survival_function_at_times(time)[time]
                surv_func_high = kmf_q2.survival_function_at_times(time)[time]
                survival_ratio = surv_func_low / surv_func_high # Low risk divided by high risk, 2 means 2x more events in risk group than in non-risk group
                survival_ratio_err = np.sqrt ( (1-surv_func_low)/len(df_q1) + (1-surv_func_high)/len(df_q2)  ) * 2 # (~ 2x possion counting stat)

                # print (kmf_q1.confidence_interval_survival_function_)

                # print (kmf_q1.survival_function_at_times(time)[time], kmf_q2.survival_function_at_times(time)[time])

                ys.append(survival_ratio)
                yerr.append(survival_ratio_err)



            x.append(exp_factor)

        # print (label_mapping.get(str(x_axis), {'label':str(x_axis)})['label'], list(zip(x, ys, yerr)))

        label = label_mapping.get(str(x_axis), {'label':str(x_axis)})['label']

        out[label + ' Attention Multiplier'] = x
        out[label + ' ' + ylabel] = ys
        out[label + ' ' + ylabel + '_err'] = yerr
        

        plt.errorbar(x, ys, yerr=yerr, linestyle='--', c=label_mapping.get(str(x_axis), {'color':None})['color'], marker='o', ms=10, capsize=3, label=label_mapping.get(str(x_axis), {'label':str(x_axis)})['label'])
    plt.xlabel("Attention Multiplier (log10)")
    plt.ylabel(ylabel)
    
    if stat=='auc':
        plt.ylim(0.5, None)
    else:
        plt.ylim(0.0, None)

    if panel is not None:
        pd.DataFrame(out).to_excel(f'./excel/{panel}.xlsx', sheet_name=panel)

    plt.legend(loc='center left',bbox_to_anchor=(1.0, 0.5), ncol=1, frameon=False)
    apply_style()
    df = pd.concat(recombs, axis=1)



def generate_cox_plot(dfs, df_outcomes, label_map=None, xlim=None):

    df = pd.concat(dfs, axis=1)
    scaler = MinMaxScaler()
#    scaler = StandardScaler()

    plt.figure(figsize=(9, 3.5 * len(df.columns)/6.0))

    df = pd.DataFrame(scaler.fit_transform(df), index=df.index, columns=df.columns)
    df = pd.concat([df, df_outcomes[['pfs', 'pfs_censor']]], axis=1)

    df = df.fillna(df.median(axis=0, skipna=True))
    df = df.rename(columns=label_map)
    cph = CoxPHFitter()
    cph.fit(df, duration_col='pfs', event_col='pfs_censor')
    cph.print_summary()

    for col in df.columns:
        auc, ci = auc_roc_ci((df_outcomes.loc[df.index, 'label']), df[col], 0.95)
        print ("AUC {1:.3f} +/- {2:.3f} 95% CL: [{0:20}] ".format(col, auc, (ci[1] - ci[0]) / 2.0) )
    cph.plot(hazard_ratios=False, marker='s', ms=8,  alpha=1.0, fillstyle='full', markerfacecolor='k')
    plt.gca().yaxis.grid(True)

    if xlim:
        plt.xlim(*xlim)
    apply_style()

from collections import defaultdict
def get_best_glcm(dfs, df_outcomes):

    cols = dfs.columns
    aucs = []
    errs = []

    best_sigma = defaultdict(float)
    best_fx = {}
    for col in cols:
        base_name = ''.join(col.split('_')[:3])
        auc, ci = auc_roc_ci((df_outcomes.loc[dfs.index, 'label']), dfs[col], 0.68)
        auc_sigma = np.abs(auc-0.5) / ((ci[1] - ci[0]) / 2.0)
        # print ("AUC sigmas", auc_sigma)

        if auc_sigma > best_sigma[base_name]:
            best_sigma[base_name] = auc_sigma
            best_fx[base_name] = col

        aucs.append( np.abs(auc -0.5) + 0.5)
        errs.append ((ci[1]-ci[0])/ 2.0)

    return [fx for fx in best_fx.values()]



def generate_cox_plot_V2(dfs, df_outcomes, label_map=None, xlim=None, panel=None):
    df = pd.concat(dfs, axis=1)
    scaler = MinMaxScaler()
#    scaler = StandardScaler()

    df = pd.DataFrame(scaler.fit_transform(df), index=df.index, columns=df.columns)

    df = pd.concat([df, df_outcomes[['pfs', 'pfs_censor']]], axis=1)

    df = df.fillna(df.median(axis=0, skipna=True))
    df = df.rename(columns=label_map)
    cph = CoxPHFitter()
    cph.fit(df, duration_col='pfs', event_col='pfs_censor')

    df_summary = cph.summary

    df_hrs = cph.hazard_ratios_.sort_values(ascending=True)

    size = len(df_hrs.index)
    cols = df_hrs.index

    fig, axs = plt.subplots(1, 3, figsize=(15, 6), sharey=True, gridspec_kw={'width_ratios': [3, 0.75, 1]})
    fig.subplots_adjust(wspace=0)

    aucs = []
    errs = []
    for col in cols:
        auc, ci = auc_roc_ci((df_outcomes.loc[df.index, 'label']), df[col], 0.95)
        print ("AUC {1:.3f} +/- {2:.3f} 95% CL: [{0:20}] ".format(col, auc, (ci[1] - ci[0]) / 2.0) )
        aucs.append( np.abs(auc -0.5) + 0.5)
        errs.append ((ci[1]-ci[0])/ 2.0)
        df_summary.loc[col, 'auc'] = np.abs(auc -0.5) + 0.5
        df_summary.loc[col, 'auc_lower_95CI'] = np.abs(auc -0.5) + 0.5 - (ci[1]-ci[0])/ 2.0
        df_summary.loc[col, 'auc_upper_95CI'] = np.abs(auc -0.5) + 0.5 + (ci[1]-ci[0])/ 2.0
    cph.plot(ax=axs[0], hazard_ratios=False, marker='s', ms=8,  alpha=1.0, fillstyle='full', markerfacecolor='k')
    axs[0].yaxis.grid(True)
    apply_style(axs[0])

    if panel is not None:
        print (panel)
        df_summary.to_excel(f'./excel/{panel}.xlsx', sheet_name=panel)

    axs[1].barh(cols.values, [0 for col in cols])
    axs[1].set_xlim(0, 1)

    for i_col, i in enumerate(axs[1].patches):

        if df_summary.loc[cols[i_col], 'p'] < 0.01:
            pval_text = rf"$p = ${df_summary.loc[cols[i_col], 'p']:.2e}"
        else:
            pval_text = rf"$p = ${df_summary.loc[cols[i_col], 'p']:.2f}"

        axs[1].text(i.get_x() + 0.1, i.get_y() + 0.5 * i.get_height(),
                pval_text,
                fontsize = 18, fontweight ='bold', va='center',
                color ='black')    

    axs[2].barh(cols.values, aucs,  xerr=errs, capsize=4, color='grey')
    axs[2].set_xlabel("AUC")
    axs[2].yaxis.grid(True)
    axs[2].set_xlim(0.5, 0.9)

    apply_style(axs[2])
    # apply_style(axs[2])
    axs[1].axis('off')

def make_ihc_vs_pdl1_plot(df_pdl1, df, fx_name, colors_list, ylabel=None):
    plt.figure(figsize=(8,8))
    # colors_list = ['#2D719F', '#FFD166',  '#EE2F5C']
    # colors_list = ['#F7EC59', '#92DCE5',  '#F9564F']

    df_pdl1 = df_pdl1.dropna().astype(float)
    df_pdl1['TPS Category'] = 'Zero'
    df_pdl1.loc[df_pdl1['Sauter PD-L1 Score'].ge(1),  'TPS Category']   = 'Low\n\u2265 1%, <25%'
    df_pdl1.loc[df_pdl1['Sauter PD-L1 Score'].ge(25), 'TPS Category']   = 'Moderate\n≥ 25%, < 75%'
    df_pdl1.loc[df_pdl1['Sauter PD-L1 Score'].ge(75), 'TPS Category']   = 'High\n≥ 75%'

    df = df_pdl1.drop('Sauter PD-L1 Score', axis=1).join(df)

    print (df_pdl1)

    order = ['Zero', 'Low\n\u2265 1%, <25%', 'Moderate\n≥ 25%, < 75%', 'High\n≥ 75%']
    order = order[1:4] # Exclude zero

    print (order)

    ax = sns.violinplot(data=df, x='TPS Category', y=fx_name, order=order, cut=0, palette=colors_list)
    sns.swarmplot(data=df, x='TPS Category', y=fx_name, order=order, color='k')

    pairs = []
    for i, col_i in enumerate(order):
        for j, col_j in enumerate(order):
            if col_i!=col_j and i < j:
                pairs.append((col_i, col_j))

    annotator = Annotator(ax, pairs, data=df, x='TPS Category', y=fx_name, order=order)
    annotator.configure(test='Mann-Whitney', text_format='star')
    annotator.apply_and_annotate()

    if ylabel:
        plt.ylabel(ylabel)

    apply_style()

    return df



def make_ihc_vs_pdl1_plot_V2(df_pdl1, df, fx_names, fx_labels, colors_list, ylabel=None):
    plt.figure(figsize=(8,8))
    # colors_list = ['#2D719F', '#FFD166',  '#EE2F5C']
    # colors_list = ['#F7EC59', '#92DCE5',  '#F9564F']

    df_pdl1 = df_pdl1.dropna().astype(float)
    df_pdl1['TPS Category'] = 'Zero'
    df_pdl1.loc[df_pdl1['Sauter PD-L1 Score'].ge(1),  'TPS Category']   = 'Low\n[1%, 25%]'
    df_pdl1.loc[df_pdl1['Sauter PD-L1 Score'].ge(25), 'TPS Category']   = 'Moderate\n[25%, 75%]'
    df_pdl1.loc[df_pdl1['Sauter PD-L1 Score'].ge(75), 'TPS Category']   = 'High\n[75%, 100%]'

    df = df_pdl1.drop('Sauter PD-L1 Score', axis=1).join(df)

    order = ['Zero', 'Low\n[1%, 25%]', 'Moderate\n[25%, 75%]', 'High\n[75%, 100%]']
    order = order[1:4] # Exclude zero


    df[fx_names] = (df[fx_names] - df[fx_names].mean()) / (df[fx_names].std() )

    df= df.rename(columns={col:lab for col, lab in zip(fx_names, fx_labels)})

    df = df.melt(id_vars=['TPS Category'], value_vars=fx_labels, value_name='value')


    print (df)
    df.to_excel('./excel/3D.xlsx', sheet_name='3D')
    ax = sns.violinplot(data=df, x='TPS Category', y='value', hue='variable', order=order, cut=0, palette=colors_list, scale='count')
    # sns.swarmplot(data=df, x='TPS Category', y='value', hue='variable', order=order, color='k')

    pairs = []
    for fx in fx_labels:
        for i, col_i in enumerate(order):
            for j, col_j in enumerate(order):
                if col_i!=col_j and i < j:
                    pairs.append( ( ( col_i, fx), (col_j, fx) ) )

    # annotator = Annotator(ax, pairs, data=df, x='TPS Category', y='value',hue='variable',  order=order)
    # annotator.configure(test='t-test_ind', text_format='star')
    # annotator.apply_and_annotate()
    plt.legend(frameon=False, loc='upper right')
    if ylabel:
        plt.ylabel(ylabel)

    # plt.ylim(0, 1.5)
    apply_style()

    return df

def make_bar_plot(df, idx_col, val_col, color):

    # sns.set(font_scale = 3)

    plt.figure(figsize=(8,8))

    df = df.dropna(subset=[val_col])

    df[val_col] = df[val_col].astype(float)
    df = df.sort_values(val_col, ascending = False).reset_index()


    bp = sns.barplot(x = idx_col, y = val_col, data = df, label = 'Total', color = color, edgecolor = None, linewidth=0)
    bp.set(xticklabels=[])

    # sns.set(font_scale = 1)


    plt.xlabel("Ordered Patients")

def make_dist_plot(df, val_col, color):

    # sns.set(font_scale = 1)

    plt.figure()

    df = df.dropna(subset=[val_col])

    bp = sns.displot(x = val_col, data = df, color = color, edgecolor = None, linewidth=0)

    # sns.set(font_scale = 1)

def get_inter_intra_var(df, df_outcome):
    df_rand = df[df.index.isin(['pertubation-radiomics'], level='job_tag')]
    df_filt = df[df.index.isin(['filtered-radiomics'], level='job_tag')]

    # outlier_counts,  sel_fx_outlier = select_outlier_stable_features(df, cutoff=6)
    # variance_scores, sel_fx_robust  = select_by_interlesion_variance(df, cutoff=0.15)
    # fx_to_use = sorted(set(sel_fx_outlier).intersection(set(sel_fx_robust)))

    fx_to_use, df_coef = select_radiomics_features_elastic(df.reset_index().set_index('main_index'), df_outcome, robustness_cutoff=0.15, outlier_cutoff=6, l1_strength=0.1) 
    print (len(fx_to_use))

    df_rand_ALL = df_rand[df_rand.index.isin(['PC', 'PL', 'LN'], level='site')]
    df_filt_ALL = df_filt[df_filt.index.isin(['PC', 'PL', 'LN'], level='site')]

    df_rand_ALL['global_lesion_id'] = df_rand_ALL.index.get_level_values(0) + '-' + df_rand_ALL['lesion_index'].astype(str)
    df_filt_ALL['global_lesion_id'] = df_filt_ALL.index.get_level_values(0) + '-' + df_filt_ALL['lesion_index'].astype(str)

#     if lesion_ids is None:
#         lesion_ids = np.random.default_rng(4).choice(df_rand_ALL.set_index('global_lesion_id').index.unique(), size=20, replace=False)
    df_filt_ALL = df_filt_ALL.set_index('global_lesion_id')[fx_to_use]

    scaler = PowerTransformer()
    pca = PCA(n_components=2, whiten=True)
    df_rand_sub = pd.DataFrame(pca.fit_transform(scaler.fit_transform(df_filt_ALL)), columns=[f'pc{i}' for i in range(2)], index=df_filt_ALL.index)

#     transform = rf_pca(
#         df_filt_ALL.reset_index().set_index(['main_index', 'global_lesion_id'])[fx_to_use],
#         hue_series=df_filt_ALL['global_lesion_id'],
#         plot=False,
#     )

#     scaler, pca = transform
#     df_rand_sub = pd.DataFrame(pca.transform(scaler.transform(df_rand_ALL[fx_to_use])), columns=[f'pc{i}' for i in range(2)], index=df_rand_ALL.index).reset_index()
#     df_filt_sub = pd.DataFrame(pca.transform(scaler.transform(df_filt_ALL[fx_to_use])), columns=[f'pc{i}' for i in range(2)], index=df_filt_ALL.index)

#     modality_site = df_rand_sub \
#         .set_index(['main_index', "lesion_index"])\
#         .groupby(level=[0]).agg(np.mean) \
#         .join(modality_mask[name], how='right').drop(columns=name)
#     df_rand_sub = df_rand_sub.set_index('main_index')
#     interlesion_variance = df_rand_sub.groupby(level=[0,1]).agg(np.std).mean() / df.groupby(level=[0,1]).agg(np.mean).std()
#     return df_rand_sub
#     return df_rand_sub, df_filt_sub


def plot_coefs(df, try_nice_columns=False, panel=None):
    """
    "Being selected is defined as meeting the following criteria: 
        (1) if applicable, the feature was selected as part of the radiomics filtering process
        (2) the magnitutde of the coefficent is at least 1 standard deviation from zero
        (3) the magntitude of the coefficent is greater than 0.01
    Only coefficients selected more than once are shown
    """
    df = df.loc['coef']

    if try_nice_columns: 
        df.columns = [col.replace('original_pixels', 'original_pixels_PD-L1 Pixel Intensity') for col in df.columns]
        df.columns = [col.replace('_', '__') for col in df.columns]
        df.columns = [col.replace('lognorm__fit__p0', r'lognorm $P_0$') for col in df.columns]
        df.columns = [col.split('__')[2] + ' ' + col.split('__')[5] for col in df.columns]

    
    df[df.isna()] = np.nan # (1)
    df[(df.abs() / df.std() < 1) ] = np.nan # (2)
    df[df.abs() < 0.01] = np.nan # (3)

    s_counts = ((~df.isna()).sum()).rename('counts')
    s_counts = s_counts[s_counts > 1]
    df.loc[:, s_counts.index]

    s_mag = (df.mean().abs()).rename('mag')

    sort_index = pd.concat([s_counts, s_mag], axis=1).sort_values(by=['counts', 'mag'], ascending=False).index

    sort_index = sort_index.intersection(s_counts.index)

    if panel is not None:
        pd.concat ([df.loc[:, sort_index], pd.DataFrame(s_counts).T]).to_excel(f'./excel/{panel}.xlsx', sheet_name=panel)

    if len(sort_index) > 100:
        sort_index = sort_index[:100]

    df = df.loc[:, sort_index]
    s_counts = s_counts[sort_index]

    size = len(df.columns)
    print (size)

    fig, axs = plt.subplots(1, 2, figsize=(20, size / 2.5), sharey=True, gridspec_kw={'width_ratios': [3, 1]})
    fig.subplots_adjust(wspace=0)
    
    sns.boxplot(data=df, orient="h", palette="Set2", ax=axs[0], linewidth=2.0, boxprops={'facecolor':'none'})
    axs[0].plot([0, 0], [-1, size], color='r', linestyle='--')
    axs[0].set_xlabel("LR Coefficient Values")
    axs[0].grid()

    sns.barplot(x=s_counts.values, y=s_counts.index, ax=axs[1], palette='husl')
    axs[1].set_xlabel("Num. Times Selected")
    axs[1].grid()


    
    
def save_table_1A(df_clinical):
    pass  # superseded by definition below

def save_table_1A(df_clinical):
    try:
        df_genomic = pd.read_csv("./omnibus/genomic_inventory_v1_FINAL.csv")
        df_genomic['main_index'] = df_genomic['Patient ID']
        df_genomic = df_genomic.set_index('main_index')
        df_genomic = df_genomic.drop(columns=['Study ID','Sample ID', 'Patient ID'])
        df_comb = df_clinical[['label', 'age', 'pack_years', 'n_lesions', 'js_pdl1_score']].join(df_genomic)
    except FileNotFoundError:
        print("[save_table_1A] genomic_inventory_v1_FINAL.csv not found, skipping genomic join")
        df_comb = df_clinical[['label', 'age', 'pack_years', 'n_lesions', 'js_pdl1_score']].copy()

    df_comb = df_comb.rename(columns={'label':'Response', 'age':'Age', 'pack_years':'Pack Years', 'n_lesions':'Num. Lesions', 'js_pdl1_score':'PD-L1 Score'})
    df_comb['Response'] = df_comb['Response'].replace({1:'SD/PD', 0:'PR/CR'})

    os.makedirs('./excel', exist_ok=True)
    df_comb.to_excel('./excel/1A.xlsx', sheet_name='1A')

    return df_comb

def save_table_1B(df_clinical):
    df_comb = df_clinical[['histo']].rename(columns={'histo':'Histology'})
    df_comb.to_excel('./excel/1B.xlsx', sheet_name='1B')


def save_table_1D(df_clinical, df_genomic):
    df_comb = df_clinical[['label','n_lesions', 'js_pdl1_score']].join(df_genomic[['TMB']]).rename(columns={'label':'Response', 'n_lesions':'Num. Lesions', 'js_pdl1_score':'TPS'})
    df_comb['Response'] = df_comb['Response'].replace({1:'SD/PD', 0:'PR/CR'})

    df_comb.to_excel('./excel/1D.xlsx', sheet_name='1D')


# ─────────────────────────────────────────────────────────────
# Survival Analysis — C-index functions
# ─────────────────────────────────────────────────────────────

def compute_cindex(summary_df, df_clinical, col='score'):
    # Harrell's C-index over all patients (pooled across folds).
    # high score = high risk = short PFS -> negate before passing it to concordance_index.
    # pfs_censor=1 means the event occurred (progression/death), 0 means censored.
    df = summary_df[[col]].join(df_clinical[['pfs', 'pfs_censor']], how='inner').dropna()
    return concordance_index(
        event_times=df['pfs'],
        predicted_scores=-df[col],
        event_observed=df['pfs_censor']
    )


def compute_cindex_bootstrap(summary_df, df_clinical, n_boot=1000, col='score', seed=42):
    # Bootstrap 95% CI for the C-index by resampling patients with replacement.
    # Percentile method (2.5 / 97.5), no normality assumption.
    # try/except skips resamples that are fully tied (very rare, they make lifelines fail).
    # Returns: (point_estimate, ci_lower, ci_upper)
    rng = np.random.default_rng(seed)
    df = summary_df[[col]].join(df_clinical[['pfs', 'pfs_censor']], how='inner').dropna()
    n = len(df)

    boot_vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        sample = df.iloc[idx]
        try:
            ci = concordance_index(sample['pfs'], -sample[col], sample['pfs_censor'])
            boot_vals.append(ci)
        except Exception:
            pass

    point = compute_cindex(summary_df, df_clinical, col)
    lower = np.percentile(boot_vals, 2.5)
    upper = np.percentile(boot_vals, 97.5)
    return point, lower, upper


def compare_cindex_bootstrap(df_a, df_b, df_clinical, n_boot=1000, seed=42):
    # Bootstrap p-value for ΔC = C(model_b) - C(model_a).
    # Null hypothesis: ΔC = 0 (the two models are equivalent).
    # p-value = fraction of bootstrap resamples with |ΔC_boot| >= |ΔC_obs| (two-sided).
    # Both summary_df must have a 'score' column; they are joined on the patient index before resampling
    # so that every resample compares the same set of patients.
    # Returns: (obs_delta, p_value, list_of_boot_deltas)
    rng = np.random.default_rng(seed)
    df_combined = (
        df_a[['score']].rename(columns={'score': 'score_a'})
        .join(df_b[['score']].rename(columns={'score': 'score_b'}))
        .join(df_clinical[['pfs', 'pfs_censor']])
        .dropna()
    )
    n = len(df_combined)

    obs_delta = (
        concordance_index(df_combined['pfs'], -df_combined['score_b'], df_combined['pfs_censor']) -
        concordance_index(df_combined['pfs'], -df_combined['score_a'], df_combined['pfs_censor'])
    )

    boot_deltas = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        s = df_combined.iloc[idx]
        try:
            d = (
                concordance_index(s['pfs'], -s['score_b'], s['pfs_censor']) -
                concordance_index(s['pfs'], -s['score_a'], s['pfs_censor'])
            )
            boot_deltas.append(d)
        except Exception:
            pass

    p_val = np.mean(np.abs(boot_deltas) >= np.abs(obs_delta))
    return obs_delta, p_val, boot_deltas


def compute_cindex_per_fold(summary_df, df_clinical, col='score'):
    # C-index of each fold of the 10-fold CV.
    # Requires a 'fold' column in summary_df (created automatically by train()).
    # Allows a paired statistical test (each fold = 1 paired observation).
    # 95% CI from a t-distribution approximation over the 10 fold values.
    # Returns: dict with 'per_fold' (list of 10 values), 'mean', 'std', 'ci_95' (tuple).
    df = summary_df[[col, 'fold']].join(df_clinical[['pfs', 'pfs_censor']], how='inner').dropna()

    ci_per_fold = []
    for fold_id in sorted(df['fold'].unique()):
        fold_df = df[df['fold'] == fold_id]
        ci = concordance_index(fold_df['pfs'], -fold_df[col], fold_df['pfs_censor'])
        ci_per_fold.append(ci)

    mean_ci = np.mean(ci_per_fold)
    std_ci = np.std(ci_per_fold)
    n = len(ci_per_fold)
    return {
        'per_fold': ci_per_fold,
        'mean': mean_ci,
        'std': std_ci,
        'ci_95': (
            mean_ci - 1.96 * std_ci / np.sqrt(n),
            mean_ci + 1.96 * std_ci / np.sqrt(n)
        )
    }


def paired_cindex_test(summary_df_a, summary_df_b, df_clinical):
    # Wilcoxon signed-rank test comparing the per-fold C-index of 2 models.
    # Paired design: fold i of model A vs fold i of model B -> removes the fold-level variance.
    # Wilcoxon rather than a t-test because n=10 folds is too small to assume normality.
    # Returns: (statistic, p_value, ci_a_per_fold, ci_b_per_fold)
    from scipy.stats import wilcoxon
    ci_a = compute_cindex_per_fold(summary_df_a, df_clinical)['per_fold']
    ci_b = compute_cindex_per_fold(summary_df_b, df_clinical)['per_fold']
    stat, p = wilcoxon(ci_a, ci_b, alternative='two-sided')
    return stat, p, ci_a, ci_b


# ── Prompt 2: Time-Dependent AUC + Multivariate Cox ──────────────────────────

def compute_tdauc(summary_df, df_clinical, times=[6, 12, 18], col='score'):
    # Time-dependent AUC (cumulative/dynamic) at given time points.
    # Uses sksurv.metrics.cumulative_dynamic_auc (scikit-survival).
    # times: list of months, default [6, 12, 18].
    # Returns: dict {t: auc_t, ..., 'mean_auc': mean_auc}
    from sksurv.metrics import cumulative_dynamic_auc
    from sksurv.util import Surv

    df = summary_df[[col]].join(df_clinical[['pfs', 'pfs_censor']], how='inner').dropna()

    y = Surv.from_arrays(event=df['pfs_censor'].astype(bool), time=df['pfs'])
    risk_scores = df[col].values

    # Keep only time points inside the valid range of the data
    t_min = df['pfs'].min()
    t_max = df['pfs'].max() * 0.98
    valid_times = [t for t in times if t_min < t < t_max]
    if not valid_times:
        raise ValueError(f"No time point in the range ({t_min:.1f}, {t_max:.1f}). "
                         f"Requested time points: {times}")

    auc_vals, mean_auc = cumulative_dynamic_auc(y, y, risk_scores, valid_times)

    result = {t: float(auc) for t, auc in zip(valid_times, auc_vals)}
    result['mean_auc'] = float(mean_auc)
    return result


def generate_tdauc_comparison_plot(results_dict, times=[6, 12, 18], panel=None):
    # Line plot: x = time point (months), y = AUC(t), one line per model.
    # results_dict: {'model_name': tdauc_result_dict, ...}
    # Plot only the time points present in each model's data.
    fig, ax = plt.subplots(figsize=(8, 5))
    for model_name, result in results_dict.items():
        plot_times = [t for t in times if t in result]
        ys = [result[t] for t in plot_times]
        if plot_times:
            ax.plot(plot_times, ys, marker='o', label=model_name)

    ax.axhline(0.5, color='gray', linestyle='--', linewidth=0.8, label='Random (AUC=0.5)')
    ax.set_xlabel('Time (months)')
    ax.set_ylabel('Time-Dependent AUC')
    ax.set_xticks(times)
    ax.legend(fontsize=8, bbox_to_anchor=(1.01, 1), loc='upper left')
    ax.set_ylim(0.4, 1.0)
    if panel:
        ax.set_title(panel)
    plt.tight_layout()
    return ax


def compute_multivariate_cox(summary_df, df_clinical,
                              covariates=['age', 'ecog', 'albumin', 'dnlr', 'liver_mets'],
                              col='score'):
    # Multivariate Cox PH: model score + clinical covariates → PFS.
    # The score is scaled to [0,1] before fitting so the HR is comparable between models.
    # penalizer=0.1 to avoid overfitting when the covariates are collinear.
    # Returns: a CoxPHFitter object (use .summary for the HR, p-value, 95% CI).
    available_covs = [c for c in covariates if c in df_clinical.columns]
    df = summary_df[[col]].join(
        df_clinical[available_covs + ['pfs', 'pfs_censor']], how='inner'
    ).dropna()

    score_range = df[col].max() - df[col].min()
    if score_range > 0:
        df[col] = (df[col] - df[col].min()) / score_range

    cph = CoxPHFitter(penalizer=0.1)
    cph.fit(df, duration_col='pfs', event_col='pfs_censor')
    return cph


def generate_forest_plot(cph_results_dict, panel=None):
    # Forest plot: HR (95% CI) of the 'score' variable from several CoxPHFitter objects.
    # Dashed red line at HR=1 (null hypothesis).
    # cph_results_dict: {'model_name': CoxPHFitter_object, ...}
    fig, ax = plt.subplots(figsize=(9, max(3, len(cph_results_dict) * 0.8 + 1)))
    y_pos = list(range(len(cph_results_dict)))

    for i, (name, cph) in enumerate(cph_results_dict.items()):
        try:
            row = cph.summary.loc['score']
        except KeyError:
            continue
        hr = row['exp(coef)']
        lo = row['exp(coef) lower 95%']
        hi = row['exp(coef) upper 95%']
        p  = row['p']
        ax.errorbar(hr, i, xerr=[[hr - lo], [hi - hr]], fmt='o',
                    color='steelblue', capsize=5, markersize=7)
        p_str = f'{p:.3f}' if p >= 0.001 else '<0.001'
        ax.text(hi + 0.05, i, f'HR={hr:.2f} [{lo:.2f}–{hi:.2f}], p={p_str}',
                va='center', fontsize=8)

    ax.axvline(1.0, color='red', linestyle='--', linewidth=0.8)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(list(cph_results_dict.keys()), fontsize=9)
    ax.set_xlabel('Hazard Ratio (95% CI)')
    ax.invert_yaxis()
    if panel:
        ax.set_title(panel)
    plt.tight_layout()
    return ax


# ── Prompt 3: Calibration — Brier Score ──────────────────────────────────────

def compute_brier_score_curve(summary_df, df_clinical, times=None, col='score'):
    # Integrated Brier Score (IBS) + Brier score at each time point.
    # IBS < 0.25 = better than random (null baseline model).
    # A univariable Cox PH model turns the risk score into a survival probability S(t|x).
    # times: array of time points (months); if None -> 30 points from Q10 to Q90.
    # Returns: (times_arr, brier_vals, ibs)
    from sksurv.metrics import brier_score, integrated_brier_score
    from sksurv.util import Surv

    df = summary_df[[col]].join(df_clinical[['pfs', 'pfs_censor']], how='inner').dropna()
    y = Surv.from_arrays(event=df['pfs_censor'].astype(bool), time=df['pfs'])

    if times is None:
        times = np.linspace(df['pfs'].quantile(0.1), df['pfs'].quantile(0.9), 30)

    # Restrict times to the valid range (avoid extrapolating outside the data)
    t_min = df['pfs'].min() + 1e-6
    t_max = df['pfs'].max() - 1e-6
    times = np.array([t for t in times if t_min < t < t_max])
    if len(times) == 0:
        raise ValueError("No time point inside the valid range of the PFS data.")

    # Fit a univariable Cox PH model to get the survival function S(t|score)
    df_cox = df[[col, 'pfs', 'pfs_censor']].copy()
    score_std = df_cox[col].std()
    if score_std > 0:
        df_cox[col] = (df_cox[col] - df_cox[col].mean()) / score_std

    cph = CoxPHFitter(penalizer=0.1)
    cph.fit(df_cox, duration_col='pfs', event_col='pfs_censor')

    # S(t|x): shape (n_patients, n_times)
    surv_fns = cph.predict_survival_function(df_cox[[col]], times=times)
    surv_probs = surv_fns.values.T  # transpose: (n_patients, n_times)

    times_arr, brier_vals = brier_score(y, y, surv_probs, times)
    ibs = integrated_brier_score(y, y, surv_probs, times)

    return times_arr, brier_vals, ibs


def generate_brier_score_plot(brier_results_dict, panel=None):
    # Line plot of the Brier score over time + IBS in the legend.
    # brier_results_dict: {'model_name': (times_arr, brier_vals, ibs), ...}
    fig, ax = plt.subplots(figsize=(8, 5))
    for name, (times_arr, brier_vals, ibs) in brier_results_dict.items():
        ax.plot(times_arr, brier_vals, label=f'{name} (IBS={ibs:.3f})')

    ax.axhline(0.25, color='gray', linestyle='--', linewidth=0.8, label='Random (BS=0.25)')
    ax.set_xlabel('Time (months)')
    ax.set_ylabel('Brier Score')
    ax.legend(fontsize=8, bbox_to_anchor=(1.01, 1), loc='upper left')
    ax.set_ylim(0, 0.35)
    if panel:
        ax.set_title(panel)
    plt.tight_layout()
    return ax
