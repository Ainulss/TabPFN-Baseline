import os
os.environ["TABPFN_TOKEN"] = ""

import torch
print(torch.cuda.is_available())

import pandas as pd 
import dbfread
import numpy as np
import warnings
import joblib
warnings.filterwarnings("ignore")
from  itertools import product
import csv
from sklearn.model_selection import cross_validate, train_test_split
from sklearn.metrics import confusion_matrix, mean_squared_error, accuracy_score
from sklearn.tree import DecisionTreeRegressor
import pickle
from scipy.stats import kendalltau, spearmanr
from sklearn.utils.fixes import parse_version, sp_version
import argparse
from tabpfn import TabPFNRegressor 


def compute_decile_ranks(predictions):
    """
    Compute decile ranks for the given predictions.
    
    Args:
        predictions (array-like): Predicted expenditures.
    
    Returns:
        np.ndarray: Decile ranks (1–10).
    """
    predictions = np.array(predictions)
    sorted_indices = np.argsort(predictions)
    
    ranks = np.zeros(len(predictions), dtype=np.int32)
    num_samples = len(predictions)
    decile_size = num_samples // 10
    
    for i in range(10):
        start_idx = i * decile_size
        end_idx = (i + 1) * decile_size if i < 9 else num_samples
        ranks[sorted_indices[start_idx:end_idx]] = i   # 1–10
    
    return ranks

def compute_group(df):
    df['group20'] = np.where(df['decile']<=1,0,1)
    df['group40'] = np.where(df['decile']<=3,0,1)
    df['group60'] = np.where(df['decile']<=5,0,1)
    return df


def metrics_evaluation(test_df):
    rank = compute_decile_ranks(test_df['pred'])
    test_df['decile_pred'] = rank

    test_df['qtl_pred'] = np.nan 

    test_df.loc[(test_df['decile_pred'].isin([0,1])),'qtl_pred']=0
    test_df.loc[(test_df['decile_pred'].isin([2,3])),'qtl_pred']=1
    test_df.loc[(test_df['decile_pred'].isin([4,5])),'qtl_pred']=2
    test_df.loc[(test_df['decile_pred'].isin([6,7])),'qtl_pred']=3
    test_df.loc[(test_df['decile_pred'].isin([8,9])),'qtl_pred']=4

    test_df['group20_pred'] = np.where(test_df['decile_pred']<=1,0,1)
    test_df['group40_pred'] = np.where(test_df['decile_pred']<=3,0,1)
    test_df['group60_pred'] = np.where(test_df['decile_pred']<=5,0,1)

    taudcl = kendalltau(test_df['decile_pred'], test_df['decile']).correlation
    #tauqtl = kendalltau(test_df['qtl_pred'], test_df['qtl']).correlation

    tauGroup20 = kendalltau(test_df['group20_pred'], test_df['group20']).correlation
    tauGroup40 = kendalltau(test_df['group40_pred'], test_df['group40']).correlation
    tauGroup60 = kendalltau(test_df['group60_pred'], test_df['group60']).correlation


    # rmse = np.round(mean_squared_error(test_df['KAPITA'], test_df['pred'], squared=False), 2)
    mse = mean_squared_error(test_df['KAPITA'], test_df['pred'])
    rmse = np.round(np.sqrt(mse), 2)

    ie20 = inclusion_exclusion(test_df, 'group20_pred', 'group20')
    ie40 = inclusion_exclusion(test_df, 'group40_pred', 'group40')
    ie60 = inclusion_exclusion(test_df, 'group60_pred', 'group60')

    acc20 = accuracy_score(test_df['group20'], test_df['group20_pred'])
    acc40 = accuracy_score(test_df['group40'], test_df['group40_pred'])
    acc60 = accuracy_score(test_df['group60'], test_df['group60_pred'])
    #return taudcl, tauqtl, tauGroup20, tauGroup40, tauGroup60, ie20, ie40, ie60, rmse, acc20, acc40, acc60
    return taudcl, tauGroup20, tauGroup40, tauGroup60, ie20, ie40, ie60, rmse, acc20, acc40, acc60

def inclusion_exclusion(testset, pred_group, group):
    # Confusion matrix depends on how you input the prediction and reference values. 
    # In R, commomly you first insert prediction then reference 
    # In Python, commonly you first insert reference then prediction
    # Biar sama dengan R maka diubah
    tp, fp, fn, tn = confusion_matrix(testset[pred_group], testset[group]).ravel()
    ie = fp / (tp+fp)
    ee = fn / (tp+fn)
    result = {'ie':ie, 'ee':ee}
    return result

def create_new_kode_kab(df):
    df['kode_kab_new'] = df['kode_kab']
    df.loc[df['kode_kab']==1473, 'kode_kab_new']= 1472
    df.loc[df['kode_kab']==9401, 'kode_kab_new']= 9501
    df.loc[df['kode_kab']==9413, 'kode_kab_new']= 9502
    df.loc[df['kode_kab']==9414, 'kode_kab_new']= 9503
    df.loc[df['kode_kab']==9415, 'kode_kab_new']= 9504
    df.loc[df['kode_kab']==9404, 'kode_kab_new']= 9604
    df.loc[df['kode_kab']==9411, 'kode_kab_new']= 9608
    df.loc[df['kode_kab']==9410, 'kode_kab_new']= 9605
    df.loc[df['kode_kab']==9412, 'kode_kab_new']= 9601
    df.loc[df['kode_kab']==9433, 'kode_kab_new']= 9607
    df.loc[df['kode_kab']==9434, 'kode_kab_new']= 9602
    df.loc[df['kode_kab']==9435, 'kode_kab_new']= 9606
    df.loc[df['kode_kab']==9436, 'kode_kab_new']= 9603
    df.loc[df['kode_kab']==9402, 'kode_kab_new']= 9702
    df.loc[df['kode_kab']==9417, 'kode_kab_new']= 9708
    df.loc[df['kode_kab']==9416, 'kode_kab_new']= 9707
    df.loc[df['kode_kab']==9418, 'kode_kab_new']= 9704
    df.loc[df['kode_kab']==9431, 'kode_kab_new']= 9705
    df.loc[df['kode_kab']==9432, 'kode_kab_new']= 9706
    df.loc[df['kode_kab']==9430, 'kode_kab_new']= 9703
    df.loc[df['kode_kab']==9429, 'kode_kab_new']= 9701
    df.loc[df['kode_kab']==9107, 'kode_kab_new']= 9202
    df.loc[df['kode_kab']==9106, 'kode_kab_new']= 9203
    df.loc[df['kode_kab']==9108, 'kode_kab_new']= 9201
    df.loc[df['kode_kab']==9109, 'kode_kab_new']= 9205
    df.loc[df['kode_kab']==9110, 'kode_kab_new']= 9204
    df.loc[df['kode_kab']==9171, 'kode_kab_new']= 9271
    return df

def create_kode_kab_awal(df):
    df['kode_kab_new'] = df['kode_kab']
    df.loc[df['kode_kab_new']==1472, 'kode_kab']=1473
    df.loc[df['kode_kab_new']==9501, 'kode_kab']=9401
    df.loc[df['kode_kab_new']==9502, 'kode_kab']=9413
    df.loc[df['kode_kab_new']==9503, 'kode_kab']=9414 
    df.loc[df['kode_kab_new']==9504, 'kode_kab']=9415
    df.loc[df['kode_kab_new']==9604, 'kode_kab']=9404
    df.loc[df['kode_kab_new']==9608, 'kode_kab']=9411 
    df.loc[df['kode_kab_new']==9605, 'kode_kab']=9410 
    df.loc[df['kode_kab_new']==9601, 'kode_kab']=9412 
    df.loc[df['kode_kab_new']==9607, 'kode_kab']=9433 
    df.loc[df['kode_kab_new']==9602, 'kode_kab']=9434 
    df.loc[df['kode_kab_new']==9606, 'kode_kab']=9435 
    df.loc[df['kode_kab_new']==9603, 'kode_kab']=9436 
    df.loc[df['kode_kab_new']==9702, 'kode_kab']=9402 
    df.loc[df['kode_kab_new']==9708, 'kode_kab']=9417 
    df.loc[df['kode_kab_new']==9707, 'kode_kab']=9416 
    df.loc[df['kode_kab_new']==9704, 'kode_kab']=9418 
    df.loc[df['kode_kab_new']==9705, 'kode_kab']=9431 
    df.loc[df['kode_kab_new']==9706, 'kode_kab']=9432 
    df.loc[df['kode_kab_new']==9703, 'kode_kab']=9430 
    df.loc[df['kode_kab_new']==9701, 'kode_kab']=9429 
    df.loc[df['kode_kab_new']==9202, 'kode_kab']=9107 
    df.loc[df['kode_kab_new']==9203, 'kode_kab']=9106 
    df.loc[df['kode_kab_new']==9201, 'kode_kab']=9108 
    df.loc[df['kode_kab_new']==9205, 'kode_kab']=9109 
    df.loc[df['kode_kab_new']==9204, 'kode_kab']=9110 
    df.loc[df['kode_kab_new']==9271, 'kode_kab']=9171
    return df

def random_guide(dt, frac_target, target):
    d1 = dt[dt[target['dcl']]==0].sample(frac=frac_target, random_state=RANDOM_STATE)
    d2 = dt[dt[target['dcl']]==1].sample(frac=frac_target, random_state=RANDOM_STATE)
    d3 = dt[dt[target['dcl']]==2].sample(frac=frac_target, random_state=RANDOM_STATE)
    d4 = dt[dt[target['dcl']]==3].sample(frac=frac_target, random_state=RANDOM_STATE)
    d5 = dt[dt[target['dcl']]==4].sample(frac=frac_target, random_state=RANDOM_STATE)
    d6 = dt[dt[target['dcl']]==5].sample(frac=frac_target, random_state=RANDOM_STATE)
    d7 = dt[dt[target['dcl']]==6].sample(frac=frac_target, random_state=RANDOM_STATE)
    d8 = dt[dt[target['dcl']]==7].sample(frac=frac_target, random_state=RANDOM_STATE)
    d9 = dt[dt[target['dcl']]==8].sample(frac=frac_target, random_state=RANDOM_STATE)
    d10 = dt[dt[target['dcl']]==9].sample(frac=frac_target, random_state=RANDOM_STATE)
    random_guide = pd.concat([d1, d2, d3, d4, d5, d6, d7, d8, d9, d10])
    return (random_guide)

def baselineModels(train_df, test_df, train_description, test_description, district, predictor, variable, RANDOM_STATE, path_model):
    solver = "highs" if sp_version >= parse_version("1.6.0") else "interior-point"
    metrics_eval = []
    print('District: ', district)
    
    modelTabPFN = TabPFNRegressor(random_state=RANDOM_STATE, device="cuda")
    estimatorTabPFN = modelTabPFN.fit(train_df[predictor], train_df['lpcexp'])
    test_df['pred'] = np.exp(estimatorTabPFN.predict(test_df[predictor]))
    
    taudcl, tauGroup20, tauGroup40, tauGroup60, ie20, ie40, ie60, rmse, acc20, acc40, acc60 = metrics_evaluation(test_df)
    metrics_eval.append([district, district, train_description, test_description, 
                         'TabPFN', ie20['ie'], ie40['ie'], ie60['ie'], rmse,
                         acc20, acc40, acc60, taudcl, tauGroup20, tauGroup40, tauGroup60,
                         len(train_df), len(test_df), variable, 'lpcexp'])
    
    joblib.dump(estimatorTabPFN, f'{path_model}tabpfn_{district}.pkl')
    
    perf = pd.DataFrame(metrics_eval, columns=['district_train', 'district_test', 'train', 'test',
                                 'model', 'IE20', 'IE40', 'IE60','RMSE', 
                                 'Acc20', 'Acc40', 'Acc60', 'taudcl', 'tauGroup20', 'tauGroup40', 'tauGroup60',
                                 'train_size', 'test_size', 'variable', 'target_variable'])
    return perf


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dirpath', type=str, help="path to the directory of susenas file")
    parser.add_argument('--ssn22', type=str, help="Susenas 2022 file name")
    parser.add_argument('--ssn23', type=str, help="Susenas 2023 file name")
    # parser.add_argument('--ssn24', type=str, help="Susenas 2024 file name")
	# parser.add_argument('--ssn25', type=str, help="Susenas 2025 file name")
    parser.add_argument('--modelpath', type=str, help="directory path to save pmt models")
    parser.add_argument('--yeartest', type=int, help="year to test")
    
    args = parser.parse_args()
    path = args.dirpath
    path_model = args.modelpath
    df22 = pd.read_csv(path + args.ssn22)
    df23 = pd.read_csv(path + args.ssn23)
    # df23 = pd.read_csv(path + args.ssn23, sep=';', encoding='latin-1')
    # df24 = pd.read_csv(path + args.ssn24)
	# df25 = pd.read_csv(path + args.ssn25)
    print('Susenas 2022 size: ', df22.shape)
    print('Susenas 2023 size: ', df23.shape) 
	# print('Susenas 2024 size: ', df24.shape)
	# print('Susenas 2025 size: ', df25.shape) 
    df22['year'] = 2022
    df23['year'] = 2023
	# df24['year'] = 2024
	# df25['year'] = 2025
	# df24['NONFOOD'] = df24['NFOOD']
	# df25['NONFOOD'] = df25['NFOOD']
    
    predictors = ['h_hhcount','h_nmale','h_nfemale','h_nage04','h_nage519','h_nage2064','h_nage65up', 'h_ngrad_sd','h_ngrad_smp', 'h_ngrad_sma','h_ngrad_d','h_ngrad_s','h_notgrad',
              'h_sec1_stat1', 'h_sec1_stat2', 'h_sec1_stat3', 'h_sec1_stat4', 'h_sec1_stat5', 'h_sec1_stat6',
              'h_sec2_stat1', 'h_sec2_stat2', 'h_sec2_stat3', 'h_sec2_stat4', 'h_sec2_stat5', 'h_sec2_stat6',
              'h_sec3_stat1', 'h_sec3_stat2', 'h_sec3_stat3', 'h_sec3_stat4', 'h_sec3_stat5', 'h_sec3_stat6',
              'h_neverschool', 'h_stillschool', 'h_notschool','h_house1','h_house2','h_house3','h_house4',
              'h_floor1','h_floor2','h_floor3','h_floor4', 'h_wall1','h_wall2','h_wall3','h_wall4',
              'h_roof1','h_roof2','h_roof3','h_roof4', 'h_dwater1','h_dwater2','h_dwater3','h_dwater4','h_dwater5',
              'h_lighting1','h_lighting2','h_lighting3', 'h_epower1','h_epower2','h_epower3',
              'h_cookingfuel1','h_cookingfuel2','h_cookingfuel3','h_cookingfuel4','h_cookingfuel5','h_toiltype1','h_toiltype2','h_toiltype3',
              'h_toiltype4', 'h_toiltype5', 'h_toiltype6', 'h_septic1','h_septic2','h_septic3', 'h_septic4', 'h_septic5',
              'h_asset_lpg5kg', 'h_asset_fridge', 'h_asset_ac', 'h_asset_wheater', 'h_asset_phone', 'h_asset_computer',
              'h_asset_jewelry', 'h_asset_motorcycle', 'h_asset_boat', 'h_asset_motorboat', 'h_asset_car', 'h_asset_tv',
              'h_asset_smartphone', 'h_asset_land', 'h_lnluaslantai', 'h_nfamily','h_notmarried', 'h_married', 'h_divorced', 'h_widowed']
    
    print('Number of predictors: ', len(predictors))
    
    variables = predictors + ['kode_kab', 'kode_kab_new', 'h_luaslantai', 'KAPITA', 'FOOD', 'NONFOOD', 'EXPEND',
                          'pcexp', 'lpcexp', 'lfood', 'lnonfood', 'URUT', 'year', 
                           'decile', 'group20', 'group40', 'group60']

    
    df22 = compute_group(df22)
    df23 = compute_group(df23)
	# df24 = compute_group(df24)
	# df25 = compute_group(df25)

    df22 = create_new_kode_kab(df22)
    df23 = create_new_kode_kab(df23)
	# df24 = create_kode_kab_awal(df24)
	# df25 = create_kode_kab_awal(df25)
     
    target1 = {'dcl': 'decile', 'qtl':'quintile', 'lval': 'lpcexp', 'group': 'group', 'val': 'pcexp'}
    RANDOM_STATE = 123
    
    # traindf = pd.concat([df22[variables], df23[variables]])
    traindf = df22[variables].copy()
    print(traindf)
    # traindf = pd.concat([df22[variables], df23[variables], df24[variables], df25[variables]])

    yeartest = args.yeartest
    if(yeartest == 2023):
        testdf = df23[variables].copy()
    else:
        testdf = df22[variables].copy()

    print('Train set: ', traindf.shape)
    print('Test set: ', testdf.shape)

    perf = pd.DataFrame([], columns=['district_train', 'district_test', 'train', 'test',
                                 'model', 'IE20', 'IE40', 'IE60','RMSE', 
                                 'Acc20', 'Acc40', 'Acc60', 'taudcl', 'tauGroup20', 'tauGroup40', 'tauGroup60',
                                 'train_size', 'test_size', 'variable', 'target_variable'])
    
    for kab in np.unique(traindf['kode_kab_new']):
        trainset = traindf[traindf['kode_kab_new']==kab]
        testset = testdf[testdf['kode_kab_new']==kab]
        outcome =baselineModels(trainset, testset, '2022', str(yeartest), kab, predictors, 'encodingHH', RANDOM_STATE, path_model)
        perf = pd.concat([perf, outcome])
    
    print('Modeling is complete')
    perf.to_excel(f"{path_model}perf_test_{yeartest}.xlsx", index=False)
    # perf.to_excel(path_model+'perf_test_'+yeartest+'.xlsx', index=False)
    print(f'Performance on Susenas {yeartest} as Test Set')
    print(perf)

