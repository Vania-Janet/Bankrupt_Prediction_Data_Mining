import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn import metrics

def create_data_by_group(group: pd.DataFrame, freq=4):
    """
    Helper function to create sliding windows for a single group (bank).
    """
    if group.shape[0] < freq:
        return None
    group = group.copy()
    label_collection = group['Failure'].values
    group.drop(['IDRSSD', 'date', 'Failure'], axis=1, inplace=True)
    
    generated_columns = []
    for i in range(freq):
        generated_columns.extend([f"{item}_{i+1}" for item in group.columns])
    
    generated_data = []
    for i in range(len(group) - freq + 1):
        tmp = group.iloc[i: (i + freq)].values
        tmp = tmp.reshape((1, -1))
        tmp = pd.DataFrame(tmp, columns=generated_columns)
        
        if 1 in label_collection[i: (i + freq)]:
            tmp['Failure'] = 1
        else:
            tmp['Failure'] = 0
            
        generated_data.append(tmp)
        
    if len(generated_data) > 0:
        return pd.concat(generated_data, ignore_index=True)
    return None

def create_data_batched(df, freq=4, batch_size=500):
    """
    Creates sliding window dataset in batches to manage memory.
    Transforms time series data (t, t-1, t-2...) into supervised learning format.
    """
    df = df.copy()
    
    if 'date' in df.columns:
        df['date'] = pd.to_datetime(df['date'])
        df = df.sort_values(by=['IDRSSD', 'date'])
    
    unique_ids = df['IDRSSD'].unique()
    total_batches = len(unique_ids) // batch_size + 1
    
    feature_cols = [c for c in df.columns if c not in ['IDRSSD', 'date', 'Failure']]
    
    processed_chunks = []
    print(f"Procesando {len(unique_ids)} bancos en batches de {batch_size}...")
    
    for i in range(0, len(unique_ids), batch_size):
        current_ids = unique_ids[i : i + batch_size]
        df_chunk = df[df['IDRSSD'].isin(current_ids)].copy()
        
        grouper = df_chunk.groupby('IDRSSD')
        shifted_dfs = []
        
        for j in range(freq):
            step = freq - 1 - j
            shifted = grouper[feature_cols].shift(step)
            suffix = f"_{j+1}"
            shifted.columns = [c + suffix for c in shifted.columns]
            shifted_dfs.append(shifted)
            
        df_windowed_chunk = pd.concat(shifted_dfs, axis=1)
        
        indexer = pd.api.indexers.FixedForwardWindowIndexer(window_size=freq)
        df_windowed_chunk['Failure'] = grouper['Failure'].rolling(window=indexer).max().reset_index(0, drop=True)
        
        df_windowed_chunk = df_windowed_chunk.dropna()
        processed_chunks.append(df_windowed_chunk)
        
        if (i // batch_size) % 5 == 0:
            print(f"Batch {i // batch_size + 1}/{total_batches} procesado.")

    print("Consolidando resultados...")
    if not processed_chunks:
        return pd.DataFrame()
        
    full_df = pd.concat(processed_chunks, ignore_index=True)
    
    return full_df

def print_report(Y_true, model_pred_proba, threshold_list=None):
    """
    Prints Recall, F2-Score, and Precision for various thresholds.
    """
    if threshold_list is None:
        threshold_list = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
        
    for i in threshold_list:
        print ('\n******** For i = {} ******'.format(i))
        Y_test_pred = model_pred_proba.apply(lambda x: 1 if x>i else 0)
        print('Recall: ', metrics.recall_score(Y_true, Y_test_pred))
        print('F2_score: ', metrics.fbeta_score(Y_true, Y_test_pred, beta=2))
        print('Precision: ', metrics.precision_score(Y_true, Y_test_pred, zero_division=0))

def plot_metrics_variation(Y_true, model_pred_proba):
    """
    Plots Precision, Recall, and F2 Score against different thresholds.
    """
    threshold_list = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    
    precisions = []
    recalls = []
    f2_scores = []
    
    for i in threshold_list:
        # Aplicamos el umbral actual
        Y_test_pred = model_pred_proba.apply(lambda x: 1 if x > i else 0)
        
        # Calculamos y guardamos las métricas
        precisions.append(metrics.precision_score(Y_true, Y_test_pred, zero_division=0))
        recalls.append(metrics.recall_score(Y_true, Y_test_pred))
        f2_scores.append(metrics.fbeta_score(Y_true, Y_test_pred, beta=2))
    
    # Diccionario para iterar y graficar
    metrics_data = {
        'Precision': precisions,
        'Recall': recalls,
        'F2 Score': f2_scores,
    }
    
    # Generamos los 3 gráficos (el original tenía 4 pero el diccionario tiene 3)
    for metric_name, values in metrics_data.items():
        plt.figure(figsize=(10, 6))
        plt.plot(threshold_list, values, marker='o', linestyle='-', linewidth=2, color='royalblue')
        
        # Títulos y etiquetas
        plt.title(f'Variación de {metric_name} vs Threshold', fontsize=14)
        plt.xlabel('Threshold (Umbral)', fontsize=12)
        plt.ylabel(metric_name, fontsize=12)
        plt.xticks(threshold_list)
        plt.grid(True, linestyle='--', alpha=0.7)
        
        # Añadir el valor exacto sobre cada punto para facilitar la lectura
        for x, y in zip(threshold_list, values):
            plt.text(x, y, f'{y:.2f}', ha='center', va='bottom', fontsize=9)
            
        plt.show()
