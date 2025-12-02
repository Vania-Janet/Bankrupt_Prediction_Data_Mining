#!/usr/bin/env python3
"""
Script para obtener nombres de bancos desde la API de FDIC
y crear un CSV con el mapping IDRSSD -> Nombre del Banco
"""

import pandas as pd
import requests
import time
from pathlib import Path

# Configuración
FDIC_API_BASE = "https://banks.data.fdic.gov/api"
DATA_PATH = Path(__file__).parent.parent / "pipeline_notebooks" / "data"
INPUT_CSV = DATA_PATH / "FDIC_data.csv"
OUTPUT_CSV = DATA_PATH / "bank_names.csv"

def fetch_all_institutions():
    """
    Descarga TODAS las instituciones de la API de FDIC en lotes.
    Esto es más eficiente que hacer consultas individuales.
    
    Returns:
        dict: Mapping de IDRSSD -> NAME
    """
    print("   Descargando instituciones activas...")
    all_institutions = {}
    offset = 0
    limit = 10000
    
    while True:
        try:
            params = {
                'fields': 'NAME,FED_RSSD',
                'limit': limit,
                'offset': offset,
                'filters': 'ACTIVE:1'  # Solo instituciones activas
            }
            
            response = requests.get(
                f"{FDIC_API_BASE}/institutions",
                params=params,
                timeout=30
            )
            
            if response.status_code == 200:
                data = response.json()
                records = data.get('data', [])
                
                if not records:
                    break
                
                for record in records:
                    rssd = record.get('data', {}).get('FED_RSSD')
                    name = record.get('data', {}).get('NAME')
                    if rssd and name:
                        all_institutions[int(rssd)] = name
                
                print(f"   Descargados: {len(all_institutions)} instituciones...")
                
                if len(records) < limit:
                    break
                
                offset += limit
                time.sleep(1)  # Rate limiting
                
            else:
                print(f"   Error HTTP {response.status_code}")
                break
                
        except Exception as e:
            print(f"   Error: {e}")
            break
    
    # También obtener bancos que quebraron (tienen nombres en el endpoint failures)
    print("   Descargando instituciones que quebraron...")
    try:
        params = {
            'fields': 'NAME,FED_RSSD',
            'limit': 10000
        }
        
        response = requests.get(
            f"{FDIC_API_BASE}/failures",
            params=params,
            timeout=30
        )
        
        if response.status_code == 200:
            data = response.json()
            for record in data.get('data', []):
                rssd = record.get('data', {}).get('FED_RSSD')
                name = record.get('data', {}).get('NAME')
                if rssd and name:
                    all_institutions[int(rssd)] = name
            
            print(f"   Total con quiebras: {len(all_institutions)} instituciones")
                
    except Exception as e:
        print(f"   Error al obtener quiebras: {e}")
    
    return all_institutions


def main():
    print("="*80)
    print("EXTRACTOR DE NOMBRES DE BANCOS - API FDIC")
    print("="*80)
    
    # 1. Cargar dataset y obtener IDs únicos
    print(f"\n1. Cargando dataset desde {INPUT_CSV}...")
    
    if not INPUT_CSV.exists():
        print(f"ERROR: No se encontró el archivo {INPUT_CSV}")
        return
    
    df = pd.read_csv(INPUT_CSV)
    unique_ids = df['IDRSSD'].unique()
    
    print(f"   Dataset cargado: {len(df):,} registros")
    print(f"   Bancos unicos encontrados: {len(unique_ids):,}")
    
    # 2. Descargar todos los bancos de la API de FDIC en lotes (más eficiente)
    print("\n2. Descargando nombres de bancos desde API FDIC...")
    all_banks = fetch_all_institutions()
    
    if not all_banks:
        print("   ERROR: No se pudieron descargar nombres de la API")
        return
    
    print(f"   {len(all_banks):,} bancos descargados de la API")
    
    # 3. Filtrar solo los bancos que están en nuestro dataset
    print("\n3. Filtrando bancos del dataset...")
    
    bank_names = []
    found_ids = []
    missing_ids = []
    
    for idrssd in unique_ids:
        if int(idrssd) in all_banks:
            bank_names.append({
                'IDRSSD': int(idrssd),
                'NAME': all_banks[int(idrssd)]
            })
            found_ids.append(int(idrssd))
        else:
            missing_ids.append(int(idrssd))
    
    print(f"   Nombres encontrados: {len(bank_names):,}")
    print(f"   No encontrados: {len(missing_ids):,}")
    
    # 4. Guardar resultados
    print(f"\n4. Guardando resultados...")
    
    if bank_names:
        df_names = pd.DataFrame(bank_names)
        df_names.to_csv(OUTPUT_CSV, index=False)
        print(f"   Archivo guardado: {OUTPUT_CSV}")
        print(f"   Total de nombres obtenidos: {len(bank_names):,}")
    else:
        print("   ADVERTENCIA: No se obtuvieron nombres de la API")
    
    if missing_ids:
        print(f"   Bancos no encontrados: {len(missing_ids)}")
        failed_path = DATA_PATH / "bank_names_failed.txt"
        with open(failed_path, 'w') as f:
            f.write('\n'.join(map(str, missing_ids)))
        print(f"   IDs faltantes guardados en: {failed_path}")
    
    # 5. Mostrar muestra de resultados
    if bank_names:
        print("\n4. Muestra de nombres obtenidos:")
        print("   " + "-"*76)
        for record in bank_names[:10]:
            print(f"   IDRSSD: {record['IDRSSD']:>10} | {record['NAME']}")
        if len(bank_names) > 10:
            print(f"   ... y {len(bank_names) - 10} bancos más")
        print("   " + "-"*76)
    
    print("\n" + "="*80)
    print("PROCESO COMPLETADO")
    print("="*80)


if __name__ == "__main__":
    main()
