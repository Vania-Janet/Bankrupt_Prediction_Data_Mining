#!/usr/bin/env python3
"""
Script para descargar datos financieros históricos de Silicon Valley Bank
y otros bancos que quebraron en 2023, para añadirlos al dataset de entrenamiento.
"""

import requests
import pandas as pd
import time
from pathlib import Path

# Configuración
FDIC_API = "https://api.fdic.gov/banks"
OUTPUT_DIR = Path(__file__).parent.parent / "pipeline_notebooks" / "data"
OUTPUT_FILE = OUTPUT_DIR / "svb_historical_data.csv"

# Bancos famosos que quebraron en 2023
TARGET_BANKS = {
    "Silicon Valley Bank": {"CERT": 24735, "FAILDATE": "2023-03-10"},
    "Signature Bank": {"CERT": 57053, "FAILDATE": "2023-03-12"},
    "First Republic Bank": {"CERT": 59017, "FAILDATE": "2023-05-01"}
}

def fetch_bank_financials(cert, start_date="2020-01-01", end_date="2023-12-31"):
    """
    Obtiene datos financieros trimestrales de un banco por su CERT.
    
    Args:
        cert: Certificate number del banco
        start_date: Fecha inicial (YYYY-MM-DD)
        end_date: Fecha final (YYYY-MM-DD)
    
    Returns:
        list: Registros financieros trimestrales
    """
    print(f"\n  Descargando datos para CERT {cert}...")
    
    try:
        # El endpoint financials requiere el CERT y fecha
        # Usamos REPDTE (reporting date) para filtrar por trimestre
        params = {
            'filters': f'CERT:{cert} AND REPDTE:[{start_date} TO {end_date}]',
            'limit': 100,
            'sort_by': 'REPDTE',
            'sort_order': 'ASC'
        }
        
        response = requests.get(
            f"{FDIC_API}/financials",
            params=params,
            timeout=30
        )
        
        if response.status_code == 200:
            data = response.json()
            records = data.get('data', [])
            print(f"    {len(records)} registros trimestrales obtenidos")
            return records
        else:
            print(f"    Error HTTP {response.status_code}")
            return []
            
    except Exception as e:
        print(f"    Error: {e}")
        return []


def main():
    print("="*80)
    print("DESCARGA DE DATOS HISTÓRICOS - BANCOS QUE QUEBRARON EN 2023")
    print("="*80)
    
    all_records = []
    
    for bank_name, info in TARGET_BANKS.items():
        print(f"\n{bank_name} (CERT: {info['CERT']})")
        print(f"   Fecha de quiebra: {info['FAILDATE']}")
        
        records = fetch_bank_financials(
            info['CERT'],
            start_date="2018-01-01",
            end_date=info['FAILDATE']
        )
        
        # Agregar metadata
        for record in records:
            record['data']['BANK_NAME'] = bank_name
            record['data']['CERT'] = info['CERT']
            all_records.append(record['data'])
        
        time.sleep(1)  # Rate limiting
    
    # Guardar resultados
    if all_records:
        df = pd.DataFrame(all_records)
        df.to_csv(OUTPUT_FILE, index=False)
        
        print("\n" + "="*80)
        print(f"DATOS GUARDADOS EN: {OUTPUT_FILE}")
        print(f"   Total de registros: {len(df)}")
        print(f"   Bancos incluidos: {df['BANK_NAME'].nunique()}")
        print(f"   Rango de fechas: {df['REPDTE'].min()} a {df['REPDTE'].max()}")
        print("="*80)
        
        print("\n Muestra de datos:")
        print(df[['BANK_NAME', 'CERT', 'REPDTE', 'ASSET', 'DEP']].head(10))
        
    else:
        print("\nNo se obtuvieron datos")
    
    print("\nNOTA:")
    print("   Estos datos tienen un formato diferente al de tu dataset principal.")
    print("   Necesitarás procesarlos en el notebook 01 para integrarlos.")


if __name__ == "__main__":
    main()
