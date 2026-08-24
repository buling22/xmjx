import pandas as pd
import os
import glob

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RAW_DIR = os.path.join(BASE_DIR, 'data', 'raw')
CLEAN_PATH = os.path.join(BASE_DIR, 'data', 'processed', 'cleaned_data.csv')

print("=" * 60)
print("Start generating cleaned data...")
print("=" * 60)

# 1. Read all xls files in raw directory
all_files = glob.glob(os.path.join(RAW_DIR, 'szfj_*.xls'))
print(f"\nFound {len(all_files)} raw data files")

if len(all_files) == 0:
    print("ERROR: No raw data files found!")
    print(f"  Search path: {RAW_DIR}")
    exit(1)

# 2. Merge all data
dfs = []
for f in all_files:
    try:
        df = pd.read_excel(f)
        filename = os.path.basename(f)
        district = filename.replace('szfj_', '').replace('.xls', '')
        df['district'] = district
        dfs.append(df)
        print(f"  OK: Loaded {filename} ({len(df)} rows)")
    except Exception as e:
        print(f"  FAIL: {filename}: {e}")

if len(dfs) == 0:
    print("ERROR: No files loaded successfully!")
    exit(1)

df = pd.concat(dfs, ignore_index=True)
print(f"\nAfter merge: {len(df)} rows, {len(df.columns)} columns")
print(f"Columns: {df.columns.tolist()}")

# 3. Simple cleaning
print("\nStart cleaning...")
df = df.dropna()
print(f"  After dropna: {len(df)} rows")

df = df.drop_duplicates()
print(f"  After drop duplicates: {len(df)} rows")

# Ensure numeric column types
for col in ['roomnum', 'hall', 'AREA', 'floor_num', 'school', 'subway', 'per_price']:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors='coerce')
# 先去掉 Unnamed: 0 列（房源ID，不需要）
if 'Unnamed: 0' in df.columns:
    df = df.drop(columns=['Unnamed: 0'])
    print(f"  Dropped Unnamed: 0 column")

df = df.dropna()
df = df.drop_duplicates()


# Filter outliers
if 'per_price' in df.columns:
    before = len(df)
    df = df[(df['per_price'] >= 1) & (df['per_price'] <= 30)]
    print(f"  After price filter: {len(df)} rows (removed {before - len(df)})")

if 'AREA' in df.columns:
    before = len(df)
    df = df[(df['AREA'] >= 10) & (df['AREA'] <= 1000)]
    print(f"  After area filter: {len(df)} rows (removed {before - len(df)})")

if 'roomnum' in df.columns:
    before = len(df)
    df = df[(df['roomnum'] >= 1) & (df['roomnum'] <= 10)]
    print(f"  After roomnum filter: {len(df)} rows (removed {before - len(df)})")

# 4. Keep only needed columns
keep_cols = ['district', 'roomnum', 'hall', 'AREA', 'C_floor',
             'floor_num', 'school', 'subway', 'per_price']
existing_cols = [col for col in keep_cols if col in df.columns]
df = df[existing_cols]

# 5. Save
os.makedirs(os.path.dirname(CLEAN_PATH), exist_ok=True)
df.to_csv(CLEAN_PATH, index=False, encoding='utf-8-sig')

print("\n" + "=" * 60)
print("SUCCESS: cleaned_data.csv generated!")
print("=" * 60)
print(f"  File path: {CLEAN_PATH}")
print(f"  Final data: {len(df)} rows, {len(df.columns)} columns")
print(f"  Columns: {df.columns.tolist()}")
if 'district' in df.columns:
    print(f"  District count: {df['district'].nunique()}")
    print(f"  Districts: {df['district'].unique().tolist()}")
if 'per_price' in df.columns:
    print(f"  Avg price: {df['per_price'].mean():.2f}")
    print(f"  Price range: {df['per_price'].min():.2f} ~ {df['per_price'].max():.2f}")
if 'AREA' in df.columns:
    print(f"  Avg area: {df['AREA'].mean():.1f}")
print("=" * 60)
