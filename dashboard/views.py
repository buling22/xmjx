from django.shortcuts import render
from django.http import JsonResponse
import json
import pandas as pd
import os


# 项目根目录
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# 数据文件路径（优先用清洗后的纯数据，没有就用建模数据）
CLEAN_DATA_PATH = os.path.join(BASE_DIR, 'data', 'processed', 'cleaned_data.csv')
FINAL_DATA_PATH = os.path.join(BASE_DIR, 'data', 'processed', 'final_processed_data.csv')

# 展示需要的列（只要这些，其他特征工程列不要）
DISPLAY_COLUMNS = ['district', 'roomnum', 'hall', 'AREA', 'C_floor',
                   'floor_num', 'school', 'subway', 'per_price']


def load_house_data():
    """
    加载房地产数据
    优先读取 cleaned_data.csv（清洗后的纯数据）
    如果不存在，读取 final_processed_data.csv 并只取需要的列
    """
    # 优先读清洗后的纯数据
    if os.path.exists(CLEAN_DATA_PATH):
        try:
            df = pd.read_csv(CLEAN_DATA_PATH, encoding='utf-8-sig')
            print(f"✅ 已加载清洗数据: {CLEAN_DATA_PATH}")
            return df
        except Exception as e:
            print(f"⚠️ 清洗数据加载失败: {e}，尝试加载最终数据")

    # 兜底：读建模数据，只取需要的列
    if os.path.exists(FINAL_DATA_PATH):
        try:
            df = pd.read_csv(FINAL_DATA_PATH, encoding='utf-8-sig')
            # 只保留存在的列（防止列名不对报错）
            existing_cols = [col for col in DISPLAY_COLUMNS if col in df.columns]
            df = df[existing_cols]
            print(f"✅ 已加载最终数据（只取展示列）: {FINAL_DATA_PATH}")
            return df
        except Exception as e:
            print(f"❌ 最终数据加载失败: {e}")
            return None

    print("❌ 没有找到任何数据文件")
    return None


def get_fallback_data():
    """数据加载失败时的兜底模拟数据"""
    return {
        'total_amount': 8.56,
        'inventory_utilization': 85.5,
        'avg_area': 75.0,
        'total_count': 1000,
        'district_count': 10,
        'quarters': {
            'labels': ['Q1 2023', 'Q2 2023', 'Q3 2023', 'Q4 2023', 'Q1 2024', 'Q2 2024'],
            'values': [6.8, 7.2, 7.5, 7.8, 8.1, 8.3]
        },
        'area_distribution': {
            'labels': ['<50㎡', '50-70㎡', '70-100㎡', '>100㎡'],
            'values': [15, 30, 35, 20]
        }
    }


def dashboard(request):
    """首页：展示房地产数据看板"""
    df = load_house_data()

    if df is not None and len(df) > 0:
        # ========== 从真实数据计算指标 ==========

        # 1. 平均单价（万/㎡）
        avg_price = round(df['per_price'].mean(), 2) if 'per_price' in df.columns else 8.56

        # 2. 平均面积（㎡）
        avg_area = round(df['AREA'].mean(), 1) if 'AREA' in df.columns else 75.0

        # 3. 总房源数
        total_count = len(df)

        # 4. 覆盖区域数（如果有district列）
        district_count = df['district'].nunique() if 'district' in df.columns else 10

        # 5. 面积分布（饼图数据）
        if 'AREA' in df.columns:
            bins = [0, 50, 70, 100, float('inf')]
            labels = ['<50㎡', '50-70㎡', '70-100㎡', '>100㎡']
            df['area_group'] = pd.cut(df['AREA'], bins=bins, labels=labels)
            area_dist = df['area_group'].value_counts().reindex(labels).fillna(0)
            area_distribution = {
                'labels': labels,
                'values': [int(v) for v in area_dist.values]
            }
        else:
            area_distribution = {
                'labels': ['<50㎡', '50-70㎡', '70-100㎡', '>100㎡'],
                'values': [15, 30, 35, 20]
            }

        # 6. 去化率（CSV里没有相关数据，暂时用模拟值）
        inventory_utilization = 85.5

        # 7. 季度走势（CSV里没有日期列，暂时用模拟值）
        quarters = {
            'labels': ['Q1 2023', 'Q2 2023', 'Q3 2023', 'Q4 2023', 'Q1 2024', 'Q2 2024'],
            'values': [6.8, 7.2, 7.5, 7.8, 8.1, 8.3]
        }

        data = {
            'total_amount': avg_price,
            'inventory_utilization': inventory_utilization,
            'avg_area': avg_area,
            'total_count': total_count,
            'district_count': district_count,
            'quarters': quarters,
            'area_distribution': area_distribution
        }
    else:
        # 数据加载失败，用兜底数据
        data = get_fallback_data()

    return render(request, 'dashboard/dashboard.html', {'data': json.dumps(data)})


def get_real_data(request):
    """获取真实数据统计接口"""
    df = load_house_data()

    if df is not None and len(df) > 0:
        # 从真实数据计算统计信息
        result = {
            'total_count': len(df),
            'avg_price': round(df['per_price'].mean(), 2) if 'per_price' in df.columns else None,
            'avg_area': round(df['AREA'].mean(), 2) if 'AREA' in df.columns else None,
            'max_price': round(df['per_price'].max(), 2) if 'per_price' in df.columns else None,
            'min_price': round(df['per_price'].min(), 2) if 'per_price' in df.columns else None,
            'district_count': df['district'].nunique() if 'district' in df.columns else None,
        }

        # 按区域统计平均房价（如果有district列）
        if 'district' in df.columns:
            district_avg = df.groupby('district')['per_price'].mean().round(2).to_dict()
            result['district_avg_price'] = district_avg

        return JsonResponse({
            'status': 'success',
            'message': '数据获取成功',
            'data': result
        })
    else:
        return JsonResponse({
            'status': 'error',
            'message': '数据加载失败',
            'data': None
        }, status=500)