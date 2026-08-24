# src/config.py
"""
配置文件 - 定义项目常量、路径和参数
"""

from pathlib import Path

# 项目根目录
PROJECT_ROOT = Path(__file__).parent.parent

# 数据路径
DATA_PATHS = {
    'raw': PROJECT_ROOT / 'data' / 'raw',
    'processed': PROJECT_ROOT / 'data' / 'processed'
}

# 输出路径
OUTPUT_PATHS = {
    'models': PROJECT_ROOT / 'models',
    'reports': PROJECT_ROOT / 'reports',
    'figures': PROJECT_ROOT / 'reports' / 'figures'
}

# 确保目录存在
for path in DATA_PATHS.values():
    path.mkdir(parents=True, exist_ok=True)

for path in OUTPUT_PATHS.values():
    path.mkdir(parents=True, exist_ok=True)

# 数据文件模式（根据实际文件名调整）
DATA_FILE_PATTERN = "szfj_*.xls"

# 列名映射（根据实际数据调整）
COLUMN_MAPPING = {
    'Unnamed: 0': '房源ID',
    'district': '房屋所在区',
    'roomnum': '房间数',
    'hall': '厅数',
    'AREA': '面积',
    'C_floor': '楼层位置',
    'floor_num': '总楼层',
    'school': '是否学区房',
    'subway': '是否靠近地铁',
    'per_price': '平米单价',
}

# 区域名称映射（中文到拼音）
DISTRICT_MAPPING = {
    '龙岗': 'longgang',
    '龙华': 'longhua',
    '宝安': 'baoan',
    '南山': 'nanshan',
    '福田': 'futian',
    '罗湖': 'luohu',
    '坪山': 'pingshan',
    '光明': 'guangming',
    '盐田': 'yantian',
    '大鹏新区': 'dapengxinqu'
}

# 楼层分类
FLOOR_CATEGORIES = ['low', 'middle', 'high']

# 分析参数
ANALYSIS_PARAMS = {
    'sample_size': 250,
    'test_size': 0.2,
    'random_state': 42,
    'target_column': 'per_price',
    'log_target_column': 'per_price_log'
}

# 可视化设置
VISUALIZATION_PARAMS = {
    'figure_size': (12, 8),
    'dpi': 300,
    'color_palette': 'husl',#配色方案
    'style': 'seaborn-v0_8'#图表风格
}

# 模型参数
MODEL_PARAMS = {
    'linear': {
        'fit_intercept': True
        # 移除了 'normalize': False，因为在新版本的scikit-learn中已被弃用
    },
    'ridge': {
        'alpha': 1.0
    },
    'lasso': {
        'alpha': 0.1
    },
    'random_forest': {
        'n_estimators': 100,
        'max_depth': 10,
        'random_state': 42
    }
}