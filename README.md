
# 深圳房地产数据洞察平台 - 自动化测试项目

![Python](https://img.shields.io/badge/Python-3.10-blue)
![Django](https://img.shields.io/badge/Django-5.2-green)
![pytest](https://img.shields.io/badge/pytest-9.1-orange)
![Tests](https://img.shields.io/badge/Tests-21%20Passed-brightgreen)
![License](https://img.shields.io/badge/License-MIT-yellow)

基于 Django 搭建的房地产数据展示平台，使用 pytest 搭建自动化测试框架，覆盖接口测试和数据层测试，共 21 条测试用例全部通过。

## 技术栈

- **后端**：Django 5.2
- **测试框架**：pytest 9.1 + pytest-html
- **数据处理**：Pandas、NumPy
- **接口测试**：Requests
- **编程语言**：Python 3.10

## 项目结构

```text
xmjx/
├── dashboard/                 # Django 应用
│   ├── views.py              # 视图函数（数据看板、数据接口）
│   ├── DataManager.py        # 数据管理器（单例模式）
│   ├── models.py
│   └── migrations/
├── data/                      # 数据目录
│   ├── raw/                  # 原始数据（深圳 10 个区 xls 文件）
│   └── processed/            # 处理后数据
│       ├── cleaned_data.csv       # 清洗后数据
│       └── final_processed_data.csv
├── src/                       # 数据分析模块
│   ├── data_loader.py        # 数据加载器
│   ├── data_cleaner.py       # 数据清洗器
│   ├── eda.py                # 探索性数据分析
│   ├── config.py
│   └── utils.py
├── templates/                 # 模板目录
│   └── dashboard/
│       └── dashboard.html
├── test/                      # 自动化测试
│   ├── api_tests/            # 接口测试
│   │   ├── test_home_page.py
│   │   └── test_real_data_api.py
│   ├── data_tests/           # 数据层测试
│   │   ├── test_data_loader.py
│   │   └── test_data_cleaning.py
│   ├── reports/              # 测试报告
│   ├── conftest.py
│   └── pytest.ini
├── xmjx/                      # Django 配置
├── manage.py
├── gen_clean_data.py          # 数据清洗脚本
├── requirements.txt           # 依赖清单
└── README.md

```

## 功能特性

### 数据展示

* 房地产数据看板页面，展示平均房价、平均面积、总房源数、覆盖区域数等核心指标
* 面积分布饼图、房价走势折线图
* RESTful 数据查询接口，支持按区域统计平均房价

### 自动化测试

* **接口测试（6条）**：首页状态码校验、页面标题校验、接口返回格式校验、字段完整性校验
* **数据层测试（15条）**：空值校验、异常值过滤、重复数据检测、字段类型校验、数据范围校验、区域完整性校验
* **HTML 测试报告**：使用 pytest-html 生成可视化测试报告

## 快速开始

### 1. 创建虚拟环境

```bash
# 创建虚拟环境
python -m venv venv

# 激活虚拟环境（Windows）
venv\Scripts\activate

# 激活虚拟环境（Mac/Linux）
source venv/bin/activate

```

### 2. 安装依赖

```bash
pip install -r requirements.txt

```

### 3. 生成清洗数据

```bash
python gen_clean_data.py

```

### 4. 启动项目

```bash
python manage.py runserver localhost:8000

```

访问 http://localhost:8000 查看数据看板。


## 接口说明

### 数据查询接口

**请求**：

```bash
GET /api/get_real_data/

```

**响应示例**：

```json
{
  "status": "success",
  "message": "数据获取成功",
  "data": {
    "total_count": 16449,
    "avg_price": 6.12,
    "avg_area": 95.2,
    "max_price": 26.40,
    "min_price": 1.01,
    "district_count": 10,
    "district_avg_price": {
      "nanshan": 10.25,
      "futian": 9.18,
      "luohu": 6.52,
      "baoan": 5.87
    }
  }
}

```

## 测试说明

### 运行全部测试

```bash
pytest test/ -v

```

### 运行接口测试

```bash
pytest test/api_tests/ -v

```

### 运行数据层测试

```bash
pytest test/data_tests/ -v

```

### 生成 HTML 测试报告

```bash
pytest test/ --html=test/reports/report.html --self-contained-html

```

### 测试结果

| 测试类型 | 用例数 | 通过数 | 通过率 |
| --- | --- | --- | --- |
| 接口测试 | 6 | 6 | 100% |
| 数据层测试 | 15 | 15 | 100% |
| **合计** | **21** | **21** | **100%** |

## 数据说明

### 数据来源

深圳 10 个行政区的二手房挂牌数据，通过公开渠道获取，仅用于学习和研究。

### 数据规模

* 原始数据：18514 条记录
* 清洗后数据：16449 条记录
* 覆盖区域：10 个行政区

### 字段说明

| 字段名 | 类型 | 说明 |
| --- | --- | --- |
| district | string | 区域（拼音） |
| roomnum | int | 卧室数量 |
| hall | int | 厅数量 |
| AREA | float | 面积（㎡） |
| C_floor | string | 楼层位置（low/middle/high） |
| floor_num | int | 总楼层数 |
| school | int | 是否学区房（0/1） |
| subway | int | 是否近地铁（0/1） |
| per_price | float | 单价（万/㎡） |

## 项目亮点

1. **完整的自动化测试框架**：基于 pytest 搭建，支持接口测试和数据层测试，生成 HTML 测试报告
2. **数据质量保障**：15 条数据层测试用例，覆盖空值、异常值、重复数据、字段类型等多个维度
3. **发现并修复问题**：测试过程中发现数据清洗环节存在 2065 条重复数据，定位原因（`Unnamed` 列干扰去重）并修复
4. **分层测试策略**：接口层验证功能正确性，数据层验证数据质量，两层测试相互补充
5. **单例模式数据管理**：`DataManager` 使用单例模式，避免重复加载数据，提升性能

## 未来规划

* [ ] 增加 UI 自动化测试（Selenium）
* [ ] 增加性能测试（Locust）
* [ ] 增加异常场景测试（404、500、参数错误等）
* [ ] 集成 CI/CD（GitHub Actions）
* [ ] 增加测试覆盖率统计


