# 中国商品期货 IPCA 风险模型复现项目

## 项目概述

本项目在中国商品期货市场数据上复现论文 *"Commodity Futures Characteristics and Asset Pricing Models"* 中 IPCA（Instrumented Principal Component Analysis）模型的核心研究流程。

### 核心发现

| 指标 | Baseline (4特征) | Extended (7特征) |
|------|:--:|:--:|
| **特征集** | MOM12, CTR36, ES, IVOL | +ALIQ, BASIS, BASM12 |
| **样内 R²** | 0.269 | 0.327 |
| **预测 R²** | 0.141 | 0.196 |
| **样外 R²** | 0.231 | 0.263 |
| **收敛迭代** | 16 | 52 |

### 与原论文一致的关键结论

1. **Alpha通道不显著**：对所有 K=1,2,3，restricted 和 unrestricted 模型 R² 差异极小（ΔR² < 0.01），表明商品特征主要通过 beta 通道影响收益
2. **K=3 为最优因子数**：R² 随 K 单调递增（0.174 → 0.228 → 0.269）
3. **所有4个 baseline 特征均显著**：IVOL 贡献最大（ΔR² = 0.047），其次为 CTR36、ES、MOM12

---

## 报告目录

| 文件 | 内容 |
|------|------|
| [01_data.md](01_data.md) | 数据描述与预处理 |
| [02_factors.md](02_factors.md) | 因子构建方法与统计 |
| [03_model_results.md](03_model_results.md) | IPCA模型训练结果 |
| [04_validation.md](04_validation.md) | 模型验证与可观测因子比较 |
| [factor_validation.md](factor_validation.md) | 因子实现验证报告 |

---

## 项目结构

```
commodity_ipca/
├── config.py              # 项目配置（路径、参数、因子列表）
├── data_utils.py          # 数据加载、清洗、面板构建
├── factor/                # 因子计算脚本（每因子一个脚本）
│   ├── mom3.py            # 3月动量
│   ├── mom12.py           # 12月动量（跳过t-1月）
│   ├── ctr18.py           # 18月反转
│   ├── ctr36.py           # 36月反转
│   ├── r52wh.py           # 52周高点比
│   ├── ivol.py            # 特异性波动率
│   ├── skewness.py        # 收益偏度
│   ├── max_ret.py         # 月内最大日收益
│   ├── es.py              # 预期损失（ES）
│   ├── basis.py           # 期限结构斜率
│   ├── basm3.py           # 3月基差动量
│   ├── basm12.py          # 12月基差动量
│   ├── betacmkt.py        # 商品市场Beta
│   ├── volm.py            # 成交量动量
│   ├── opni.py            # 持仓量变化
│   ├── aliq.py            # Amihud流动性
│   └── compute_all.py     # 一键计算全部因子
├── model/                 # IPCA模型
│   ├── ipca.py            # IPCA核心实现（ALS估计）
│   ├── train.py           # 训练脚本
│   └── validate.py        # 验证脚本
├── output/                # 计算结果
│   ├── factors/           # 因子parquet文件
│   └── model/             # 模型训练结果
└── report/                # 研究报告
```

## 复现时间线

1. **数据确认与基础设施**：确认数据格式、构建 `data_utils.py` 数据标准化模块
2. **因子构建**：实现 16/20 个因子（缺失 HPSP, HPHE, BETAUSD, BETAINF 因数据不可得）
3. **因子验证**：独立验证器检验每个因子实现的正确性，发现并修复 OPNI 和 BASIS 的数据问题
4. **IPCA训练**：K=1,2,3 × restricted/unrestricted，共6个模型
5. **Gamma_alpha 检验**：确认 alpha 通道不显著
6. **特征显著性检验**：逐一 leave-one-out 检验
7. **扩展模型**：7特征模型，R² 进一步提升至 0.327
8. **样外验证**：2020年后测试集，OOS R² = 0.231（baseline）/ 0.263（extended）
