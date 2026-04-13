# 实验完整复现指南

> 本文档详细记录了整个 IPCA 商品期货风险模型复现实验的所有步骤、算法细节和参数配置。
> 任何人在不了解项目背景的情况下，按照本文档即可从零完整复现全部实验。

---

## 目录

1. [项目概述与理论背景](#1-项目概述与理论背景)
2. [环境与依赖](#2-环境与依赖)
3. [数据说明](#3-数据说明)
4. [Step 1: 数据预处理](#4-step-1-数据预处理)
5. [Step 2: 因子(特征)构建](#5-step-2-因子特征构建)
6. [Step 3: 特征预处理](#6-step-3-特征预处理)
7. [Step 4: IPCA 模型估计](#7-step-4-ipca-模型估计)
8. [Step 5: 模型检验](#8-step-5-模型检验)
9. [Step 6: 样外验证与可观测因子比较](#9-step-6-样外验证与可观测因子比较)
10. [快速复现命令](#10-快速复现命令)
11. [常见问题与注意事项](#11-常见问题与注意事项)

---

## 1. 项目概述与理论背景

### 1.1 目标

复现论文 *"Commodity Futures Characteristics and Asset Pricing Models"* (Yiyi et al.) 的核心方法，将 **IPCA（Instrumented Principal Component Analysis）** 应用于**中国商品期货市场**。

### 1.2 IPCA 模型

IPCA 是 Kelly, Pruitt & Su (2017/2019) 提出的潜在因子模型。核心模型为：

$$r_{i,t+1} = \alpha_{i,t} + \beta_{i,t}' f_{t+1} + \varepsilon_{i,t+1}$$

其中因子载荷和截距由可观测特征线性决定：

$$\alpha_{i,t} = z_{i,t}' \Gamma_\alpha \quad (\text{unrestricted model})$$
$$\beta_{i,t} = z_{i,t}' \Gamma_\beta$$

- $r_{i,t+1}$: 商品 $i$ 在 $t+1$ 月的**超额收益**（月收益减去无风险利率）
- $z_{i,t}$: $L \times 1$ 的特征向量（在 $t$ 月末观测到的 $L$ 个标准化商品特征）
- $f_{t+1}$: $K \times 1$ 的**潜在因子**（不可观测，需要估计）
- $\Gamma_\beta$: $L \times K$ 的映射矩阵（特征 → 因子载荷）
- $\Gamma_\alpha$: $L \times 1$ 的截距映射（restricted 模型中设为 0）

**Restricted 模型**: 令 $\Gamma_\alpha = 0$，即假设不存在定价误差（alpha），收益完全由因子风险溢价解释。

---

## 2. 环境与依赖

### 2.1 Python 版本

```
Python 3.12.8 (或 3.10+)
```

### 2.2 依赖库

```
numpy>=1.24
pandas>=2.0
scipy>=1.10
scikit-learn>=1.3
statsmodels>=0.14
matplotlib>=3.7
pyarrow>=12.0          # 用于 parquet 文件读写
```

### 2.3 项目结构

```
commodity_ipca/
├── config.py              # 全局配置（路径、参数、特征列表）
├── data_utils.py          # DataManager 数据加载与预处理
├── factor/                # 16 个因子计算脚本
│   ├── __init__.py
│   ├── mom3.py, mom12.py, ctr18.py, ctr36.py    # 动量/反转
│   ├── r52wh.py                                   # 52周高点比
│   ├── ivol.py, skewness.py, max_ret.py, es.py   # 波动率/风险
│   ├── basis.py, basm3.py, basm12.py              # 期限结构
│   ├── betacmkt.py                                # 市场Beta
│   ├── volm.py, opni.py, aliq.py                  # 流动性/交易活跃度
│   └── compute_all.py                             # 批量运行所有因子
├── model/                 # IPCA 模型实现
│   ├── __init__.py
│   ├── ipca.py            # 核心 ALS 估计器
│   ├── train.py           # 训练脚本
│   └── validate.py        # 验证脚本
├── output/
│   ├── factors/           # 16 个 parquet 因子文件
│   └── model/             # 模型训练结果（pkl, csv）
├── report/                # 研究报告
├── 合约日频行情.tsv         # ~705MB, 原始日频行情
├── 合约基础信息.tsv         # 合约元数据
├── 合约代码映射表.tsv       # 合约到品种的映射
└── 无风险利率.tsv           # 国债收益率
```

---

## 3. 数据说明

### 3.1 数据文件

| 文件 | 行数 | 大小 | 描述 |
|------|------|------|------|
| `合约日频行情.tsv` | ~8,000,000 | 705MB | 所有合约日频 OHLC、结算价、成交量、持仓量 |
| `合约基础信息.tsv` | ~11,072 | 3.2MB | 合约元数据（品种、交易所、上市/退市日期等） |
| `合约代码映射表.tsv` | ~125,000 | 3.5MB | 合约代码到品种的映射关系 |
| `无风险利率.tsv` | ~4,900 | 140KB | 国债到期收益率 |

### 3.2 关键字段

**日频行情 (合约日频行情.tsv)**:
| 字段 | 类型 | 含义 |
|------|------|------|
| `TRADE_DATE` | str(YYYYMMDD) | 交易日期 |
| `SYMBOL` | str | 品种代码（如 CU, AL, RB） |
| `CONTRACT` | str | 合约代码（如 CU2401.SHF, CU00.SHF） |
| `FSTYPE` | int | 合约类型: 1=主力, 2=真实, 3=连续 |
| `OPEN/HIGH/LOW/CLOSE` | float | OHLC 价格 |
| `SETTLE` | float | 结算价 |
| `PRESETTLE` | float | 前日结算价 |
| `VOLUME` | float | 成交量（手） |
| `OPEN_INTEREST` | float | 持仓量（手） |

**连续合约命名规则**:
- `XX00.SHF` = 近月（first nearby）连续合约
- `XX01.SHF` = 次近月（second nearby）连续合约
- FSTYPE=3 表示连续合约

**无风险利率 (无风险利率.tsv)**:
- 选取 `RNAME == "1年期国债"` 的 `RT` 字段（年化百分比）
- 数据从 2016-06-13 开始。之前的日期无风险利率填 0

### 3.3 数据覆盖范围

- 时间: 2000年1月 ~ 2026年4月
- 品种数: 约 90 个商品期货品种
- 交易所: 上海期货交易所(SHF), 大连商品交易所(DCE), 郑州商品交易所(CZC), 中国金融期货交易所(CFE), 上海国际能源交易中心(INE), 广州期货交易所(GFE)

---

## 4. Step 1: 数据预处理

### 4.1 日收益率计算

**数据源**: 近月连续合约（FSTYPE=3, nearby=0, 即 XX00 合约）的结算价

**公式**:
$$r_{i,t}^{daily} = \frac{S_{i,t} - S_{i,t-1}}{S_{i,t-1}}$$

其中 $S_{i,t}$ 是品种 $i$ 在第 $t$ 日的结算价（settle）。

**异常值过滤**: 丢弃 $|r_{i,t}^{daily}| \geq 0.20$（日涨跌幅超过 20% 视为数据错误）

**超额收益**:
$$r_{i,t}^{excess,daily} = r_{i,t}^{daily} - r_{f,t}^{daily}$$

其中：
$$r_{f,t}^{daily} = (1 + r_{f,t}^{annual})^{1/252} - 1$$

$r_{f,t}^{annual}$ 为1年期国债年化收益率。

> **注意**: 无风险利率数据从2016年6月才开始，之前的日期 $r_{f,t}^{daily} = 0$。

### 4.2 月收益率聚合

**聚合公式** (由日频累积到月频):
$$r_{i,m}^{monthly} = \prod_{t \in \text{month } m} (1 + r_{i,t}^{daily}) - 1$$

$$r_{i,m}^{excess,monthly} = \prod_{t \in \text{month } m} (1 + r_{i,t}^{excess,daily}) - 1$$

**最低交易日要求**: 每月至少需要 **10 个交易日**，否则该月观测被丢弃。

### 4.3 实现代码

```python
from data_utils import DataManager
dm = DataManager()
daily = dm.get_daily_returns()       # [date, symbol, ret, excess_ret, volume, open_interest, settle]
monthly = dm.get_monthly_returns()   # [year_month, symbol, ret, excess_ret, n_days, volume_avg, oi_avg, last_settle]
```

---

## 5. Step 2: 因子(特征)构建

共实现 16 个商品特征（论文定义 20 个，其中 HPSP、HPHE、BETAUSD、BETAINF 因中国市场数据不可得而缺失）。

每个因子计算完毕后输出为 parquet 文件：`output/factors/<FACTOR_NAME>.parquet`，格式为 `[year_month, symbol, <FACTOR_NAME>]`。

---

### 5.1 动量与反转类

#### MOM3 — 短期动量

**定义**: 过去 3 个月的累计收益（不跳月）

$$\text{MOM3}_{i,t} = \prod_{s=t-3}^{t-1}(1 + r_{i,s}) - 1$$

**实现**:
- 数据: 月频收益 `dm.get_monthly_returns()`
- 计算: 3个月滚动乘积 `rolling(3, min_periods=3).apply(np.prod)`
- 时间对齐: `shift(1)` — 在 $t$ 月使用 $[t-3, t-1]$ 的收益，避免前视偏差

#### MOM12 — 中期动量

**定义**: 月 $t-12$ 到 $t-2$ 的累计收益（跳过最近1个月避免短期反转）

$$\text{MOM12}_{i,t} = \prod_{s=t-12}^{t-2}(1 + r_{i,s}) - 1$$

**实现**:
- 计算: 11个月滚动乘积 `rolling(11, min_periods=11).apply(np.prod)`
- 时间对齐: `shift(2)` — 窗口结束于 $t-2$

#### CTR18 — 18月反转

**定义**: 过去 18 个月的累计收益

$$\text{CTR18}_{i,t} = \prod_{s=t-18}^{t-1}(1 + r_{i,s}) - 1$$

**实现**:
- 计算: 18个月滚动乘积 `rolling(18, min_periods=18).apply(np.prod)`
- 时间对齐: `shift(1)`

#### CTR36 — 36月反转

**定义**: 过去 36 个月的累计收益

$$\text{CTR36}_{i,t} = \prod_{s=t-36}^{t-1}(1 + r_{i,s}) - 1$$

**实现**:
- 计算: 36个月滚动乘积 `rolling(36, min_periods=36).apply(np.prod)`
- 时间对齐: `shift(1)`

---

### 5.2 价格水平类

#### R52WH — 52周高点比

**定义**: 当前结算价与过去 252 个交易日最高结算价的比值

$$\text{R52WH}_{i,t} = \frac{S_{i,t}}{\max_{s \in [t-251, t]} S_{i,s}}$$

**实现**:
- 数据: 近月连续合约日频结算价
- 计算: `rolling(252, min_periods=200).max()` 得到滚动最高价，然后求比值
- 取月末值: 每月取最后一个交易日的值

---

### 5.3 波动率与风险类

#### IVOL — 特异性波动率

**定义**: 过去 252 个交易日内，商品超额收益对等权商品市场收益回归后的残差标准差

$$r_{i,t}^{excess} = \alpha_i + \beta_i \cdot r_{MKT,t} + \varepsilon_{i,t}$$
$$\text{IVOL}_{i,t} = \text{std}(\hat{\varepsilon}_{i,s}), \quad s \in [t-251, t]$$

其中 $r_{MKT,t} = \frac{1}{N_t}\sum_j r_{j,t}^{excess}$ 为等权商品市场收益。

**实现**:
- 数据: 日频超额收益
- 回归: `np.linalg.lstsq()` OLS
- min_periods: 120 天
- 窗口: 最多 252 天（如果数据不足252天但≥120天，仍计算）
- 取月末值

#### SKEWNESS — 收益偏度

**定义**: 过去 252 个交易日的日收益偏度

$$\text{SKEWNESS}_{i,t} = \text{skew}(r_{i,s}), \quad s \in [t-251, t]$$

**实现**:
- 数据: 日频收益
- 计算: `pandas.Series.skew()` 即 Fisher-Pearson 偏度
- `rolling(252, min_periods=120).apply(skew)`
- 取月末值

#### MAX — 最大日收益

**定义**: 当月内最大日收益

$$\text{MAX}_{i,t} = \max_{s \in \text{month } t} r_{i,s}$$

**实现**:
- 数据: 日频收益
- 计算: `groupby(["year_month", "symbol"])["ret"].max()`
- 无滚动窗口，直接按月聚合

#### ES — 期望损失 (Expected Shortfall)

**定义**: 过去 252 个交易日中，最差 5% 日收益的平均值

$$\text{ES}_{i,t} = \frac{1}{\lfloor 0.05 \times N \rfloor} \sum_{s: r_{i,s} \in \text{worst 5\%}} r_{i,s}$$

**实现**:
- 数据: 日频收益
- 计算: 取过去252天的收益排序，取最小的 5%（即 `int(N * 0.05)` 个，至少1个），求平均值
- min_periods: 120 天
- 取月末值

---

### 5.4 期限结构类

#### BASIS — 基差斜率

**定义**: 次近月结算价与近月结算价的比值减1

$$\text{BASIS}_{i,t} = \frac{S_{i,t}^{(1)}}{S_{i,t}^{(0)}} - 1$$

其中 $S^{(0)}$ 为近月连续合约（XX00）结算价，$S^{(1)}$ 为次近月连续合约（XX01）结算价。

**实现**:
- 数据: `dm.get_continuous_quotes(nearby=0)` 和 `dm.get_continuous_quotes(nearby=1)`
- 异常值过滤: 丢弃 $|\text{BASIS}| > 0.5$（过滤数据错误，如 FB 纤维板的次近月结算价跳变）
- 取月末值

> **修复说明**: 原始数据中 FB（纤维板）的次近月合约结算价有异常跳变（如从 91 跳到 1550），导致 BASIS 出现极端值。添加 |BASIS| > 0.5 的过滤器后修复。

#### BASM3 — 3月基差动量

**定义**: 当前 BASIS 与 3 个月前 BASIS 的差

$$\text{BASM3}_{i,t} = \text{BASIS}_{i,t} - \text{BASIS}_{i,t-3}$$

**实现**:
- 依赖: 先计算 BASIS
- 计算: `groupby("symbol")["BASIS"].shift(3)` 得到 3 个月前的 BASIS，然后相减

#### BASM12 — 12月基差动量

**定义**: 当前 BASIS 与 12 个月前 BASIS 的差

$$\text{BASM12}_{i,t} = \text{BASIS}_{i,t} - \text{BASIS}_{i,t-12}$$

**实现**: 同 BASM3 但 `shift(12)`

---

### 5.5 市场敏感度类

#### BETACMKT — 商品市场 Beta

**定义**: 过去 252 个交易日内，商品超额收益对等权商品市场收益的回归斜率

$$r_{i,t}^{excess} = \alpha_i + \beta_i^{CMKT} \cdot r_{MKT,t} + \varepsilon_{i,t}$$
$$\text{BETACMKT}_{i,t} = \hat{\beta}_i^{CMKT}$$

**实现**:
- 数据: 日频超额收益
- 市场收益: $r_{MKT,t} = \text{mean}(r_{j,t}^{excess})$，所有品种等权
- 回归: `np.linalg.lstsq()` OLS，含截距项
- min_periods: 120 天
- 窗口: 最多 252 天
- 取月末值

---

### 5.6 流动性与交易活跃度类

#### VOLM — 成交量动量

**定义**: 当月平均日成交量与过去12个月平均日成交量的对数比

$$\text{VOLM}_{i,t} = \ln\left(\frac{\bar{V}_{i,t}}{\overline{\bar{V}}_{i,[t-12,t-1]}}\right)$$

其中 $\bar{V}_{i,t}$ 为品种 $i$ 在月 $t$ 的日均成交量。

**实现**:
- 数据: 日频成交量（过滤 volume > 0）
- 先聚合为月平均: `groupby(["year_month", "symbol"])["volume"].mean()`
- 12个月滚动平均: `rolling(12, min_periods=12).mean()`
- 最终: `np.log(当月均量 / 12月滚动均量)`

#### OPNI — 持仓量变化

**定义**: 月末到月末的持仓量百分比变化

$$\text{OPNI}_{i,t} = \frac{OI_{i,t} - OI_{i,t-1}}{OI_{i,t-1}}$$

**关键**: $OI_{i,t}$ 是品种 $i$ 在月 $t$ 末所有**真实合约**（FSTYPE=2）持仓量的加总。

**实现**:
- 数据: **不使用**连续合约或主力合约的持仓量（因为合约展期会导致持仓量剧烈跳变）
- 取所有 FSTYPE=2 的真实合约，按 (date, symbol) 分组求 sum
- 取每月最后一个交易日的聚合持仓量
- 百分比变化: `(oi - oi_prev) / oi_prev`
- 截断: `clip(-1, 5)`，避免新上市品种初始持仓量极小导致的极端比率

> **修复说明**: 连续合约的持仓量在合约展期时有巨大跳变（如从 2 跳到 316,256），导致 OPNI 出现不合理的极端值。改用聚合所有真实合约的持仓量后修复。

#### ALIQ — Amihud 非流动性

**定义**: 过去 252 个交易日的平均 Amihud 非流动性比率

$$\text{ALIQ}_{i,t} = \frac{1}{N} \sum_{s=t-251}^{t} \frac{|r_{i,s}|}{V_{i,s}}$$

其中 $V_{i,s}$ 为日成交量（手）。

**实现**:
- 数据: 日频收益和成交量
- 过滤: 排除 volume = 0 的观测
- 日频 illiq 指标: $|r| / V$
- 滚动: `rolling(252, min_periods=120).mean()`
- 取月末值

---

### 5.7 因子计算批量执行

```bash
cd /path/to/commodity_ipca
python factor/compute_all.py
```

此脚本按顺序执行所有 16 个因子的计算，结果写入 `output/factors/`。

---

## 6. Step 3: 特征预处理

在构建 IPCA 面板之前，所有特征按以下流程标准化（参照论文 Section 5.3）：

### 6.1 Winsorize（缩尾处理）

对每个特征在每个月内独立进行：

$$z_{i,t}^{win} = \begin{cases} q_{0.01}(z_t) & \text{if } z_{i,t} < q_{0.01}(z_t) \\ q_{0.99}(z_t) & \text{if } z_{i,t} > q_{0.99}(z_t) \\ z_{i,t} & \text{otherwise} \end{cases}$$

- 百分位: 1% 和 99%（`config.WINSORIZE_PERCENTILE = 0.01`）
- **按月独立处理**（不是全样本 winsorize）

### 6.2 横截面排序标准化 (Cross-Sectional Rank Normalization)

对每个特征在每个月内独立进行百分位排序：

$$z_{i,t}^{rank} = \frac{\text{rank}(z_{i,t}^{win} \text{ among } \{z_{j,t}^{win}\}_{j})}{N_t}$$

- 使用 `pandas.rank(pct=True)`，输出值域 $\in (0, 1]$
- 仅当月内有 >2 个非缺失观测时才计算
- 排序消除了不同因子量纲和分布的差异

### 6.3 特征时序滞后（关键）

IPCA 模型的正确定义是用 $z_{i,t-1}$（$t-1$ 期末已知的特征）预测 $r_{i,t}$（$t$ 期的收益）：

$$r_{i,t} = z_{i,t-1}' \Gamma_\beta f_t + \varepsilon_{i,t}$$

因子文件中，某特征的 `year_month=t` 对应该月末计算的值（如 BASIS、IVOL 用的是当月末价格/波动率）。如果不做滞后直接 merge，则等价于用当月末信息预测当月收益，存在**前视偏差**。

实现中 `get_monthly_panel(lag_chars=True)`（默认）会在每个品种内将所有特征列向后位移1期：

```python
panel = dm.get_monthly_panel(chars=["MOM12", "CTR36", "ES", "IVOL"])
# lag_chars=True 是默认值，自动完成以下操作：
# char_cols = [c for c in panel.columns if c not in ("year_month","symbol","excess_ret",...)]
# panel[char_cols] = panel.groupby("symbol")[char_cols].shift(1)
```

即面板中 `year_month=t` 行的特征值，实际来自 `year_month=t-1`（上月末已知）。

### 6.4 缺失值处理

- 在 winsorize 和 rank 之后，丢弃在 `excess_ret` 或**任何**所选特征中有缺失值的观测
- 这意味着面板是非平衡的（unbalanced panel）

**代码**:
```python
from data_utils import DataManager
dm = DataManager()
panel = dm.get_monthly_panel(chars=["MOM12", "CTR36", "ES", "IVOL"])
panel = dm.preprocess_characteristics(panel, ["MOM12", "CTR36", "ES", "IVOL"])
panel = panel.dropna(subset=["excess_ret", "MOM12", "CTR36", "ES", "IVOL"])
```

---

## 7. Step 4: IPCA 模型估计

### 7.1 ALS（交替最小二乘）算法

IPCA 通过 ALS 迭代估计。将模型合并写成矩阵形式：

$$r_{i,t+1} = z_{i,t}' \Gamma_\beta f_{t+1} + \varepsilon_{i,t+1} \quad (\text{restricted})$$

#### 初始化: PCA on Managed Portfolios

1. 对每个时间 $t$，计算管理组合收益向量:
$$m_t = Z_t' r_t \quad (L \times 1)$$

2. 计算管理组合的二阶矩矩阵:
$$S = \frac{1}{T} \sum_{t=1}^{T} m_t m_t' \quad (L \times L)$$

3. 取 $S$ 的最大 $K$ 个特征值对应的特征向量作为 $\Gamma_\beta$ 的初始值:
$$\Gamma_\beta^{(0)} = [\nu_1, \nu_2, \ldots, \nu_K] \quad (L \times K)$$

#### 迭代步骤

**Step 1**: 给定 $\Gamma_\beta$（和 $\Gamma_\alpha$），对每个时期 $t$ 用横截面 OLS 估计 $f_t$：

$$f_t = \left[(Z_t \Gamma_\beta)' (Z_t \Gamma_\beta) + \lambda I_K\right]^{-1} (Z_t \Gamma_\beta)' \tilde{r}_t$$

其中:
- $\tilde{r}_t = r_t - Z_t \Gamma_\alpha$（restricted 模型中 $\Gamma_\alpha = 0$，所以 $\tilde{r}_t = r_t$）
- $\lambda = 10^{-8}$ 为岭回归正则化参数，保证数值稳定

**Step 2**: 给定 $\{f_t\}_{t=1}^T$，用面板 OLS 联合估计 $\Gamma_\beta$（和 $\Gamma_\alpha$）：

对每个观测 $(i,t)$，构造回归：
$$r_{i,t} = z_{i,t}' \Gamma_\alpha + (z_{i,t} \otimes f_t)' \text{vec}(\Gamma_\beta) + \varepsilon_{i,t}$$

其中 $z_{i,t} \otimes f_t$ 为 Kronecker 积（$L \cdot K \times 1$）。

堆叠所有观测后，用法方程求解：
$$\hat{\theta} = (X'X + \lambda I)^{-1} X'r$$

- Restricted 模型: $\theta = \text{vec}(\Gamma_\beta)$，$X$ 维度 $N_{total} \times (L \cdot K)$
- Unrestricted 模型: $\theta = [\Gamma_\alpha; \text{vec}(\Gamma_\beta)]$，$X$ 维度 $N_{total} \times (L + L \cdot K)$

**Step 3**: SVD 正则化（确保因子正交且方差为1）

$$F = U S V' \quad \text{(SVD)}$$

令:
$$F^{new} = U \cdot S, \quad \Gamma_\beta^{new} = \Gamma_\beta \cdot V$$

然后对每个因子列 $k$:
$$f_k^{new} \leftarrow \frac{f_k^{new}}{\text{std}(f_k^{new})}, \quad \gamma_{\beta,k}^{new} \leftarrow \gamma_{\beta,k}^{new} \cdot \text{std}(f_k)$$

**收敛判据**: $|\Delta R^2| < 10^{-6}$

$$\text{R}^2 = 1 - \frac{\sum_{i,t} (r_{i,t} - \hat{r}_{i,t})^2}{\sum_{i,t} (r_{i,t} - \bar{r})^2}$$

**最大迭代次数**: 1000

### 7.2 超参数一览

| 参数 | 值 | 说明 |
|------|-----|------|
| `n_factors` (K) | 1, 2, 3 | 潜在因子数 |
| `max_iter` | 1000 | 最大 ALS 迭代次数 |
| `tol` | $10^{-6}$ | 收敛阈值 (R² 变化量) |
| `ridge` | $10^{-8}$ | 岭回归正则化系数 |
| `restricted` | True / False | 是否约束 $\Gamma_\alpha = 0$ |

### 7.3 实验配置

#### 实验一: Baseline 特征集

| 项目 | 值 |
|------|-----|
| 特征 | MOM12, CTR36, ES, IVOL (L=4) |
| 因子数 | K = 1, 2, 3 |
| 模型类型 | Restricted + Unrestricted (共 6 个模型) |
| 全样本日期 | 所有可用月份 (约 2003-01 ~ 2026-03) |

#### 实验二: Extended 特征集

| 项目 | 值 |
|------|-----|
| 特征 | MOM12, CTR36, ES, IVOL, ALIQ, BASIS, BASM12 (L=7) |
| 因子数 | K = 3 |
| 模型类型 | Restricted |

### 7.4 R² 计算

**Total R²**: 池化所有观测
$$R^2_{total} = 1 - \frac{\sum_{i,t}(r_{i,t} - \hat{r}_{i,t})^2}{\sum_{i,t}(r_{i,t} - \bar{r})^2}$$

**Predictive R²**: 每期独立去均值后池化
$$R^2_{pred} = 1 - \frac{\sum_t \sum_i (r_{i,t} - \hat{r}_{i,t})^2}{\sum_t \sum_i (r_{i,t} - \bar{r}_t)^2}$$

其中 $\bar{r}_t = \frac{1}{N_t}\sum_i r_{i,t}$。Predictive R² 衡量的是模型解释横截面差异的能力（排除时间序列上的均值效应）。

### 7.5 运行训练

```bash
cd /path/to/commodity_ipca
python -m model.train
```

输出文件:
- `output/model/training_summary.csv` — 6个模型的 R² 汇总
- `output/model/alpha_test.csv` — Gamma_alpha 检验结果
- `output/model/char_significance.csv` — 特征显著性检验
- `output/model/ipca_selected.pkl` — 选定模型 (K=3, restricted) 的完整参数
- `output/model/all_results.pkl` — 所有6个模型的详细结果

---

## 8. Step 5: 模型检验

### 8.1 $\Gamma_\alpha = 0$ 检验

**目的**: 检验 alpha 通道是否显著（即定价误差是否可由特征预测）。

**方法**: 比较同一 K 值下 restricted ($\Gamma_\alpha = 0$) 和 unrestricted ($\Gamma_\alpha \neq 0$) 模型的 R²。

$$\Delta R^2 = R^2_{unrestricted} - R^2_{restricted}$$

**判断标准**: 
- 若 $\Delta R^2 > 0.01$ → 拒绝 $H_0$（alpha 通道显著）
- 若 $\Delta R^2 \leq 0.01$ → 不拒绝 $H_0$（alpha 通道不显著）

> 注: 这是一个启发式标准。原论文中使用 bootstrap 方法构造 p-value。

### 8.2 特征显著性检验 (Leave-One-Out)

**目的**: 评估每个特征对模型解释力的边际贡献。

**方法**: 对于每个特征 $l$:
1. 从特征集中去除特征 $l$
2. 用剩余 $L-1$ 个特征重新训练 IPCA (K=3, restricted)
3. 计算新模型的 $R^2_{-l}$
4. 边际贡献 = $R^2_{full} - R^2_{-l}$

**显著性阈值**: $\Delta R^2 > 0.005$ 视为显著

---

## 9. Step 6: 样外验证与可观测因子比较

### 9.1 两种样外验证方法

#### 方法 A: 单次切分 (Single Split)

| 集合 | 时间范围 |
|------|---------|
| 训练集 | < 2020-01 |
| 测试集 | ≥ 2020-01 |

1. 用训练集数据估计 $\hat{\Gamma}_\beta$
2. 对测试期每个月 $t$，用训练集的 $\hat{\Gamma}_\beta$ + 当月横截面 OLS 估计 $\hat{f}_t^{OOS}$:
$$\hat{f}_t^{OOS} = [(Z_t \hat{\Gamma}_\beta)' (Z_t \hat{\Gamma}_\beta) + \lambda I]^{-1} (Z_t \hat{\Gamma}_\beta)' r_t$$
3. 预测: $\hat{r}_{i,t} = z_{i,t}' \hat{\Gamma}_\beta \hat{f}_t^{OOS}$

```bash
python -m model.validate
```

#### 方法 B: 滚动扩展窗口 Walk-Forward (严格无前视偏差)

对每个预测月 $t$（从训练起始 + min_train_months 之后开始）：

1. 用 $[start, t-1]$ 所有数据重新训练 IPCA，得到 $\hat{\Gamma}_\beta(t)$（每 `step` 个月重新估计一次）
2. 用 $\hat{\Gamma}_\beta(t)$ + 月 $t$ 横截面 OLS 估计 $\hat{f}_t$
3. 预测月 $t$ 的收益，记录残差

| 参数 | 默认值 | 含义 |
|------|--------|------|
| `--min-train` | 60 | 最小训练窗口（月） |
| `--step` | 12 | Γ_β 重新估计频率（月） |
| `--k` | 3 | 潜在因子数 |

```bash
python -m model.walkforward                    # 默认: step=12, min-train=60
python -m model.walkforward --step 1           # 最严格: 每月重新训练（慢）
python -m model.walkforward --step 6           # 每半年重新训练
```

**汇总 R²**:

$$R^2_{WF,total} = 1 - \frac{\sum_{t,i}(r_{i,t} - \hat{r}_{i,t})^2}{\sum_{t,i}(r_{i,t} - \bar{r})^2}$$

$$R^2_{WF,pred} = 1 - \frac{\sum_t \sum_i(r_{i,t} - \hat{r}_{i,t})^2}{\sum_t \sum_i(r_{i,t} - \bar{r}_t)^2}$$

**实验结果 (Baseline K=3, step=12)**:

| 方法 | 评估期 | Total R² | Predictive R² |
|------|--------|---------|--------------|
| 单次切分 | 2020-01 ~ 2026-03 | 0.236 | 0.117 |
| Walk-Forward | 2008-01 ~ 2026-03 | 0.220 | 0.092 |

Walk-Forward 输出文件:
- `output/model/walkforward_results.pkl` — 完整结果
- `output/model/walkforward_monthly_r2.csv` — 逐月 Predictive R² 时间序列
- `output/model/walkforward_gamma_history.csv` — 每次 Γ_β 重估的训练 R²

### 9.3 可观测因子构建

作为 benchmark，构建以下可观测商品风险因子：

#### CMKT (等权商品市场因子)

$$\text{CMKT}_t = \frac{1}{N_t} \sum_{i=1}^{N_t} r_{i,t}^{excess}$$

#### 多空组合因子 (CMOM12, CBASIS, CIVOL)

对每个排序特征（MOM12、BASIS、IVOL），每月进行如下操作:

1. 按该特征值对所有商品排序
2. **多头组合** (Long): 排序最高的 1/3 品种的等权平均超额收益
3. **空头组合** (Short): 排序最低的 1/3 品种的等权平均超额收益
4. **多空收益** = Long - Short

$$\text{CMOM12}_t = \bar{r}_t^{TopMOM12} - \bar{r}_t^{BotMOM12}$$

> 最低分组数量 = max(N/3, 1)

### 9.4 Sharpe Ratio 计算

年化 Sharpe ratio:

$$\text{SR}_{annual} = \frac{\bar{r}_{monthly}}{\sigma_{monthly}} \times \sqrt{12}$$

### 9.5 潜在因子与可观测因子相关性

计算 IPCA 提取的 K 个潜在因子与可观测因子之间的 Pearson 相关系数矩阵。

### 9.6 运行验证

```bash
cd /path/to/commodity_ipca
python -m model.validate
```

输出文件:
- `output/model/validation_results.pkl` — 完整验证结果
- `output/model/observable_factors.csv` — 可观测因子月度时间序列
- `output/model/factor_correlations.csv` — 相关系数矩阵
- `output/model/sharpe_ratios.csv` — Sharpe ratio 汇总

---

## 10. 快速复现命令

```bash
# 0. 确保 Python 环境就绪
pip install numpy pandas scipy scikit-learn statsmodels matplotlib pyarrow

# 1. 计算所有 16 个因子（耗时约 5-10 分钟）
cd /path/to/commodity_ipca
python factor/compute_all.py

# 2. 训练 IPCA 模型（耗时约 2-5 分钟）
python -m model.train

# 3a. 单次切分样外验证（耗时约 2-3 分钟）
python -m model.validate

# 3b. 滚动训练 Walk-Forward 验证（耗时约 2-5 分钟，step=12）
python -m model.walkforward

# 4. 查看结果
cat output/model/training_summary.csv
cat output/model/alpha_test.csv
cat output/model/char_significance.csv
cat output/model/sharpe_ratios.csv
cat output/model/walkforward_monthly_r2.csv

# 5. 日度 IPCA

## 5a. 日度因子计算（真实日度特征）
python -m factor.compute_all_daily        # 计算 16 个日度因子 → output/factors/daily/

## 5b. 日度 IPCA（真实日度特征，推荐）
python -m model.train_daily               # 默认 --char-freq daily
python -m model.walkforward_daily         # 默认 --char-freq daily

## 5c. 日度 IPCA（月度 forward-fill，legacy）
python -m model.train_daily --char-freq monthly
python -m model.walkforward_daily --char-freq monthly

# 6. 查看日度结果
cat output/model/daily/training_summary.csv
cat output/model/daily/walkforward_monthly_r2.csv
```

---

## 11. 常见问题与注意事项

### 11.1 数据文件位置

原始 TSV 数据文件位于项目根目录（不在 `data/` 子目录）。如需修改，编辑 `config.py` 中的 `DATA_DIR`。

### 11.2 无风险利率缺失

2016年6月之前没有无风险利率数据。在此之前，$r_f = 0$，超额收益等于原始收益。这对早期数据的超额收益计算有一定影响，但由于早期商品品种较少且收益幅度较大，影响相对有限。

### 11.3 OPNI 持仓量跳变问题

**绝对不要**使用连续合约（FSTYPE=3）或主力合约（FSTYPE=1）的 OPEN_INTEREST 字段来计算 OPNI。因为合约展期时，持仓量会从旧合约瞬间转移到新合约，导致单一合约的持仓量出现巨大跳变。

正确做法: 对每个品种、每个日期，将所有真实合约（FSTYPE=2）的持仓量加总。

### 11.4 BASIS 数据异常

部分品种（如 FB 纤维板）的次近月连续合约结算价存在数据错误（跳变）。必须过滤 |BASIS| > 0.5 的异常值。

### 11.5 日收益率异常值

日涨跌幅超过 20% 的观测被视为数据错误并丢弃（`abs(ret) < 0.2`）。中国商品期货涨跌停板通常在 ±4% ~ ±10%，20% 是一个宽松的阈值。

### 11.6 ALS 收敛问题

- Unrestricted 模型（尤其是早期品种较少时）可能出现数值溢出警告（`RuntimeWarning: overflow in matmul`）。这是因为部分时期品种数少于参数数，导致法方程病态。岭正则化（$\lambda = 10^{-8}$）能缓解但不完全消除。
- 如果遇到不收敛情况，可以: (1) 增大 `ridge` 到 $10^{-6}$；(2) 增大 `tol`；(3) 检查特征是否有异常分布。

### 11.7 预期复现结果

| 模型 | 总 R² | 预测 R² |
|------|-------|---------|
| Baseline K=3 restricted (全样本，月度) | ~0.265 | ~0.137 |
| Extended K=3 restricted (全样本，月度) | ~0.332 | ~0.199 |
| Baseline K=3 restricted (样外单次切分，月度) | ~0.236 | ~0.117 |
| Baseline K=3 restricted (Walk-Forward，月度) | ~0.220 | ~0.092 |
| Baseline K=3 restricted (全样本，**日度 V1 forward-fill**) | ~0.180 | ~0.099 |
| Baseline K=3 restricted (全样本，**日度 V2 真实日度**) | ~0.178 | ~0.098 |
| Baseline K=3 restricted (样外单次切分，**日度 V2**) | ~0.151 | ~0.151 |
| Baseline K=3 restricted (Walk-Forward，**日度 V2**) | ~0.164 | ~0.164 |

> 注: 由于 ALS 初始化依赖 PCA（特征分解结果可能因 LAPACK 版本略有不同），不同环境下的结果可能存在微小差异，但数量级和趋势应完全一致。
