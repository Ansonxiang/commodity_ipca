# 日度 IPCA 模型结果

## 1. 方法论

本报告包含两种日度 IPCA 方案的完整结果：

| 方案 | 特征频率 | 说明 |
|------|---------|------|
| **V1** (legacy) | 月度 forward-fill | 月度特征滞后1月，月内每个交易日共享 |
| **V2** (推荐) | 真实日度 | 16 个特征全部在日度计算，滞后1个交易日 |

### 1.1 V1: 月度特征 + 日度收益

采用 Kelly, Pruitt & Su (2019) 标准方法：

$$r_{i,d} = z_{i,t-1}' \Gamma_\beta f_d + \varepsilon_{i,d} \quad \text{where } d \in \text{month } t$$

### 1.2 V2: 真实日度特征 + 日度收益 (推荐)

所有 16 个特征在**每个交易日**重新计算，使用相应的交易日窗口：

$$r_{i,d} = z_{i,d-1}' \Gamma_\beta f_d + \varepsilon_{i,d}$$

窗口映射（月 → 交易日）:
- 1月 → 22日, 3月 → 63日, 12月 → 252日, 18月 → 378日, 36月 → 756日

| 因子 | 日度窗口 | 计算方式 |
|------|---------|---------|
| MOM3 | 63日累计收益 | 无内置shift |
| MOM12 | 252日累计收益 | shift(22)跳过近1月 |
| CTR18/36 | 378/756日累计收益 | 无shift |
| R52WH | 252日滚动最高 | 当前价/最高价 |
| IVOL | 132日滚动回归残差波动 | 向量化rolling |
| BETACMKT | 132日滚动beta | 向量化rolling |
| SKEWNESS | 132日滚动偏度 | rolling(132).skew() |
| MAX | 22日滚动最大日收益 | rolling(22).max() |
| ES | 132日窗口5%VaR期望损失 | np.partition |
| BASIS | 即时 (近-远)/远 | 无window |
| BASM3/12 | shift(63)/shift(252) of BASIS | 衡量基差变化 |
| VOLM | log(22日/252日均量) | 短/长均值比 |
| OPNI | 22日OI变化 | 聚合真实合约OI |
| ALIQ | 132日|ret|/volume均值 | Amihud非流动性 |

### 1.3 面板规模

| 指标 | 月度 | 日度 V1 | 日度 V2 |
|------|:--:|:--:|:--:|
| 总观测数 | ~11,000 | 164,410 | **175,578** |
| 时间截面数 | ~278 月 | 5,623 日 | **5,775 日** |
| 品种数 | 70 | 70 | **77** |
| 特征集 | Baseline 4 | Baseline 4 | Baseline 4 |

---

## 2. 全样本训练结果

### 2.1 V2 (日度特征) vs V1 (月度 forward-fill)

| K | 模型 | V2 日度 Total R² | V2 Pred R² | V1 日度 Total R² | V1 Pred R² | 月度 Total R² |
|---|------|:--:|:--:|:--:|:--:|:--:|
| 1 | Restricted | 0.1019 | 0.0149 | 0.1018 | 0.0130 | 0.1649 |
| 2 | Restricted | 0.1453 | 0.0625 | 0.1460 | 0.0616 | 0.2211 |
| **3** | **Restricted** | **0.1779** | **0.0982** | **0.1798** | **0.0987** | **0.2647** |
| 3 | Unrestricted | 0.1779 | 0.0982 | 0.1798 | 0.0987 | 0.2651 |

**发现**:
- V2 (日度特征) 与 V1 (月度 forward-fill) 的 R² 非常接近
- K=3 restricted 仍是最优选择
- 日度 R² 约为月度的 65-70%，符合预期（日度噪声更大）
- V2 的信息更新更及时，但当前 baseline 4 chars 多为中低频信号，因此差异不大
- 随着加入高频特征（如 MAX, VOLM），V2 的优势预计会更明显

### 2.2 Γ_alpha = 0 检验

| K | ΔR² (unrestricted - restricted) | 结论 |
|---|:--:|------|
| 1 | 0.0001 | 不拒绝 H₀ |
| 2 | <0.0001 | 不拒绝 H₀ |
| 3 | <0.0001 | 不拒绝 H₀ |

与月度结论一致：alpha 通道不显著，特征通过 beta 通道影响收益。

---

## 3. 样外评估

### 3.1 单次切分 (train < 2020, test ≥ 2020)

| 指标 | V2 日度 | V1 日度 | 月度 |
|------|:--:|:--:|:--:|
| 训练集观测 | 86,622 | 79,106 | ~5,800 |
| 测试集观测 | 88,956 | 85,304 | ~2,400 |
| 测试集天数 | 1,518 日 | 1,511 日 | 74 月 |
| 样内 Total R² | 0.210 | 0.216 | 0.265 |
| **样外 Total R²** | **0.151** | **0.150** | **0.236** |
| **样外 Predictive R²** | **0.151** | **0.150** | **0.117** |

### 3.2 Walk-Forward (扩展窗口)

| 指标 | V2 日度 | V1 日度 | 月度 |
|------|:--:|:--:|:--:|
| 预测月份数 | 226 | 218 | 218 |
| 预测交易日 | 4,564 | 4,410 | — |
| 预测观测数 | 168,912 | 157,742 | 7,812 |
| **WF Total R²** | **0.164** | **0.164** | **0.220** |
| **WF Predictive R²** | **0.164** | **0.164** | **0.092** |
| Γ_β 重估次数 | 19 | 19 | 19 |
| IS R² 范围 | 0.176 – 0.671 | 0.178 – 0.680 | 0.246 – 0.743 |

**发现**:
- V2 日度 Walk-Forward R² (0.164) 与 V1 完全一致，说明在 baseline 4 特征上两种方法等效
- V2 比 V1 多覆盖 8 个月、154 天、11,170 条观测，因为日度特征可以更早生成
- 日度 Predictive R² (0.164) **高于**月度 (0.092)，因为日度收益均值更接近零

### 3.3 全方法对比总表

| 方法 | 特征频率 | Total R² | Predictive R² |
|------|---------|:--:|:--:|
| 全样本 | 月度 | 0.265 | 0.137 |
| 全样本 | 日度 V1 (forward-fill) | 0.180 | 0.099 |
| 全样本 | **日度 V2 (真实日度)** | **0.178** | **0.098** |
| 单次切分 | 月度 | 0.236 | 0.117 |
| 单次切分 | 日度 V1 | 0.150 | 0.150 |
| 单次切分 | **日度 V2** | **0.151** | **0.151** |
| Walk-Forward | 月度 | 0.220 | 0.092 |
| Walk-Forward | 日度 V1 | 0.164 | 0.164 |
| Walk-Forward | **日度 V2** | **0.164** | **0.164** |

---

## 4. 日度因子时间序列

日度 IPCA 产出 K=3 个每日潜在因子 $f_d$，可用于：
- 日频风险监控
- 日频因子收益归因
- 高频交易信号

因子文件保存在 `output/model/daily/ipca_daily_selected.pkl`。

---

## 5. 运行命令

```bash
# ── V2: 真实日度特征（推荐） ──

# Step 1: 计算 16 个日度因子
python -m factor.compute_all_daily

# Step 2: 训练 (默认 --char-freq daily)
python -m model.train_daily
python -m model.train_daily --chars extended
python -m model.train_daily --chars all

# Step 3: Walk-Forward 验证
python -m model.walkforward_daily
python -m model.walkforward_daily --chars extended

# ── V1: 月度 forward-fill（legacy） ──

python -m model.train_daily --char-freq monthly
python -m model.walkforward_daily --char-freq monthly

# ── 自定义参数 ──
python -m model.walkforward_daily --step 6 --k 3 --min-train 60
```

---

## 6. 结论

1. **日度 IPCA 有效**: 两种方案均在中国商品市场有效，日度 Total R² ≈ 18%（全样本），WF R² ≈ 16%
2. **V2 ≈ V1 (baseline)**: 在 baseline 4 特征（MOM12, CTR36, ES, IVOL）上两种方法等效，因为这些本身是中低频信号
3. **V2 框架更优**: V2 提供了真正的日度更新特征框架，为高频特征（MAX, VOLM, OPNI）的日度更新奠定基础
4. **R² 衰减合理**: 日度 R² 约为月度的 65-70%，主要受日内噪声影响
5. **Γ_alpha ≈ 0**: 与月度结论完全一致
6. **样外稳健**: Walk-Forward R² 与单次切分接近，Γ_β 稳定
7. **应用价值**: 日度因子可用于实时风险管理和交易信号生成
