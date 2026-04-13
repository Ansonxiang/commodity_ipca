# 项目讨论记录

本文档整理当前为止关于“在中国市场复现 IPCA 商品模型”的讨论结论，仅记录研究与规划内容，暂不涉及代码实现。

## 1. 当前目标

目标是在本项目中复现并研究 `IPCA (Instrumented Principal Component Analysis)` 在商品期货市场上的应用，第一阶段聚焦：

- 先理解原始论文的方法论与实验流程
- 先明确最小可复现的数据需求
- 先确定研究计划，不立即 coding

当前默认方向不是一开始做大而全扩展，而是优先做一版“窄版严格复现”，即尽量贴近商品 IPCA 论文的方法设定，把框架迁移到中国商品市场后再讨论扩展。

## 2. 通过 llm-wiki 查询到的内容

### 2.1 已确认的相关资料

通过 `llm-wiki` 与其关联 raw source，确认了以下几类材料：

1. 已编译的综述页
   - `Financial Machine Learning`
   - `Factor Models, Machine Learning, and Asset Pricing`
   - `如何理解动量与反转`

2. raw 目录中已有但尚未整理成专题 wiki 页的笔记/论文
   - `工具主成分分析 (IPCA) 及其应用.md`
   - `深度学习笔记一：工具主成分分析 (IPCA) 核心方法论与理论推导.md`
   - `商品期货风险模型与统计因子模型的应用及有效性研究.md`
   - `Kelly 等 - 2017 - Instrumented Principal Component Analysis.pdf`
   - `Yiyi 等 - Commodity Futures Characteristics and Asset Pricing Models.pdf`

### 2.2 已确认的方法论结论

从现有 wiki 和 raw 材料中已经确认：

- IPCA 的核心是把时变载荷写成由特征驱动的线性映射
  - `beta_{i,t} = z_{i,t}' Gamma_beta + v_{i,t}^beta`
- `alpha` 和 `beta` 都可以写成 characteristics 的函数，但最终是否保留 `alpha` 端要靠检验决定
- IPCA 通过 ALS 交替最小二乘估计 `Gamma` 和 latent factors
- IPCA 相比传统 PCA 的关键优势在于：
  - 允许载荷时变
  - 可处理不平衡面板
  - 参数维度更低
  - 可以检验单个特征对动态 beta 的边际贡献

### 2.3 当前知识库的缺口

现有 wiki 中已有 IPCA 的方法综述和股票市场相关案例，但尚未形成“中国商品市场 IPCA”专题页。因此，后续如果要继续沿用 `llm-wiki` 流程，应优先 ingest：

- `Kelly et al. (2017/2019) IPCA`
- `Commodity Futures Characteristics and Asset Pricing Models`

## 3. 我们已形成的总体计划

在正式 coding 前，研究计划已经收敛为以下顺序：

1. 用现有文献把 IPCA 商品模型的论文流程梳理清楚
2. 明确中国市场复现所需数据与字段
3. 先做最小可复现版本
   - 优先尝试 `K = 3` latent factors
   - 优先使用核心特征 `MOM12 / ES / IVOL`
4. 再扩展到更多商品特征与可观测因子
5. 最后再进入工程实现和回测验证

当前倾向：

- 第一轮先做“严格复现式迁移”
- 不先追求大规模因子库
- 不先追求高频/复杂微观结构扩展

## 4. 数据需求讨论结果

### 4.1 第一轮最小复现必需数据

第一轮只准备支撑 `IPCA + 3个核心特征(MOM12 / ES / IVOL)` 的最小数据集。

#### 必需数据

1. 合约日频行情
   - 字段建议：
     - `trade_date`
     - `symbol`
     - `contract`
     - `open`
     - `high`
     - `low`
     - `close`
     - `settle`
     - `volume`
     - `open_interest`
     - `turnover`
   - 用途：
     - 构建连续合约收益
     - 计算波动率与尾部风险
     - 做活跃度与基础过滤

2. 合约基础信息
   - 字段建议：
     - `symbol`
     - `exchange`
     - `contract_multiplier`
     - `listing_date`
     - `delist_date`
     - `delivery_month`
     - `trading_unit`
   - 用途：
     - 处理上市/退市
     - 处理近月切换
     - 做品种标准化

3. 连续合约映射所需数据
   - 建议保留所有可交易月份合约，不要只给主连
   - 用途：
     - 后续自行定义连续合约拼接规则
     - 避免被数据商主连口径锁死

4. 无风险利率
   - 月频或日频都可以
   - 用途：
     - 将收益率转成超额收益

### 4.2 建议同时准备的数据

1. 第二近月及更多远月合约价格
   - 用途：
     - 未来构造 `basis / term structure / roll yield`

2. 涨跌停板、交易状态、停牌/异常状态
   - 用途：
     - 剔除不可交易日
     - 处理极端异常观测

3. 品种分类标签
   - 如能源、黑色、有色、贵金属、农产品、化工等
   - 用途：
     - 分组稳健性检验

### 4.3 后续扩展可能需要的数据

1. 仓单、库存、现货价、基差数据
   - 用于期限结构与基本面特征

2. 会员持仓、多空持仓、套保压力数据
   - 用于 `hedging pressure / crowding` 类特征

3. 更多微观结构或流动性数据
   - 用于扩展特征库

### 4.4 频率与组织方式建议

- 原始数据优先准备成日频
- 第一轮模型估计先聚合成月频
- 样本组织格式优先用长表
- 推荐主键：
  - `trade_date + contract`
- 额外保留 `symbol` 以支持同品种跨月合约映射

### 4.5 对 `open_interest` 的解释

已讨论并确认：

- `open_interest` 是未平仓量，表示某个时点市场上尚未平仓或交割的合约总数
- 与 `volume` 的区别：
  - `volume` 是成交量，反映当日交易了多少手
  - `open_interest` 是存量，反映市场上还有多少手未了结合约
- 在本项目中的用途：
  - 判断合约活跃度
  - 辅助选主力或连续合约
  - 后续可派生拥挤度/持仓变化类特征

## 5. 原论文的模型构建详细步骤

以下内容对应 `Commodity Futures Characteristics and Asset Pricing Models` 的实际研究顺序。

### 5.1 研究问题

论文要回答的核心问题不是“哪些特征能赚钱”，而是：

- 商品特征对应的收益究竟来自 `alpha`
- 还是来自对潜在风险因子的动态暴露 `beta`

### 5.2 被解释变量

论文研究对象为商品期货合约的月度超额收益：

- 样本大致为 `34` 个商品期货合约
- 时间区间大致为 `1980/01-2022/06`
- 收益数据来自 `GSCI individual commodity total return indices`
- 所有特征都使用预测月 `t` 之前的信息，预测 `t+1` 月收益

### 5.3 特征集合

论文考虑了 `20` 个商品特征：

- `MOM3`
- `MOM12`
- `CTR18`
- `CTR36`
- `R52WH`
- `IVOL`
- `SKEWNESS`
- `MAX`
- `ES`
- `BASIS`
- `HPSP`
- `HPHE`
- `BASM3`
- `BASM12`
- `BETACMKT`
- `BETAUSD`
- `BETAINF`
- `VOLM`
- `OPNI`
- `ALIQ`

其中我们已重点讨论的关键定义如下：

- `MOM12`
  - 用 `t-12` 到 `t-2` 的累计收益计算
- `ES`
  - 用 `t-12` 到 `t-1` 期间最差 `5%` 日收益的均值计算
- `IVOL`
  - 用基准模型残差的标准差计算
- `BASIS`
  - 第二近月期货价格 / 第一近月期货价格 - 1

论文对特征做了如下预处理：

- winsorize
- 每月横截面标准化排名，以降低异常值影响

### 5.4 IPCA 模型设定

论文的核心模型为：

- `r_{i,t+1} = alpha_{i,t} + beta_{i,t}' f_{t+1} + epsilon_{i,t+1}`
- `alpha_{i,t} = z_{i,t}' Gamma_alpha + v_{i,t}^alpha`
- `beta_{i,t} = z_{i,t}' Gamma_beta + v_{i,t}^beta`

含义：

- `f_{t+1}` 是潜在因子
- `Gamma_beta` 把商品特征映射到动态风险暴露
- `Gamma_alpha` 检验商品特征是否还解释错定价

### 5.5 两类模型版本

论文先同时估计两类模型：

1. restricted 模型
   - `Gamma_alpha = 0`
   - 特征只作用于 beta

2. unrestricted 模型
   - `Gamma_alpha != 0`
   - 特征同时作用于 alpha 和 beta

这样做是为了先检验“alpha 通道是否存在”。

### 5.6 参数估计方法

论文采用 ALS 交替最小二乘估计：

1. 给定 `Gamma_beta`，逐月横截面回归，估计 latent factors `f_{t+1}`
2. 给定 `f_{t+1}`，利用整段面板回归更新 `Gamma_beta`
3. 如果是 unrestricted 模型，还会同时估计 `Gamma_alpha`
4. 反复迭代直到收敛

ALS 的优点：

- 可处理不平衡面板
- 允许动态 beta
- 估计高效

### 5.7 先确定 latent factor 数量 `K`

论文不是先固定 `K`，而是先测试：

- `K = 1`
- `K = 2`
- `K = 3`

由于早期商品数量有限，baseline 模型不放太多特征。

baseline 四特征版本：

- `Z = (MOM12, CTR36, ES, IVOL)`

扩展七特征版本：

- `Z = (MOM12, CTR36, ES, IVOL, ALIQ, BASIS, BASM12)`

### 5.8 先检验 `Gamma_alpha = 0`

作者用 bootstrap 的 Wald-like 统计量检验：

- 原假设：`Gamma_alpha = 0`
- 备择假设：`Gamma_alpha != 0`

主要结论：

- 当 `K = 1` 时，往往拒绝 `Gamma_alpha = 0`
- 当 `K = 2` 或 `K = 3` 时，不能拒绝 `Gamma_alpha = 0`
- 因此论文后续聚焦：
  - `K = 3`
  - restricted IPCA

结论解释：

- 商品特征对收益的作用主要走 beta 通道
- 而不是通过 alpha 错定价通道

### 5.9 再检验单个特征的边际贡献

在确定 `K = 3` 和 `Gamma_alpha = 0` 之后，论文开始逐个检验特征对应的 `Gamma_beta` 行是否显著。

做法：

- 采用 bootstrap Wald 检验
- 检验某一特征在控制其他特征后，是否仍显著影响 latent-factor betas

论文结论：

- 显著的核心特征只有：
  - `MOM12`
  - `ES`
  - `IVOL`
- 在控制这三个之后，其余 17 个特征不再显著

### 5.10 构造 observable factor benchmarks

论文同时构造了 `6` 个可观测商品风险因子，用作 benchmark：

- `CMKT`
- `CMOM12`
- `CBASIS`
- `CHP`
- `CBASM12`
- `CIVOL`

并比较以下模型：

1. 只有 observable factors，且 beta 固定
2. 只有 observable factors，beta 随特征时变
3. 只有 latent IPCA factors
4. latent + observable 的联合模型

### 5.11 联合模型

论文进一步考虑：

- latent factors `f_{t+1}`
- observable factors `g_{t+1}`

同时进入模型，并允许 observable factor betas 也由 characteristics 驱动。

这一步的目的不是替代 IPCA，而是检验：

- latent factors 是否已经吸收了 observable factors 的信息
- observable factors 是否还有增量解释力

### 5.12 spanning tests

论文最后做双向 spanning tests：

1. latent factors 是否可被 observable factors 张成
2. observable factors 是否可被 latent factors 张成

结论：

- latent factors 基本上能被 observable factors span
- 但 observable factors 里的部分内容，特别是：
  - `CHP`
  - `CBASM12`
  不能完全被 latent factors span

这说明商品市场中的某些套保压力和期限结构信息具有独立增量价值。

### 5.13 经济意义检验

论文不仅比较统计解释力，还比较因子组合的 Sharpe ratio。

结论方向：

- `3 latent factors + 6 observable factors` 的联合模型最强
- 说明模型不仅能解释个体收益，也有经济上的组合价值

## 6. 我们对论文流程的执行化理解

截至目前，我们已经把原论文的流程抽象为以下 6 步：

1. 准备月频收益和特征面板
2. 用小规模 baseline 特征集估计 IPCA，扫描 `K = 1, 2, 3`
3. 用 bootstrap 检验 `Gamma_alpha = 0`
4. 固定 `K = 3` 和 restricted IPCA 后，逐个检验特征边际贡献
5. 构造 observable factor benchmarks，并与 IPCA 做解释力比较
6. 做联合模型、spanning test 和 Sharpe test，判断增量经济价值

## 7. 已形成的当前结论

到目前为止，本项目在研究层面已基本达成以下共识：

- 先不 coding
- 先不做中国市场扩展假设
- 先按论文流程理解和拆解原模型
- 第一轮最小复现，优先围绕：
  - `K = 3`
  - `MOM12 / ES / IVOL`
- 数据准备优先级高于实现
- 数据应尽量保留全合约而非仅主连
- 原始频率优先日频，第一轮估计可聚合到月频

## 8. 后续建议的下一步

当前最合理的后续动作是：

1. 把数据表结构正式列出来
2. 确定中国市场品种池
3. 确定连续合约规则
4. 明确每个特征在中国市场上的可计算定义
5. 再写“可执行复现 checklist”
6. 最后才进入 coding

