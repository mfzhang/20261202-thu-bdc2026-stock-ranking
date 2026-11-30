# 代码说明

## 环境配置

- Python 3.12
- PyTorch 2.x（CUDA 可用时走 GPU，否则回退 CPU）
- 主要依赖：torch / pandas / numpy / TA-Lib / scikit-learn / joblib / tensorboardX
- 推理单机内存占用约 4–6 GB，训练在 i7-13650H + 4060 8GB 显存下可跑

## 数据

- 来源：baostock 平台（http://baostock.com）公开沪深 300 成分股后复权历史行情。原始字段：股票代码、日期、开高低收、成交量、成交额、换手率、涨跌幅等。
- 覆盖区间：约 2015 年至 2026 年 4 月，清洗后保留 319 只在样本期内持续交易的成分股。
- 自有数据存放位置（镜像内**非挂载目录**，不会被 compose 覆盖）：
  - `/app/model/data/train.csv`  MD5: `320EB22971C7E40C021D13E29E72B8DC`
  - `/app/model/data/test.csv`   MD5: `EFD95E2C7E8D9362B13D088DD156E016`
- 训练与推理代码的默认 `data_path` 均指向 `/app/model/data/`，官方最终 `/app/data/` 挂载目录即使只有 `stock_data/` 也不影响。

## 预训练模型

未使用任何外部预训练权重，模型从随机初始化开始训练。模型文件均放在镜像内 `/app/model/60_158+39/` 非挂载目录：

- `best_model.pth`：各 fold 滚动验证后选出的最优权重
- `scaler.pkl`：训练时拟合的截面特征标准化器
- `config.json`：当前训练配置快照（含随机种子、路径、超参数）
- `active_factors.json`：训练实际使用的 197 个因子名 + 元信息指纹
- `best_strategy.json`：回测选出的最终选股策略（`softmax_top3`，τ=0.6）
- `stock_industry_idx.npy`：股票 → 行业索引映射
- `prior_graph_adj.npy`：行业 + 收益相关性合成的先验图

## 算法

### 整体思路

按排序学习（Learning to Rank）框架做截面选股：

1. 对每日截面把选股视为排序问题，模型对每只股票输出一个"未来 5 日开盘收益排序分数"。
2. 特征工程：158 个常见 Alpha 因子 + 39 个技术指标，合计 197 维；截面做行业中性化。
3. 模型：StockTransformer，同时做单股票 60 日序列编码与同日股票间关联建模。
4. 损失：ListNet + Pairwise RankNet + LambdaNDCG + IC 正则 + 波动率辅助任务加权组合。
5. 预测：5 次 TTA 取平均得到模型分数；再从 Top 200 候选池中用 5 日动量 / 1 日动量 / 换手率三因子做百分位重排，与模型分数按 α=0.25 / 0.75 融合。
6. 最终组合：排名前 3 只股票，温度 τ=0.6 的 Softmax 归一化分配权重，权重和 = 1。

### 方法的创新点

1. 三尺度卷积分支：1–3 日、5–10 日、20–60 日分别捕获短/中/长动量形态，后续单层 Transformer Encoder 再做跨尺度融合。
2. 股票间注意力 + 双先验图约束：同一截面的 Cross-Stock Attention 同时叠加"行业归属先验"与"历史收益相关性先验"，并引入行业虚拟股聚合行业内信息。
3. Market Gating 市场状态门控：当日全市场涨跌幅 / 换手率 / 涨跌停数量等整体指标经 MLP 生成门控向量，逐通道缩放截面特征。
4. 多任务：排序主任务 + 波动率辅助头。波动率头不参与选股，但共享编码层，训练时等价对表征添加额外正则。
5. TTA + 三因子百分位重排：缓解单模型尾部波动；三因子重排聚焦 Top 200，不改动前 95% 候选顺序。

### 网络结构

- 输入：`[N_stocks, T=60, F=197]`
- 三尺度卷积分支：
  - 短尺度：Conv1d(197→64, k=3, dilation=1)
  - 中尺度：Conv1d(197→64, k=5, dilation=2)
  - 长尺度：Conv1d(197→64, k=10, dilation=4)
  - 三支拼接后线性映射到 d_model=64，加正弦位置编码
- 单层 Transformer Encoder（单股票时序方向）：nhead=2，dim_feedforward=128，PreLN
- 单层 Cross-Stock Attention（截面方向）：Q/K/V 均来自同日各股票编码，先验图邻接作为 attention bias；并行一个 64 维"行业虚拟股"做读-写-回写
- Market Gating：市场指标（7 维）→ MLP(7→32→64) → sigmoid 门控 × 各股票编码
- 输出头：
  - 排序头：两层 MLP(64→32→1) + Sigmoid（0–1 区间排序分数）
  - 波动率辅助头：两层 MLP(64→32→1)，预测 log(realized_vol_5d)

### 损失函数

组合损失 `PortfolioOptimizationLoss`，各权重已在训练配置中固定：

```
L_total = 0.8 * L_ListNet
        + 0.5 * L_PairwiseRankNet
        + 5.0 * L_LambdaNDCG
        + 0.4 * L_ICReg
        + 0.2 * L_VolAux
```

- ListNet（Listwise）：把截面标签做 softmax 转成分布，最小化与模型分数分布的 CE。
- Pairwise RankNet：对截面头部 10% × 其余股票的 pair 构造二分类 BCE，头部对的顺序权重更大。
- LambdaNDCG：按 ΔNDCG 加权的 pairwise gradient 近似，直接优化 Top-40 NDCG。
- IC 正则：Spearman 秩相关系数的相反数，拉进分数与真实收益的单调性。
- 波动率辅助：预测值与未来 5 日已实现波动率的 Huber 损失，仅在训练期生效。

### 数据扩增

- 特征噪声注入：p=0.7，对各特征加 σ=0.03 的高斯噪声（按截面 z-score 尺度）。
- 时间轴随机裁剪：从原始 T>60 的样本中随机截取一段长度 ≥ 0.7·T 的子序列，左端用零 padding 补齐到 T=60。
- 标签处理：标签是未来 5 日开盘收益；在截面内做行业中性化（行业内 rank）、5×MAD 去极值，再 z-score 标准化。

### 模型集成

- 单模型为主：最终提交只用一个 `best_model.pth`，不做 snapshot 或多模型加权。
- 权重稳定：
  - EMA：decay=0.9995，epoch 5 起累积
  - SWA：epoch 25 起在 5 个余弦退火波谷采权重做平均，最终以 SWA 权重覆盖 best_model.pth
- TTA：推理时对同一输入重复 5 次 σ=0.015 高斯噪声，取 5 次排序分数的平均 → 等价于最小化。

### 算法的其他细节

- 优化器：AdamW，lr=4e-6，weight_decay=3e-4，grad_clip=5.0
- 学习率：6 epoch linear warmup + 余弦退火（min_lr_ratio=0.15），总 epoch=50
- 正则：Dropout=0.3，Attention Dropout=0.25，Drop Path=0.2，label_smoothing=0.12
- AMP 混合精度：开启（训练与推理都用）
- 随机种子：全程 seed=42，包含 random / numpy / torch / torch.cuda，并关闭 CuDNN benchmark。
- 早停：监控验证集 `rank_ic_mean`，patience=10，min_delta=1e-5。
- 数据装载：序列长度 60，batch_size=4，每 epoch 最多 100 步加速。

## 训练流程

入口：`/app/code/src/train.py`，启动脚本 `/app/train.sh`（`python code/src/train.py`）。

1. seed=42 固定 random / numpy / torch / CUDA，切换 deterministic 模式。
2. 读取配置：默认 `config['data_path']=/app/model/data/`，`output_dir=/app/model/60_158+39/`。
3. 从 `/app/model/data/train.csv` 读入行情；按股票代码 / 日期排序；清理 NaN 与非法值。
4. 特征工程：158 Alpha + 39 技术指标 + 行业截面相对强弱 + 市场情绪特征，合计 197 维；同步写因子快照与指纹。
5. 标签：未来 5 日开盘收益；行业中性化 / 5×MAD / z-score。
6. 6 个 fold 滚动构造样本（约按日期按月切，每 fold 验证集 ≥ 6 个月）。padding 到相同截面股票维度，生成行业与收益相关性先验图。
7. StockTransformer 初始化，按组合损失 + 优化器设置训练 50 epoch，早停监控 rank_ic_mean。
8. EMA（epoch 5 起 + SWA epoch 25 起 5 个周期平均）覆盖 best_model.pth；
9. 在 6 个滚动窗口分别计算 equal_top3 / softmax_top3 / equal_top5 / softmax_top5 四套组合，取区间收益与回撤最优的策略写入 `best_strategy.json`。
10. 同步把 scaler、config、因子快照、先验图、行业索引等写进 output_dir。

## 推理流程

入口：`/app/code/src/test.py`，主逻辑在 `predict.py`；启动脚本 `/app/test.sh`（`cd /app && python /app/code/src/test.py`）。

1. seed=42 固定。
2. 从 `/app/model/60_158+39/` 加载 best_model.pth / scaler.pkl / config.json / active_factors.json / best_strategy.json / 先验图 / 行业索引。
3. 读取 `/app/model/data/test.csv` + `/app/model/data/train.csv`（需要最近 60 交易日做窗口），同样执行与训练一致的特征工程（197 维 + 截面行业中性化）。
4. 构造最近 60 交易日 × 股票截面的推理样本（padding 对齐维度）。
5. 执行 5 次 TTA：每次注入 σ=0.015 噪声，取 5 次排序分数的平均值。
6. Top 200 候选池重排：按百分位方式组合 f_ret_5d（5 日动量 0.35）/ f_ret_1d（1 日动量 0.25）/ 换手率（0.40），再与模型分数按 α=0.25 / 0.75 融合。
7. 按 best_strategy.json（softmax_top3, top_k=3, τ=0.6）：
   - s_i 为前 3 只的最终合成分数
   - w_i = exp(s_i / 0.6) / Σ_j exp(s_j / 0.6)
8. 写入 `/app/output/result.csv`：表头 `stock_id,weight`，3 行，降序，3 权重和 = 1。
9. 附加文件：`/app/output/prediction_scores.csv` 留档（全股票的模型分数、重排后分数）。

## 选股策略说明

- 策略挑选方式：在 2025-10 到 2026-07 的 6 个滚动回测窗口中，对 equal_top3 / softmax_top3 / equal_top5 / softmax_top5 四套组合统计累计收益与最大回撤。
- 最终策略：**softmax_top3**
  - 选股数量：排名前 3
  - 权重：Softmax 归一化，温度 τ=0.6
  - 后处理：Top200 候选池 + 三因子百分位重排（因子权重 [0.35, 0.25, 0.40]，α=0.25 融合模型分数）

## 其他注意事项

1. 自有数据与模型均放在 `/app/model/` 下，`/app/data`、`/app/output`、`/app/temp` 三个目录在官方 compose 中都会被挂载覆盖，不要把任何需要持久化的文件放进去。
2. 训练与推理代码默认均读 `/app/model/data/`，不依赖官方挂载目录；若要使用官方 stock_data，需自行在代码中切分训练 / 验证集（本次提交未启用该路径）。
3. 随机种子已固定为 42；同一份权重在相同输入下的结果可复现；因 TTA 与浮点运算可能出现 10⁻⁵ 级别的权重尾差，但股票排名和前 3 名顺序稳定。
4. 镜像默认 CMD 为 `sleep infinity`，由 compose 的 `command` 字段显式指定训练或预测入口启动。
