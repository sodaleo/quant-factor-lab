# quant-factor-lab

一个从零实现的多因子选股研究流水线：数据 → 因子构造 → 横截面预处理 → IC 检验 → 多因子合成 → 样本外多空回测 → 绩效交付。

> **重要说明**：项目默认使用可复现的合成面板数据，目的是让整条研究链路可以**零依赖、离线一键运行**，用来展示工程与研究规范。合成数据里的收益带有刻意植入的 alpha，**不代表任何真实市场结论**。做真实研究时请按文末「接入真实数据」替换数据层。

## 为什么做这个项目

量化研究岗看重的不是「跑出一个漂亮收益曲线」，而是：能不能**规范地验证一个假设**、有没有**防未来函数 / 防过拟合意识**、代码是否**模块化可复现**。这个项目把这些能力压缩成一个可展示的作品。

## 核心特性

- **零第三方依赖**：仅用 Python 标准库，`python main.py` 即可跑通全流程
- **严格防未来函数**：`t` 日因子只用 `t` 日及之前的收盘价与财务数据，目标收益取 `t+1` 日；单元测试专门校验「篡改未来价格不改变过去因子」
- **横截面预处理**：分位数去极值、z-score 标准化、行业中性化、市值正交化
- **单因子检验**：Spearman IC / ICIR / t 统计量 / IC 胜率
- **样本外验证**：前 60% 交易日估计因子权重，后 40% 完全隔离做 out-of-sample 回测
- **真实交易摩擦**：每日调仓、显式计算换手率与双边交易成本（默认单边 10 bps）
- **单元测试**：6 个测试覆盖数据卫生、无未来函数、中性化与回测逻辑

## 目录结构

```
quant-factor-lab/
├── main.py                  # 一键运行入口（支持 --panel 接入真实数据）
├── fetch_tushare.py         # Tushare Pro 数据抓取与 point-in-time 对齐
├── src/
│   ├── data.py              # 合成面板数据（替换成真实数据只需改这里）
│   ├── factors.py           # 动量 / 价值 / 低波 / 质量 / 市值
│   ├── preprocess.py        # 去极值、标准化、行业与市值中性化
│   ├── evaluation.py        # IC、分组收益、绩效指标
│   └── backtest.py          # 多空分位组合回测与换手成本
├── tests/
│   └── test_pipeline.py     # 单元测试
├── results/                 # 运行输出（已加入 .gitignore）
│   ├── factor_ic.csv
│   ├── oos_nav.csv
│   └── equity_curve.svg
├── requirements.txt
├── LICENSE
└── README.md
```

## 快速开始

```bash
# 1. 克隆
git clone https://github.com/<你的用户名>/quant-factor-lab.git
cd quant-factor-lab

# 2. 运行（Python 3.9+，无需 pip install）
python main.py

# 3. 跑单元测试
python -m unittest discover -s tests -v
```

## 示例输出（合成数据，仅作流程演示）

```
Panel: 300 stocks x 251 dates | IS/OOS split: 2023-07-31
momentum    IS mean IC=-0.0000  ICIR=-0.00  t=-0.00
value       IS mean IC=+0.0059  ICIR=+0.10  t=+1.17
low_vol     IS mean IC=+0.0005  ICIR=+0.01  t=+0.10
quality     IS mean IC=+0.0195  ICIR=+0.32  t=+3.94
size        IS mean IC=-0.0126  ICIR=-0.24  t=-2.89

[Out-of-sample] net Sharpe=2.89, ann=17.26%, maxDD=-3.79%, turnover=1.6%
```

结果文件：`results/factor_ic.csv`、`results/oos_nav.csv`、`results/equity_curve.svg`。

## 研究方法对应

| 阶段 | 实现位置 |
|---|---|
| 选题与假设 | `FACTOR_COLS` 定义 5 类经典因子 |
| 数据获取 | `src/data.py:make_synthetic_panel` |
| 清洗与中性化 | `src/preprocess.py:neutralize` |
| 因子构造 | `src/factors.py:compute_factors` |
| 单因子检验 | `src/evaluation.py:ic_summary` |
| 多因子合成 | `main.py:add_composite`（样本内 IC 加权） |
| 回测与风控 | `src/backtest.py:long_short_backtest` |
| 结果交付 | `results/` 下的 CSV 与净值曲线 |

## 接入真实数据（Tushare Pro）

```bash
pip install tushare pandas
$env:TUSHARE_TOKEN="你的token"       # 或写入本地 token.txt（已 gitignore）
# 低积分 token（仅 daily 可高频调用）：先跑 light 模式做动量+低波
python fetch_tushare.py --start 20240101 --end 20241231 --light
python main.py --panel data/panel.csv
# 5000 积分以上 token：跑完整 5 因子
python fetch_tushare.py --start 20200101 --end 20251231
python main.py --panel data/panel.csv
```

`fetch_tushare.py` 会按 token 权限**自动降级**（缺 `daily_basic`/`adj_factor`/财报/停牌接口时跳过对应因子并提示），并把每日响应缓存到 `data/cache/` 避免重复消耗调用配额。`--max-days N` 可先小样本试跑；`main.py` 对短面板会自动缩小动量/波动窗口。

`fetch_tushare.py` 使用的接口与对应因子：

| Tushare 接口 | 关键字段 | 用途 | 积分门槛 |
|---|---|---|---|
| `daily` | `close, pct_chg, amount` | 收盘价、除权日收益、成交额 | 120 起 |
| `adj_factor` | `adj_factor` | 后复权价 `close * adj_factor` | 2000 起 |
| `daily_basic` | `pe_ttm, total_mv, limit_status` | 价值 `1/PE`、市值、涨跌停状态 | 2000 起 |
| `fina_indicator_vip` | `roe_waa, ann_date` | 质量因子（按公告日 PIT 对齐） | 5000 |
| `stock_basic` | `industry, name, list_date` | 行业中性化、ST/次新过滤 | 低门槛 |
| `suspend_d` | `suspend_type` | 停牌不可成交标记 | 2000 起 |
| `trade_cal` | `cal_date, is_open` | 交易日历 | 低门槛 |

数据文件 `data/panel.csv` 与 `token.txt` 均已加入 `.gitignore`，不会上传到 GitHub。高校师生可向 Tushare 申请免费 2000/5000 积分权限。

### 真实数据实证结果（2024 年，动量 + 低波）

完整分析与归因见 **[docs/real_data_2024.md](docs/real_data_2024.md)**，净值曲线与 IC 表归档在 `results/real_2024/`。摘要：5,433 只股票 × 242 日、129 万行；样本内低波 IC = +0.0488（t = 2.32），净夏普 0.50；样本外撞上 2024 年 9 月底急涨行情，风格反转导致净夏普 -1.02。该结果如实展示了单因子在多市场状态（regime）下的失效风险，而非挑选漂亮曲线。

后续进阶：
1. 把 `tradable` 标记接入 `backtest.py`，过滤停牌 / 涨跌停 / ST / 次新。
2. 增加滚动窗口样本外检验（walk-forward）与 Barra 风格归因。
3. 把真实结果图表与结论写进 README 或 `docs/report.md`。

## 简历里可以这样写

> **quant-factor-lab** | 独立项目 | Python
> 从零构建多因子选股研究流水线，覆盖横截面预处理（去极值 / 行业市值中性化）、IC 检验、样本内 IC 加权合成与样本外多空回测；显式建模换手与交易成本，并以单元测试保障无未来函数；产出因子有效性报告与净值曲线。

## 待办

- [ ] 接入真实 A 股数据并输出真实研究报告
- [ ] 增加分层回测与换手率敏感性分析
- [ ] 增加 Barra 风格归因
- [ ] 对照 CTA 时序策略模块

## License

MIT — 详见 [LICENSE](LICENSE)。
