# ETF-Analy：单只宽基 ETF 分析与回测沙盒

一个面向初学者的轻量、可复现、模块化量化回测沙盒。通过单只宽基 ETF（如美股 `SPY` 或 A 股 `510300`）的历史日线数据，运行“双均线交叉 + 硬止损”策略，并自动产出 **3 组核心对照实验报告** 与 **交互式买卖点图表**，帮助你用真实回测数据直观理解：

1. **止损的双刃剑效应**（实验 A）
2. **高频交易与手续费摩擦成本**（实验 B）
3. **参数寻优与过拟合陷阱（样本内外闭卷考）**（实验 C）

---

## 目录结构

```text
ETF-Analy/
├── .gitignore
├── requirements.txt
├── main.py                # CLI 命令行入口
├── README.md
├── src/
│   ├── __init__.py
│   ├── data_loader.py     # 行情拉取（yfinance / akshare）、标准化清洗、质量校验与 CSV 缓存
│   ├── strategies.py      # 双均线交叉 + 硬止损策略（严格杜绝未来函数）
│   ├── experiments.py     # 实验 A / B / C 自动化对照引擎
│   ├── report.py          # Markdown 总结报告与交互式 HTML 图表导出
│   └── web_api.py         # FastAPI 后端接口与静态页面托管
├── web/
│   ├── index.html         # 单页交互式回测看板前端
│   ├── styles.css
│   └── app.js
└── tests/
    └── test_sandbox.py    # 离线单元测试（合成 OHLCV 数据，不依赖外网）
```

---

## 快速开始

### 1. 创建虚拟环境并安装依赖

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 2. 运行回测与三组对照实验

- **美股宽基 ETF（默认 `yfinance`）**：

```bash
python main.py --symbol SPY --source yfinance --period 5y
```

- **A 股宽基 ETF（`akshare` 后复权）**：

```bash
python main.py --symbol 510300 --source akshare --start 2021-01-01
```

- **强制刷新本地缓存**：

```bash
python main.py --symbol SPY --source yfinance --period 5y --refresh
```

- **离线演示模式（无外网环境使用确定性合成行情）**：

```bash
python main.py --symbol SPY --demo
```

运行完成后，查看以下生成文件：
- Markdown 总结报告：`outputs/{symbol}_report.md`
- 交互式回测图表（可用浏览器直接打开）：`outputs/{symbol}_baseline.html`
- 本地行情缓存：`data/{source}_{symbol}.csv`

### 3. 启动交互式 Web 前端页面（FastAPI + 单页前端）

```bash
uvicorn src.web_api:app --host 127.0.0.1 --port 8000
```

启动后在浏览器访问 `http://127.0.0.1:8000`，即可通过滑块实时调节均线周期、硬止损阈值、手续费与数据源，在线查看双均线买卖点图、净值对比曲线、三组对照实验图表与交易明细。

### 4. 运行离线单元测试

```bash
pytest -v
```

---

## 本地模拟盘每日自动运行指南（v1.0 闲钱轮动）

支持使用定型后的 `v1.0` 策略（`510300 / 518880 / 513100`，`Top-2 + 波动率倒数 + 周频 5 日检查 + 5% 权重防抖带`）在本地持久化模拟实盘跟踪：

```powershell
# 1) 初始化个人模拟盘（默认保存在 data/paper_account/，已被 .gitignore 忽略）
.venv\Scripts\python.exe paper_trader.py init --cash 10000 --commission 0.0001

# 2) 每日收盘后手动触发推进（幂等 + 支持断电多日漏跑自动逐日补登）
.venv\Scripts\python.exe paper_trader.py daily

# 3) 随时查看持仓与 1/N 影子基准 Alpha（也可打开 Web 顶部「模拟盘实况」Tab）
.venv\Scripts\python.exe paper_trader.py status
```

- **Windows 一键配置每日 `16:05` 自动运行（支持断电错过后开机自动补跑）**：

```powershell
# 注册定时任务（ETF-Analy-Paper-Daily）
.\scripts\register_windows_task.ps1

# 如需卸载定时任务
.\scripts\register_windows_task.ps1 -Unregister
```

- **Linux / macOS `crontab` 示例（每个交易日周一至周五 16:05 自动执行）**：

```cron
5 16 * * 1-5 cd /path/to/ETF-Analy && /path/to/ETF-Analy/.venv/bin/python paper_trader.py daily >> data/paper_account/cron.log 2>&1
```

---

## 核心指标大白话解释

| 指标名称 | 英文原名 | 大白话解释 |
| --- | --- | --- |
| **总收益率** | `Return [%]` | 回测期间你的账户净值一共涨了（或跌了）百分之多少。 |
| **买入持有收益** | `Buy & Hold Return [%]` | 第一天全仓买入后一直躺平不动直到最后一天的收益，是衡量择时策略是否“白忙活”的基准线。 |
| **最大回撤** | `Max. Drawdown [%]` | 历史上账户从最高点跌到最低谷的最大跌幅，代表“最惨的时候心里有多慌”。数值越接近 0 越好。 |
| **夏普比率** | `Sharpe Ratio` | 每承受 1 份波动风险能换来多少超额收益（性价比）。一般越高越好，大于 1 通常算不错。 |
| **交易次数** | `# Trades` | 回测期间一共完成买卖闭环的次数。次数越多，累计缴纳的手续费摩擦越大。 |
| **胜率** | `Win Rate [%]` | 赚钱的交易占总交易次数的比例。注意：趋势策略常出现“胜率不高（35%~45%）但靠赚大钱赔小钱依然盈利”。 |

---

## 常见误区与防坑设计

- **拒绝未来函数**：严格遵循 `backtesting.py` 默认的“当日收盘出信号、次日开盘成交”（`trade_on_close=False`），绝不在当天收盘前用“明天才知道的价格”成交。
- **A 股 ETF 必须后复权**：`akshare` 默认强制使用 `adjust="hfq"`，防止分红或拆折算造成的价格跳空被均线系统误判为暴跌信号。
- **严防过拟合**：实验 C 严格按时间顺序切分前 60% 训练集与后 40% 测试集，只在训练集上做网格寻优，然后锁死参数放到从未见过的测试集上做“闭卷考”。
