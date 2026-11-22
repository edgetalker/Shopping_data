# Shopping Agent 教师轨迹数据策略

首版用 `deepseek-flash` 的思考模式采集单轮购物轨迹。先跑 300 道试采题，检查各类任务能产出多少合格轨迹，再扩到 1,000–2,000 个不同任务的合格 SFT 样本。用独立开发题比较学生模型，最后在冻结的 Final-200 Clean 上报告结果。

## 运行环境

在仓库根目录运行 `bash scripts/setup.sh`。UV 根据 `.python-version` 使用 Python 3.10.20，按 `uv.lock` 同步本地 `.venv`。初始化脚本会从仓库内的压缩商品数据准备缺失的搜索索引。日常采集、题单生成和 SFT 数据导出使用 `uv run --locked`。云端训练使用同级 ShoppingGRPO 仓库锁定的 Python 3.12 UV 环境。[环境配置](pyproject.toml) · [初始化脚本](scripts/setup.sh)

## 数据和产物

| 路径 | 内容 |
| --- | --- |
| `data/tasks/` | 随仓库同步的训练候选池、试采、补采、开发和 Final-200 题单 |
| `data/trajectories/raw.jsonl` | 本地原始采集轨迹，保留完整对话和教师推理 |
| `data/sft/train.jsonl` | 随仓库同步的 514 条首轮 SFT 训练输入 |
| `outputs/sft/` | 本地训练日志、检查点、adapter 和合并后的模型 |

## 题池和首批配额

| 文件 | 题数 | 用途 |
| --- | ---: | --- |
| [data/tasks/teacher_train_tasks.jsonl](data/tasks/teacher_train_tasks.jsonl) | 22,999 | 采集候选池，已排除 Final-200 |
| [data/tasks/teacher_pilot_tasks.jsonl](data/tasks/teacher_pilot_tasks.jsonl) | 300 | 首轮教师采集 |
| [data/tasks/teacher_dev_tasks.jsonl](data/tasks/teacher_dev_tasks.jsonl) | 200 | 调配额、比较学生配置和选择 checkpoint |
| [data/tasks/final_200_tasks.jsonl](data/tasks/final_200_tasks.jsonl) | 200 | 最终评测，题目与顺序沿用冻结文件 |

候选按当前 ShopSimulator v2.1 和 Reward v3 做离线检查。要求标准规格可映射到实际规格、规格价可确定、离线购买为有效 `gold_purchase`。题面有价格线索但解析器没有提取到上限时，放入复核池。价格线索用宽松的正则判断，可能包含只询问价格的无预算题。首版规则得到 13,839 道候选，供试采和开发集抽样。[任务抽样代码](teacher_agent/prepare_tasks.py)

用随机种子 `20261122` 先从可验证题池抽开发集，再抽互斥的试采集。两者均覆盖 78 个商品大类，试采每大类至少两题。此前用于手工联调的任务 `0` 单独记录。扩采时从可验证候选中按缺口抽题，并排除开发集、Final-200 和已接受的任务 ID。

| 试采组 | 题数 | 选择依据 |
| --- | ---: | --- |
| 类目覆盖 | 200 | 每大类先抽两题，余量从可验证题池随机补足 |
| 搜索与比较策略 | 30 | 历史 `hard`，或需要改写查询、比较候选的 `medium` |
| 多规格 | 25 | 至少两个用户要求的规格维度 |
| 品牌 | 15 | 明确的品牌要求 |
| 型号 | 10 | 明确的型号要求 |
| 预算边界 | 10 | 目标规格价达到已解析预算上限的 90% 至 100% |
| 无明示预算 | 10 | 预算解析为空且题面没有命中价格线索 |

定向配额按抽样时的主要依据记录。一个任务仍可同时覆盖多个能力。历史标签按 `task_id` 查找，抽样标注只用于统计。采集器从 `reset` 取得环境题面和公共观察。

## SFT 样本量依据

1,000–2,000 条是第一轮学习曲线的观察范围。规模参照是 ShoppingGRPO 用 **Qwen3.5-2B + LoRA** 的同类购物任务，最终使用 1,069 条训练轨迹和 118 条验证轨迹，在其评测协议下 Final-200 严格成功 123/200。该结果对应一套具体的模型、数据和交互协议。当前学生模型待选定，实际需求还取决于基础工具能力、训练方法、有效监督 token 和每种决策的覆盖量。[ShoppingGRPO SFT 配置与结果](../shopping-grpo-longhorizon/docs/sft.md)

试采按桶统计 **清洗通过率** `p`，粗估所需尝试数为 `目标合格条数 / p`。例如 `p=40%` 时，1,000–2,000 条合格轨迹约对应 2,500–5,000 次尝试。建立约 500、1,000、2,000 条的嵌套训练集，在同一学生基座、模板和开发集上比较严格成功率、各能力桶成功率、非法调用率和有效助手监督 token。按开发集的瓶颈补样，使用 Final-200 做最终比较。

## 质量和覆盖验收

- 终局要求 `status=terminal`、`done=true`、`reward_type=gold_purchase`、`reward_valid=true`、`purchase_success=true`，且没有采集或释放异常。每个任务最多选一条用于主 SFT。
- 校验工具名、参数和调用回复配对。每个监督动作必须实际执行，购买终局须有合法的 `buy_now`。优先接收全程合法的轨迹。有被拒绝或跳过调用的成功轨迹先标记，再检查能否成对清理并复核剩余上下文。
- 按类目、预算及预算边界、品牌和型号、单规格及多规格、同价规格及规格改价统计合格任务数。另记查询改写、翻页、候选比较、拒绝不合适的候选，以及信息子页返回等有效操作路径。
- 扩采配额从基础 25%、约束 50%、策略 25% 起步，按清洗通过后的独立任务数计算。用实际成功轨迹的行为校准历史难度。环境数据疑点、教师非法调用和基础设施错误分别计数。
- `data/trajectories/raw.jsonl` 保存 `reasoning_content` 和原始交互。首版 SFT 以合法工具调用为监督目标。若比较推理蒸馏，使用相同任务再导出包含经过筛选 CoT 的实验组。

每批记录尝试数、各桶严格成功数、清洗通过数、每条合格轨迹耗时和 token 用量。按合格样本缺口补采。开发集和 Final-200 的 ID 在每次导出时检查与训练集零重叠。

## 300 题试采结果

2026 年 11 月 22 日完成 300 道试采题，ID 齐全且唯一，与开发集和 Final-200 零重叠。245 条得到有效 `gold_purchase`，其中 **233 条（77.7%）全程动作合法**，逐步对照记录的页面状态通过校验，覆盖全部 78 个商品大类。另有 12 条成功轨迹含被拒绝或跳过的调用，已验证剩余执行动作与当时页面一致，可在成对清洗和复核后作为补充。[原始轨迹](data/trajectories/raw.jsonl) · [试采题单](data/tasks/teacher_pilot_tasks.jsonl)

| 试采组 | 严格通过 | 通过率 |
| --- | ---: | ---: |
| 类目覆盖 | 160/200 | 80.0% |
| 搜索与比较策略 | 25/30 | 83.3% |
| 多规格 | 14/25 | 56.0% |
| 品牌 | 11/15 | 73.3% |
| 型号 | 7/10 | 70.0% |
| 预算边界 | 8/10 | 80.0% |
| 无明示预算 | 8/10 | 80.0% |

34 条部分匹配购买全部存在规格匹配损失，其中 21 条买到了目标商品，24 条的扣分只来自规格。233 条严格合格轨迹中，21 条打开过至少两个不同候选，31 条至少搜索两次，4 条翻过页。策略组的 25 条合格轨迹中，有 4 条打开过至少两个不同候选。扩采时优先增加多规格及需要实际比较候选的题，用轨迹中的行为验收覆盖。

首个学习曲线检查点需要 500 条严格合格轨迹，现有 233 条可用，差 267 条。按试采的整体通过率估算，需要约 344 次新尝试。定向提高多规格和候选比较配额时，按这类题的实际通过率调整尝试数。

## 第一轮定向补采

从同一离线可验证题池准备 [400 道补采题](data/tasks/teacher_supplement_tasks.jsonl)，排除试采、开发、Final-200 和生成时已采过的任务 ID。400 是本轮尝试上限，给低通过率的多规格题留出余量。先采其中按组等比例抽出的 **120 道**，根据各组严格过筛率和已累计的合格条数决定后续限额。

| 补采组 | 题数 | 具体选法 |
| --- | ---: | --- |
| 多规格 | 180 | 至少两个要求的规格维度，其中 100 题的价格随规格变化，80 题的规格同价 |
| 候选比较 | 60 | 45 题的历史成功轨迹打开过至少两个不同商品，另 15 题有候选比较标签 |
| 查询改写 | 10 | 有改写标签，历史成功轨迹也实际使用过多个查询 |
| 深页检索 | 70 | 用原始题面在本地搜索时，目标商品列在第 2 或第 3 页 |
| 类目覆盖 | 80 | 每个商品大类至少一题，余量随机补齐 |

历史行为和基准搜索排名用于选题。验收时统计教师实际打开的不同候选数、不同查询数、翻页，以及多规格是否选全并通过评分。新轨迹达到有效 `gold_purchase` 且全程动作合法才计入 500 条目标。统计多候选和搜索策略的覆盖时，以新轨迹记录的动作判断。教师用更准确的查询直接找到商品时，成功轨迹可用于 SFT，计入实际演示过的技能。

保持环境运行，在设置 `DEEPSEEK_API_KEY` 的终端执行第一小批。

```bash
uv run --locked python -m teacher_agent \
  --tasks data/tasks/teacher_supplement_tasks.jsonl --model deepseek-flash \
  --workers 8 --limit 120 --output data/trajectories/raw.jsonl --resume
```

重建当前补采题单时使用 `--supplement`，并用 `--previous-raw data/tasks/teacher_pilot_tasks.jsonl` 固定到补采前的 300 个已采 ID。在独立目录输出以便核对。[补采抽样代码](teacher_agent/prepare_tasks.py)

### 前 120 题结果

补采前 120 题全部完成，8 路用时约 209 秒，所有槽位正常释放。92 题得到 `gold_purchase`，其中 **80 条严格过筛（66.7%）**。另有 12 条成功轨迹带被拒绝的调用，剩余动作已逐步通过记录状态复核。累计 420 道不同题、313 条严格合格轨迹，与开发集和 Final-200 零重叠。[原始轨迹](data/trajectories/raw.jsonl)

同价多规格通过 21/24，改价多规格通过 17/30。80 条合格轨迹中，49 条完成了多规格选择，8 条打开过至少两个不同候选，13 条使用过至少两个不同查询。深页检索组这一批没有产生翻页的合格轨迹。用实际行为记录覆盖度，并将规格改价和候选比较作为后续验收重点。

距离 500 条还差 187 条，题单剩 280 道。按这批 66.7% 的严格通过率估算，剩余配额约可产出 187 条。用同一命令去掉 `--limit 120`，保留 `--workers 8 --resume` 继续采集，结束后以实际严格过筛数验收。

### 500 条 SFT 样本验收

2026 年 11 月 22 日验收通过。试采和补采合计 **700 道题，514 条严格合格（73.4%）**，超过首个 500 条检查点 14 条。两份题单均完整落盘，任务 ID 唯一且全部属于训练题池，与开发集、Final-200 各零重叠。全部任务均结束并释放环境槽位，采集及释放异常各 0 条。各次采集均使用 `deepseek-flash`，开启思考模式，工具定义一致。[原始轨迹](data/trajectories/raw.jsonl) · [试采题单](data/tasks/teacher_pilot_tasks.jsonl) · [补采题单](data/tasks/teacher_supplement_tasks.jsonl)

| 批次 | 尝试 | 有效 `gold_purchase` | 严格合格 | 严格通过率 |
| --- | ---: | ---: | ---: | ---: |
| 试采 | 300 | 245 | 233 | 77.7% |
| 补采前 120 题 | 120 | 92 | 80 | 66.7% |
| 补采后 280 题 | 280 | 230 | 201 | 71.8% |
| 补采合计 | 400 | 322 | 281 | 70.25% |
| **总计** | **700** | **567** | **514** | **73.4%** |

严格验收逐轮核对题面、渲染后的页面信息、工具调用与回复配对，并用记录的页面状态校验每个已执行动作。514 条均为每轮一个合法工具调用，最后通过 `buy_now` 以满分完成任务。另有 53 条满分轨迹共含 64 次被拒绝的调用，留待清洗复核。其余终局为部分匹配购买 87 条、重复循环 21 条、达到步数上限 17 条、提前结束 4 条、有效替代购买 2 条、错误购买 2 条。[动作校验与页面渲染](teacher_agent/shop.py)

| 补采组 | 严格合格 |
| --- | ---: |
| 改价多规格 | 63/100 |
| 同价多规格 | 69/80 |
| 候选比较 | 43/60 |
| 查询改写 | 8/10 |
| 深页检索 | 38/70 |
| 类目覆盖 | 60/80 |

514 条合格轨迹覆盖全部 78 个商品大类。按独立任务计，预算约束 476 条、预算边界 350 条、品牌约束 36 条、型号约束 87 条。下表各项可在同一条轨迹中同时出现。

| 轨迹实际行为 | 试采合格 233 条 | 补采合格 281 条 | 合计 |
| --- | ---: | ---: | ---: |
| 完成至少两个要求的规格维度 | 57 | 168 | 225 |
| 打开至少两个不同商品 | 21 | 32 | 53 |
| 使用至少两个不同搜索词 | 28 | 43 | 71 |
| 翻到下一页搜索结果 | 4 | 0 | 4 |
| 从信息子页返回详情 | 122 | 151 | 273 |

225 条多规格轨迹中，同价规格 115 条、规格改价 110 条。候选比较组 43 条合格轨迹中有 9 条实际打开多个商品，查询改写组 8 条中有 2 条实际用了多个查询。翻页轨迹仍只有 4 条，均来自试采。后续扩到 1,000 条时，将翻页和多候选比较按实际动作单独计量。

补采后 280 题峰值 8 路，耗时约 474 秒，约 35.4 题/分钟。补采 400 题合计使用约 3,019 万输入 token 和 45.4 万输出 token。此次验收以 700 行 `data/trajectories/raw.jsonl` 为快照，SHA-256 为 `54fd6fa17eb33c76bf94b790ad2c5137c1181c53483afbcf828c5c2ffd47bc69`。验收范围截至首个 SFT 检查点的数据质量和覆盖度。

## 稳定采集和续跑

在项目目录启动 8 个服务器槽位。

```bash
SHOPSIM_ENV_SLOTS=8 bash environments/ShopSimulator/shop_env/start.sh
```

另一终端设置 `DEEPSEEK_API_KEY` 后，先以 4 路并发检查前 12 题。

```bash
uv run --locked python -m teacher_agent \
  --tasks data/tasks/teacher_pilot_tasks.jsonl --model deepseek-flash \
  --workers 4 --limit 12 --output data/trajectories/raw.jsonl --resume
```

初测的 12 题中有 9 题得到 `gold_purchase`，其中 8 条成功轨迹尝试了环境未开启的 `view_attributes`。移除该工具后，从空的 `data/trajectories/raw.jsonl` 对同一批 12 题重新采集。复测得到 8 条全程动作合法的 `gold_purchase`，另有 2 条 `partial_alternative_purchase`、1 条 `repeat_loop` 和 1 条 `max_steps`。峰值 4 路，耗时约 111 秒，12 条均释放槽位。8 条通过严格筛选的轨迹已逐步用记录中的页面状态核对动作。[复测轨迹](data/trajectories/raw.jsonl) · [工具定义](teacher_agent/shop.py)

复测稳定后，去掉 `--limit 12` 继续采集剩余试采题。将 `--workers` 提高到 8 可用满槽位，具体吞吐以实测为准。每个任务独立持有一个环境租约。主线程按回收顺序将结果追加到同一个 `data/trajectories/raw.jsonl`，并持有文件锁。遇到请求或释放异常时停止派发，等待正在运行的任务保存。Ctrl+C 会停止派发，正在等待 HTTP 的任务会在请求返回或超时后保存已有内容并尝试释放槽位。[并发调度](teacher_agent/__main__.py) · [任务生命周期](teacher_agent/rollout.py)

试采共 300 个租约均正常释放，采集记录无 API 或释放错误。最后 264 题用 8 路完成，约 407 秒，吞吐约 38.9 题/分钟。整批使用约 1,789 万输入 token 和 30.1 万输出 token。后续批次沿用 8 路。

`--resume` 跳过已有环境终局的 ID，其中包括 `repeat_loop` 等任务失败。失败样本的后续复采使用单独的复采题单和明确的次数预算。

如需更新抽样规则，先保留现有评测和开发 ID，再在独立目录重建题单并核对分布。

```bash
uv run --locked python -B -m teacher_agent.prepare_tasks --output-dir /tmp/shop-teacher-lists
```

维护时记录题单版本、抽样种子、教师和学生模型、工具及提示版本、筛选规则和各桶实测结果。Final-200 保持冻结。[Final-200 评测协议](../shopping-grpo-longhorizon/docs/evaluation.md)

## 首轮 LoRA SFT

首轮用 Qwen3.5-2B，复用 ShoppingGRPO 的 `Trainer`、PEFT、工具调用标签和 LoRA 合并实现。使用当前 Agent 的提示词、工具定义和页面回复。严格轨迹按 `task_id` 排序导出，每题保留原始文件中第一条严格合格的轨迹。助手监督只包含结构化工具调用及模板控制标记。53 条纠错候选继续留在 `data/trajectories/raw.jsonl`，首轮训练输入为 514 条、3,942 次调用。[导出入口](teacher_agent/export_sft.py)

在 `shopping_data` 根目录可从原始轨迹重新导出训练 JSONL。云端训练直接读取随仓库同步的 `data/sft/train.jsonl`。当前快照的 SHA-256 为 `f1191696c06c663674912475bae5287c39773b09c6302fe7b64aef141a6e53b9`。

```bash
uv run --locked python -B -m teacher_agent.export_sft
shasum -a 256 data/sft/train.jsonl
```

在云服务器上将 ShoppingGRPO 放在项目同级目录，训练代码和锁文件对应 `530efbd9216e74e04b04b2f2dcebb67bb430059a`。将 `BASE_MODEL` 设为基座评测使用的同一份 Qwen3.5-2B 快照的绝对路径。以下命令在 `shopping_data` 根目录运行。安装训练依赖后，使用 SwanLab 命令交互登录，也可通过云服务器的秘密配置注入 `SWANLAB_API_KEY`。[ShoppingGRPO 训练配置](../shopping-grpo-longhorizon/docs/reproducibility.md#4-sft) · [SwanLab 认证变量](https://docs.swanlab.cn/en/api/environment-variable.html)

```bash
export SHOPPING_GRPO_DIR="$(cd ../shopping-grpo-longhorizon && pwd)"
export BASE_MODEL=/path/to/Qwen3.5-2B
(cd "$SHOPPING_GRPO_DIR" && uv sync --locked --extra sft --python 3.12)
"$SHOPPING_GRPO_DIR/.venv/bin/swanlab" login
```

正式训练由启动脚本先检查 CUDA BF16、SwanLab 集成和分词结果。预检使用训练时相同的 processor 和 ShoppingGRPO 加载器，核对所有监督目标及最后的 `buy_now`，并输出实际序列长度和有效监督 token 数。训练配置沿用 ShoppingGRPO 正式实验的 1 epoch、`5e-5`、LoRA 16/32、BF16、SDPA 和梯度检查点。单卡 micro-batch 为 1，梯度累积 8。[训练入口](scripts/train_lora_sft.sh) · [预检入口](teacher_agent/sft_preflight.py)

默认每次参数更新记录指标到 SwanLab 在线项目 `shopping-data`，终端输出同时写入 `outputs/sft/adapter/train.log`。可用 `SWANLAB_PROJECT` 和 `SWANLAB_RUN_NAME` 指定项目及实验名。设 `SWANLAB_MODE=local` 可在本地记录。需要先测峰值显存时，运行 `bash scripts/train_lora_sft.sh smoke`，它用最长的 8 条做一次参数更新，产物位于 `outputs/sft/smoke-adapter`。

```bash
export SWANLAB_PROJECT=shopping-data
export SWANLAB_RUN_NAME=qwen35-2b-lora-514
bash scripts/train_lora_sft.sh train && \
  "$SHOPPING_GRPO_DIR/.venv/bin/python" -B scripts/merge_lora_sft.py
```

训练保存 `outputs/sft/adapter` 和其下的 `train_summary.json`。合并脚本调用 ShoppingGRPO 原版 `merge_lora_adapter.py`，在同一基座上执行 PEFT 合并并保存 BF16 safetensors。验证时从临时目录独立重载权重，核对加载诊断并检查 processor 能渲染对话。通过后发布到 `outputs/sft/merged`，目录包含完整模型权重、配置、tokenizer、processor 和合并清单。可以将该目录直接作为 vLLM 的模型路径。重跑可以用 `SFT_OUTPUT_DIR` 指定新的产物目录，训练和合并使用同一个设置。[合并入口](scripts/merge_lora_sft.py)

`data/tasks/teacher_dev_tasks.jsonl` 用于在线开发集评测。锁定用于最终对比的模型后，在与基座相同的 vLLM 配置下跑 `data/tasks/final_200_tasks.jsonl`。
