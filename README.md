# Shopping Agent

本项目在 ShopSimulator v2.1 和 Reward v3 上训练、评测购物 Agent。DeepSeek Flash 负责采集教师轨迹，学生模型是 Qwen3.5-2B。Agent 通过结构化工具调用完成搜索、翻页、比货、选规格和模拟下单。

## 当前进度

**SFT 已结束，已完成下一阶段的奖励设计，GRPO 训练暂缓推进。** 已选定 V3-24K 累计 2 epoch 的合并权重作为 GRPO 起点。该 checkpoint 在 Dev-200 严格成功 **144/200（72.0%）**，在 Final-200 严格成功 **139/200（69.5%）**。

## SFT 验收

| 版本 | 训练文件条数 | Dev-200 严格成功 | Final-200 严格成功 |
| --- | ---: | ---: | ---: |
| V1 | 514 | 129/200（64.5%） | 138/200（69.0%） |
| V2 | 587 | 133/200（66.5%） | 139/200（69.5%） |
| V3-24K，1 epoch | 657 | 140/200（70.0%） | 139/200（69.5%） |

严格成功按 Reward v3 的有效 `gold_purchase` 计数。V3 1 epoch 同轮 Dev-200 的原始基座成绩为 26/200。Dev-200 用于开发和行为诊断，Final-200 使用冻结题单进行独立评测。

### 第三轮补采

在 V2 的 587 条上新增 **70 条**，包括 **30 条翻页**和 **40 条超预算纠正**。翻页示范有 28 条在第 2 页找到目标、2 条在第 3 页找到目标。预算纠正示范包含 20 条换规格和 20 条换商品。新增任务 ID 与既有训练数据、Dev-200、Final-200 均无重叠。

其中 17 条预算纠正轨迹由脚本回放到超预算页面，再由教师接手。训练保留完整页面历史，把回放动作的标签设为忽略值，只对教师接手后的动作计算 loss。

V3 从原始基座初始化新的 LoRA，沿用 1 epoch、学习率 `5e-5`、LoRA rank 16、alpha 32 和 8 步梯度累积。30,000 token 的试跑在反向传播时 OOM，最终版本使用 24,576 token 上限。训练文件有 657 条，实际训练 **656 条**。超长旧题 `1223` 被跳过，新增的 70 条全部进入训练。

### V3 的 Dev-200 行为变化

V3 相对 V2 有 10 题从失败变成功、3 题从成功变失败。

| 指标 | V2 | V3 |
| --- | ---: | ---: |
| 超预算后改为预算内成交 | 0 题 | 7 题 |
| 超预算成交 | 27 题 | 17 题 |
| 49 道多规格题的严格成功 | 27 题 | 32 题 |
| 实际翻页 | 0 次 | 0 次 |

7 道预算内纠正中有 1 道严格成功。V3 仍有 10 道题可用原查询在后续页找到目标。

### 训练轮数对比

从 V3-24K 的 1 epoch adapter 接着训练两轮，沿用同一份训练数据，续训学习率为 `2e-5`。分别在累计 2 和 3 epoch 时合并权重并评测。

| V3-24K 累计训练轮数 | Dev-200 严格成功 | Dev-200 硬约束违规购买 | Final-200 严格成功 |
| --- | ---: | ---: | ---: |
| 1 epoch | 140/200（70.0%） | 18 | 139/200（69.5%） |
| **2 epoch，GRPO 起点** | **144/200（72.0%）** | **13** | **139/200（69.5%）** |
| 3 epoch | 146/200（73.0%） | 12 | 142/200（71.0%） |

2 epoch 相比 1 epoch 在 Dev-200 多成功 4 题，少 5 道硬约束违规购买。继续到 3 epoch，在 Dev-200 上额外成功 2 题，在 Final-200 上额外成功 3 题。项目将已有分组采样结果的 2 epoch checkpoint 固定为 GRPO 起点。

## 奖励函数设计

在同一份 48 题的探测集上，每题采样 4 条轨迹。V3 的 1 epoch 和 2 epoch 都有 **11/48 个组**同时出现严格成功和失败。2 epoch 的严格成功轨迹从 132/192 增至 137/192，超预算购买从 10 次降至 6 次。这个结果说明起点模型在部分题目上已经能完成任务，同一道题仍能采到结果不同的轨迹，可提供组内比较信号。

环境用 ShopSimulator Reward v3 判定终局，训练侧按严格成功目标映射奖励。

| 有效终局 | 训练奖励 |
| --- | ---: |
| 严格成功 `gold_purchase` | `+1.00` |
| 硬约束违规购买 `wrong_purchase`，例如超预算或品类不符 | `−0.25` |
| 其余有效终局，例如替代购买、规格不符或无购买结束 | `0.00` |

`−0.25` 用于区分硬约束违规和其他失败。筛组使用单独的严格成功标记。4 条轨迹须全部有效，且至少一条严格成功、一条失败。通过筛选后，每条轨迹的优势为它的奖励减去组内平均奖励。搜索、翻页和工具调用次数没有单独奖励，模型可以用不同路径完成购买。环境异常或奖励不可验证的轨迹会使整组退出训练。该设计的训练效果待验证。

## 文件与运行入口

| 路径 | 用途 |
| --- | --- |
| `data/sft/train_round3_full.jsonl` | V3 全量训练数据，657 条 |
| [data/tasks/teacher_dev_tasks.jsonl](data/tasks/teacher_dev_tasks.jsonl) | Dev-200 题单 |
| [data/tasks/final_200_tasks.jsonl](data/tasks/final_200_tasks.jsonl) | 冻结的 Final-200 题单 |
| `outputs/data_archive/round3_before_training/` | 第三轮题单、原始轨迹与验收文件的本地归档 |
| `outputs/eval/dev-round3-full-24k/` | V3 Dev-200 的本地轨迹和汇总 |
| `outputs/sft-round3-full-24k/merged/` | 云端 V3 1 epoch 合并权重 |
| `outputs/sft-round3-epoch2-3/epoch-2/merged/` | 云端 V3 2 epoch 合并权重，GRPO 起点 |
| `outputs/grpo_probe/v3-epoch{1,2}/` | 两个 SFT checkpoint 的本地分组采样结果 |

仓库根目录运行 `bash scripts/setup.sh`，通过 UV 同步依赖并准备 ShopSimulator 搜索索引。启动服务：

```bash
bash environments/ShopSimulator/shop_env/start.sh
```

云端训练通过同级 ShoppingGRPO 仓库的 Python 3.12 环境运行。[训练入口](scripts/train_lora_sft.sh)读取 `SFT_TRAIN_DATA` 和 `SFT_MAX_LENGTH`，[合并脚本](scripts/merge_lora_sft.py)将 LoRA 导出为独立权重。评测启动脚本 `scripts/eval_vllm.sh` 用 `dev` 或 `final` 选择题单，并依次评测 `BASE_MODEL` 和 `SFT_MODEL` 指向的模型。

历史采集设计和首轮验收见[数据策略](DATA_COLLECTION_STRATEGY.md)。
