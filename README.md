# Shopping Agent

本项目在 ShopSimulator v2.1 和 Reward v3 上训练、评测购物 Agent。DeepSeek Flash 负责采集教师轨迹，学生模型是 Qwen3.5-2B。Agent 通过结构化工具调用完成搜索、翻页、比货、选规格和模拟下单。

## 当前进度

**SFT 阶段已结束，V3-24K 作为下一阶段的起点。** V3 的 Dev-200 严格成功率为 **70.0%**，Final-200 为 **69.5%**。第三轮补采改善了预算遵守和多规格选择。翻页仍是下一阶段需要验证的能力。

| 版本 | 训练文件条数 | Dev-200 严格成功 | Final-200 严格成功 |
| --- | ---: | ---: | ---: |
| V1 | 514 | 129/200（64.5%） | 138/200（69.0%） |
| V2 | 587 | 133/200（66.5%） | 139/200（69.5%） |
| V3-24K | 657 | **140/200（70.0%）** | **139/200（69.5%）** |

严格成功按 Reward v3 的有效 `gold_purchase` 计数。V3 同轮 Dev-200 的原始基座成绩为 26/200。Dev-200 用于开发和行为诊断，Final-200 使用冻结题单对选定模型进行独立评测。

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

7 道预算内纠正中有 1 道严格成功。V3 仍有 10 道题可用原查询在后续页找到目标。下一阶段使用 V3-24K 合并权重初始化，并在 Dev 上按题跟踪翻页、预算纠正和严格成功率。

## 文件与运行入口

| 路径 | 用途 |
| --- | --- |
| `data/sft/train_round3_full.jsonl` | V3 全量训练数据，657 条 |
| [data/tasks/teacher_dev_tasks.jsonl](data/tasks/teacher_dev_tasks.jsonl) | Dev-200 题单 |
| [data/tasks/final_200_tasks.jsonl](data/tasks/final_200_tasks.jsonl) | 冻结的 Final-200 题单 |
| `outputs/data_archive/round3_before_training/` | 第三轮题单、原始轨迹与验收文件的本地归档 |
| `outputs/eval/dev-round3-full-24k/` | V3 Dev-200 的本地轨迹和汇总 |
| `outputs/sft-round3-full-24k/merged/` | 云端用于评测的 V3 合并权重 |

仓库根目录运行 `bash scripts/setup.sh`，通过 UV 同步依赖并准备 ShopSimulator 搜索索引。启动服务：

```bash
bash environments/ShopSimulator/shop_env/start.sh
```

云端训练通过同级 ShoppingGRPO 仓库的 Python 3.12 环境运行。[训练入口](scripts/train_lora_sft.sh)读取 `SFT_TRAIN_DATA` 和 `SFT_MAX_LENGTH`，[合并脚本](scripts/merge_lora_sft.py)将 LoRA 导出为独立权重。评测启动脚本 `scripts/eval_vllm.sh` 用 `dev` 或 `final` 选择题单，并依次评测 `BASE_MODEL` 和 `SFT_MODEL` 指向的模型。

历史采集设计和首轮验收见[数据策略](DATA_COLLECTION_STRATEGY.md)。
