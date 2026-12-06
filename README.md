# Tensor Semantics Lab

本项目研究语言模型如何直接观察数值张量，用同一份金融 Matrix 或无序 Vector 回答不同问题、描述整体特征并接受追问。完整输入保留数值、轴标签、字段定义、原始单位和缺失信息。项目包含连续数值接口、逐值文本和时序补丁对照，以及独立核验表达式的 AST 执行器。

## 当前实验

在冻结的 Qwen3.5-9B 上训练问题无关的连续数值接口。行业与无序集合留出覆盖 24 个场景、六种用途。预先选定的检查点和完整原值文本各答对 122/144 道，同预算独立复训答对 97/144 道。保持问题和数值槽结构不变、只替换数值时，40 对中两侧都对的分别为 26、28、12 对，遮住数值为 0 对。跨来源国债留出中，主检查点答对 53/72，完整文本答对 72/72。[张量感知实测与边界](docs/qwen_tensor_perception.md) · [主模型权重](records/qwen-evidence/perception-744/gpu/fit/adapter.pt) · [训练和逐样本记录](records/qwen-evidence/perception-744)

在支持原生 BF16 的 CUDA 环境中，`QWEN9` 指向固定版本 `c202236235762e1c871ad0ccb60c8ee5ba337b9a` 的 `Qwen/Qwen3.5-9B` 快照。对话程序默认加载上面的数值检查点，`--adapter` 可指定其他已训练权重。以下命令读取原有的多字段金融输入，第二个问题会带上第一轮回答。[快照清单](records/qwen-evidence/full-matrix-qa/9b-a100-seed741/download.json) · [输入示例](records/qwen-evidence/perception-744/serving/fields.json)

```bash
python -m scripts.qwen_perception_chat --base9 "$QWEN9" \
  --object records/qwen-evidence/perception-744/serving/fields.json \
  --question '这份记录中有哪些量？请用表中证据说明它们的关系。' \
  --question '你的哪项判断最有把握？请给出对应的日期和字段。'
```

## 在 CPU 上核验数据、输入与评分

在仓库根目录和 Python 3.11 或 3.12 虚拟环境中运行。测试覆盖原值、遮罩、无序成员、反事实答案、连续接口的检查点还原、证据生成与离线计分。五日均值和首尾差值另有使用同一输入布局的精确运算诊断。[表达式实验与得分](docs/qwen_expression_transfer.md)

```bash
python -m pip install "torch==2.6.0" --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[train,test]" numpy
python -m pytest -q tests/test_qwen_perception_*.py
python -m pytest -q tests/test_qwen_expression_panel.py tests/test_qwen_expression_score.py tests/test_qwen_tensor_layout.py tests/test_qwen_expression_transfer.py
```

## 已完成的模型对照

| 模型与任务 | 实测结果 | 报告 |
| --- | --- | --- |
| 冻结 Qwen3.5-9B，指定坐标读回与比较 | 逐值文本精确读回 80/80 项。直接比较通过 1/8 个四联，先写两数再判断通过 7/8。单值转录训练后，双槽在完整矩阵的精确读回从 32/80 降至 7/80。 | [读回、操作数与检查点](docs/qwen_generic_tensor_modality.md#逐格读回与双数比较) |
| ChatTS-8B，公开权重零训练迁移 | 44 道同题中，时序补丁与整列缺失回退平均节省 80.8% 的输入位置。60 日趋势翻转对通过 6/8，相关和指定坐标比较各通过 1/8。 | [数值通路与同题开销](docs/chatts_transfer.md) |
| 已训练的 Qwen3.5-4B 与 9B，选择字段并回答趋势或相关问题 | 2025 年两种规模均选对全部 1,248 题的字段。首尾趋势八题全对均为 75/78，相关八题全对分别为 74/78、67/78。 | [完整矩阵与字段选择](docs/qwen_market_experiment.md#从完整矩阵选择字段) · [9B 同题规模对照](docs/qwen_market_experiment.md#9b-同题规模对照) |

## 历史实验的本地复现

合成 Matrix 与 Vector 的数据生成、模型 A/B、断点恢复、无标签推理和扩展训练沿用首轮协议。4B 的证据定位和布尔作答有独立的开发记录。[合成协议与本地命令](docs/experiment_spec.md#本地复现) · [CPU、T4 与 L4 实测](docs/results.md) · [4B 瓶颈诊断](docs/qwen_bottlenecks.md) · [趋势答证实测](docs/qwen_evidence_experiment.md#首轮实测) · [原始文献](docs/literature.md)

### 联合正控制 CPU 诊断

同一场景逐项核对证据顺序、端点、映射和目标方向。[运行命令](docs/experiment_spec.md#联合正控制-cpu-诊断) · [证据顺序](docs/joint_diagnostic.md) · [趋势方向组合](docs/trend_progress.md)

### 纯文本规则与张量迁移

先在文字输入中检验直接与倒数定义，再用同一规则检查点做张量对照。[运行命令](docs/experiment_spec.md#纯文本规则与张量迁移) · [规则课程与零样本结果](docs/rule_curriculum.md)

### Google Colab

历史 4B 成对训练由控制器打包、分配、运行和回收，手动运行可使用 notebook。[模型配置与控制器命令](docs/experiment_spec.md#google-colab) · [Colab notebook](notebooks/Tensor_Semantics_Lab.ipynb)

### API＋工具

同一评分器支持兼容 Chat Completions 的接口，可分别评估工具调用和直接作答，并记录用量。[配置与调用命令](docs/experiment_spec.md#api-工具调用)
