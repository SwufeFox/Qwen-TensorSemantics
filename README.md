# Tensor Semantics Lab

本项目研究语言模型能否按日期、行业和字段从数值张量中取数，再根据问题执行可核验的运算。输入保留数值、单位和缺失信息。比较方法包括逐值文本、连续数值 token 和时序补丁。仓库包含金融 Matrix、无序机构估计 Vector、白名单 AST 执行器和逐题评分程序。

## 当前实验

冻结 Qwen3.5-9B，在同一张 60 日 × 30 行业收益表上分别比较五日均值和首尾差值。交换两个行业中间三天的收益，应翻转均值判断并保持差值判断。在各行业内交换首尾两日则应翻转差值判断并保持均值判断。四个互不重叠的窗口包括一个 1999 年历史留出和三个 2026 年前向留出。[实验设计与执行器真值样例](docs/qwen_expression_transfer.md#窗口与反事实)

**CPU 输入包已冻结，9B 作答待测。** 逐值文本和双槽各有 72 道矩阵题，另有 18 道纯语言对照。双槽在 32 道核心题上比同布局文本节省 29.97% 的完整输入位置。本面板模型生成 0 次、训练 0 步。[CPU 预检](records/qwen-evidence/expression-transfer/seed743/preflight.json) · [准备、推理与评分命令](docs/qwen_expression_transfer.md#复现)

## 在 CPU 上核验冻结包

在仓库根目录和 Python 3.11 或 3.12 虚拟环境中运行。测试使用已提交的矩阵、token 和答案键，核验输入包摘要、反事实真值、推理入口组装的数值及其位置，以及离线评分。

```bash
python -m pip install "torch==2.6.0" --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[train,test]" numpy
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
