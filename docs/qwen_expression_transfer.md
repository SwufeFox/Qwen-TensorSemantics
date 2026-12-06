# 冻结 Qwen3.5-9B 的五日表达式迁移实验

本实验检验模型能否根据问题选择计算方法。同一张收益表、同一对行业和同一个五日窗口，先问行业 A 的均值是否大于 B，再问 A 的首尾差值是否大于 B。此前冻结 9B 在逐格文本上先抄出两个报价再比较，通过了 7/8 个四联。这里要求模型自己从矩阵算出操作数。[逐格读回与双数比较](qwen_generic_tensor_modality.md#逐格读回与双数比较)

原协议的 162 次原词表生成已在 A100 上运行，并用固定分词器与答案键逐条复算。随后在同一批 72 道矩阵题上，原位替换为完整对象训练后的双槽权重。全部表达式题仅用于评价。[冻结清单](../records/qwen-evidence/expression-transfer/seed743/manifest.json) · [原协议答复](../records/qwen-evidence/perception-744/gpu/expression) · [新接口答复](../records/qwen-evidence/perception-744/gpu/expression-context)

## 窗口与反事实

每份输入都包含 Kenneth French 美国 30 行业价值加权组合的 60 个交易日收益、日期、行业名和单位。1999-10-07 至 1999-12-31 的窗口早于数值适配器训练期，单列为历史留出。2026 年截至 9 月 30 日有 187 个交易日，从首个、居中和最后一个可用起点取三个互不重叠的 60 日窗口，分别截至 3 月 30 日、6 月 30 日和 9 月 30 日。按窗口报告结果。[数据来源与缺失规则](qwen_market_experiment.md#主任务与时间隔离) · [窗口、行业顺序与选择分母](../records/qwen-evidence/expression-transfer/seed743/panel.json)

每窗枚举 56 个五日起点和 30 × 29 个有序行业对，要求两行业在整个 60 日均有观测。交换中间三天的行业收益须能翻转均值比较，两个行业的原始首尾差值也须不相等。将原始均值、差值判断的四种真假组合各指定给一个窗口，再以种子 743 从各窗满足条件的候选中抽取一例。这四个案例按可翻转条件抽取，计分时保留窗口归属。[面板构造](../scripts/qwen_expression_panel.py)

例如在 2026-01-14 至 2026-01-21 的五个交易日比较 `Trans > Carry`。均值取五个日收益的算术平均，首尾差值取末日收益减首日收益。表内是执行器算出的两个操作数和判断，数值单位为百分点。[逐题真值与 AST](../records/qwen-evidence/expression-transfer/seed743/gold.jsonl)

| 对原始矩阵的改动 | 均值比较 | 首尾差值比较 |
| --- | --- | --- |
| 原始收益 | −0.052 > 0.132，假 | 3.01 > 1.17，真 |
| 交换两行业中间三天各日的收益 | 0.232 > −0.152，真 | 3.01 > 1.17，真 |
| 分别在两个行业内交换首日和末日收益 | −0.052 > 0.132，假 | −3.01 > −1.17，假 |
| 同时做这两项交换 | 0.232 > −0.152，真 | −3.01 > −1.17，假 |

原始报价按 0.01 个百分点存为整数。对每道矩阵比较题，分别用整数和有理数复算两侧操作数，再与白名单执行器的 `ts_mean`、`ts_delta` 和 `sub` 核对。模型看到完整矩阵、坐标和英文问题，答案键用于离线评分。[公开题面](../records/qwen-evidence/expression-transfer/seed743/requests.jsonl) · [执行器](../tensor_semantics/protocol.py)

## 对照与判分

| 题组 | 题数 | 检验内容 |
| --- | ---: | --- |
| 核心表达式 | 32 | 每窗四份矩阵各问均值和首尾差值。每种表达式各有 8 个真、8 个假。 |
| 行业列重排 | 32 | 对同一核心题同步重排全部列名和数值，检查前后两问能否都答对。 |
| 单格读回 | 8 | 每份原始矩阵各按日期和行业读两个报价，以源数据检验寻址。 |
| 纯语言比较 | 18 | 直接给两个数，交换顺序或切换 `>` 与 `<=`，覆盖正、负、异号、零及相等。 |

逐值文本和已训练双槽各运行同样的 72 道矩阵题，18 道纯语言题只运行一次，共计划 162 次生成。两个矩阵组使用相同的紧凑表格、日期、列名、问题和 9B 聊天模板。比较题以 `{"left":` 开头，模型依次生成两个操作数和布尔 `answer`，单格题生成 `value`。双槽组每格使用两个连续向量，来自只训练过单值转录的冻结适配器。[两组输入构造](../scripts/qwen_expression_pack.py) · [数值适配器](../records/qwen-evidence/cell-binding/seed741/literal/adapter.pt)

主指标是每种表达式在每种数值干预的 8 对中有多少对两问均判对，以及四个窗口各自能否判对全部 8 道核心题。同一矩阵只换表达式的 16 对中，预期翻转和保持各有 8 对，分别计数。另报两操作数是否精确、结论是否符合所写数值、操作数与结论同时正确的严格得分、列重排前后均正确数及单格读回误差。漏答和无法解析的判断计入原定分母。文本与双槽可按同一题号配对比较。[评分实现](../scripts/qwen_expression_score.py)

## CPU 预检

用固定 9B 分词器反解 32 份矩阵视图，全部 57,600 个显示位置还原到原日期、行业和报价。逐格将双槽换回对应的报价 token 后，序列与匹配文本完全一致。下表计入完整聊天模板、坐标、问题和作答前缀。[预检明细](../records/qwen-evidence/expression-transfer/seed743/preflight.json)

| 32 道核心题 | 每题平均输入位置 | 输入位置总数 |
| --- | ---: | ---: |
| 紧凑逐值文本 | 14,941.50 | 478,128 |
| 相同布局的连续双槽 | 10,463.25 | 334,824 |

双槽在这批核心题上节省 29.97% 的输入位置。913 个不同报价经实际适配器转换后得到 913 对不同的 BF16 向量。四份原始矩阵含 27 个观测零、0 个真实缺失，附加的缺失编码与全部观测报价可区分。

## 实测结果

| 输入 | 单点读数 | 五日均值判断 | 首尾差值判断 | 两个操作数与判断同时正确 |
| --- | ---: | ---: | ---: | ---: |
| 完整逐值文本 | 8/8 | 8/16 | 9/16 | 0/32 |
| 历史单值转录双槽 | 0/8 | 0/16 | 0/16 | 0/32 |
| 完整对象训练后的连续双槽 | 1/8 | 7/16 | 8/16 | 0/32 |

冻结基座在纯语言比较上 18/18 同时写对两个数和结论。逐值文本能读出指定单格，在均值应随中间三日交换而翻转的 8 对上没有翻转一次，在首尾差值应翻转的 8 对上有 1 对两问均正确。历史双槽的 32 道核心题都写出了两个数字，但缺少有效布尔结论。表中这组判断的零分包含这些格式失败。逐值文本和历史双槽的 72 次矩阵生成分别消耗 1,075,319 和 752,885 个输入位置，逐题推理累计 164.5 秒和 111.6 秒。[逐值文本原答](../records/qwen-evidence/perception-744/gpu/expression/text.predictions.jsonl) · [历史双槽原答](../records/qwen-evidence/perception-744/gpu/expression/soft.predictions.jsonl) · [操作数与反事实复算](../records/qwen-evidence/perception-744/gpu/expression/scores.json)

新连续接口的 32 道核心题全部给出可解析结论，15 道判断正确，仍没有一题同时写对两个操作数。8 道单点题的平均绝对误差由历史双槽的 0.964 降至 0.073 个百分点。仅换数值权重，两组 72 道题的输入位置逐题相同。该结果区分了近似读取、完成输出格式和精确执行表达式三项能力。[同位置迁移协议](../records/qwen-evidence/perception-744/expression-context-protocol.json) · [新权重复算](../records/qwen-evidence/perception-744/gpu/expression-context/scores.json) · [完整对象实验](qwen_tensor_perception.md)

## 复现

从仓库根目录运行。CPU 可以直接核验已提交的冻结包及评分入口。重新构造输入时，`INDUSTRY_ZIP` 指向清单指定摘要的 French 日收益 ZIP，`QWEN_TOKENIZER` 目录包含 `tokenizer.json`、`tokenizer_config.json` 和 `chat_template.jinja`。准备命令逐个核对这些文件与归档 9B 快照的摘要。[CPU 环境与测试命令](../README.md#在-cpu-上核验数据输入与评分) · [9B 快照清单](../records/qwen-evidence/full-matrix-qa/9b-a100-seed741/download.json)

```bash
python -m scripts.qwen_expression_transfer prepare \
  --industry-zip "$INDUSTRY_ZIP" --tokenizer-dir "$QWEN_TOKENIZER" \
  --out runs/expression-prepare-replay
```

推理使用支持原生 BF16 的 CUDA 设备。在装有 CUDA 版 PyTorch 2.6.0 的环境中运行 `python -m pip install -e ".[qwen]" numpy`。`QWEN9` 指向完整的本地 `Qwen/Qwen3.5-9B` 快照，版本为 `c202236235762e1c871ad0ccb60c8ee5ba337b9a`。下列命令默认读取仓库的 `records/qwen-evidence/expression-transfer/seed743` 和归档双槽权重。使用自行重建的包时，给 `infer` 和 `score` 都加上 `--package runs/expression-prepare-replay`。[运行入口](../scripts/qwen_expression_transfer.py)

```bash
python -m scripts.qwen_expression_transfer infer \
  --base9 "$QWEN9" --arms scalar text soft --out runs/expression-seed743
python -m scripts.qwen_expression_transfer score --run runs/expression-seed743
python -m scripts.qwen_expression_transfer infer --base9 "$QWEN9" --arms context \
  --context-adapter records/qwen-evidence/perception-744/gpu/fit/adapter.pt --out runs/expression-context
python -m scripts.qwen_expression_transfer score --arms context --run runs/expression-context
```

生成逐题独立预填充，每一步贪心选取全词表最高分 token，遇 EOS、闭合花括号或达到 48 个新 token 时停止。每组的 `*.predictions.jsonl` 保存原始生成 ID、带前缀的回答、输入位置、耗时与输入包摘要，可在同一目录续跑。离线评分写入 `scores.json`。只运行部分组时，给两条命令传相同的 `--arms` 列表。
