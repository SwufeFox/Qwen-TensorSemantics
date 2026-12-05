# ChatTS-8B 金融张量零训练迁移实测

ChatTS 可以直接复用的部分是**按命名时间序列压缩输入，以及对明显时序形态的感知**。在 60×30 的金融矩阵中，难点集中在把问题中的字段和日期绑定到正确的操作数，再根据这些数执行比较。本轮使用公开权重，训练更新数为零。 [试验设计](../records/qwen-evidence/chatts-8b/seed741/design.json) · [计分与开销](../records/qwen-evidence/chatts-8b/seed741/results.json)

## 先验证数值通路

固定 `bytedance-research/ChatTS-8B` 的版本 `7216a84034063c2d394901fe45d20a1e8d773a1f`，按发布的 LFS 摘要核验了四个分片。8B 模型卡的用法段仍指向 14B。实际加载的是 36 层 `Qwen3TSForCausalLM`、`Qwen3TSProcessor` 和 8 点补丁，使用 Transformers 4.52.4、FP16 和 KV cache。每条序列对应一个 `<ts><ts/>`。官方 processor 会把均值偏移、缩放、长度、极值、首值和末值写进文本，并单独传入归一化数值。 [固定配置](https://huggingface.co/bytedance-research/ChatTS-8B/blob/7216a84034063c2d394901fe45d20a1e8d773a1f/config.json) · [固定 processor](https://huggingface.co/bytedance-research/ChatTS-8B/blob/7216a84034063c2d394901fe45d20a1e8d773a1f/processing_qwen3_ts.py) · [补丁编码与生成代码](https://huggingface.co/bytedance-research/ChatTS-8B/blob/7216a84034063c2d394901fe45d20a1e8d773a1f/modeling_qwen3_ts.py)

在官方的两条 256 点示例上，模型找到了约第 100 点的下跳及附近的向上尖峰，也写出了二者时间接近。末句却用“类型不同”回答了时间问题。另用两组 128 点信号分别移动脉冲、翻转变量关系。每对反事实的文本 token 完全相同，实测补丁嵌入改变，首步 logit 最大绝对差分别为 2.915、4.205。模型正确区分了脉冲在前半还是后半，也正确区分了两条阶跃同向还是反向。反向关系的首个 96-token 输出停在 JSON 结束前。两条被截断的合成输出均按相同输入延长至 256 tokens，原前缀逐 token 核对。 [官方示例](https://github.com/NetManAIOps/ChatTS/blob/main/demo/demo_hf.ipynb) · [实测输出](../records/qwen-evidence/chatts-8b/seed741/official/predictions.jsonl) · [续写记录](../records/qwen-evidence/chatts-8b/seed741/official/continuations.jsonl)

## 金融矩阵与反事实

每个输入包含 30 个行业的全部日收益、行业顺序、交易日索引到日期的映射，单位为百分点。完整行业列各自作为一条按日期排列的序列。官方代码对含内部缺失的列求普通均值，实测 `[1, null, 0, −1]` 使四个编码值全为 NaN，有效位却全为 1。遇到这样的列，本次把**整列**以逐日原值或 `null` 表示，其余列走补丁路径。表示选择只取决于该列是否有缺失。根据模型实收的 FP16 输入和提示中的四位小数逆变换，在 149,520 个重复计入的数值位置上，最大误差为 0.00320 个百分点，全部可恢复到发布的百分之一百分点。 [轴和单位](../records/qwen-evidence/chatts-8b/seed741/finance/axes.json) · [矩阵与逐格可见位](../records/qwen-evidence/chatts-8b/seed741/finance/matrices.npz)

每项布尔任务取四个归档窗口，每窗交叉两个问题、两份完整矩阵。成对计分要求问题文字相同、改变数值后两次都答对。四联要求两问在两份矩阵上都答对。趋势指行业日收益的末值是否高于首值。相关指在交易日上对齐后的 Spearman 符号。比较题要求按提问顺序先写两个原值，再判断左值是否大于右值。模型从完整词表自由生成。

| 60 日任务，ChatTS 数值路径含整列缺失回退 | 正确 | 数值交换前后均正确 | 四联全对 |
| --- | ---: | ---: | ---: |
| 首尾趋势 | 14/16 | 6/8 | 2/4 |
| 变量相关方向 | 9/16 | 1/8 | 0/4 |
| 指定字段、日期的数值比较 | 8/16 | 1/8 | 0/4 |
| 原值或缺失读回，诊断项 | 12/24 | 3/12 | — |

在有配对消融的第一个趋势窗口，完整路径和仅保留官方摘要都答对 4/4，移除全部数值与摘要后为 2/4。首末值已经明示在官方摘要中。在比较题上，16 个输出均有合法的两个数和布尔值，两个操作数同时精确为 0/16，布尔值与模型自己写出的 `left > right` 一致也为 0/16。例如原值是 `2.78` 和 `3.22`，模型写出 `2.78` 和 `1.50`，仍答 `false`。读回的非零报价精确 3/8，三次都来自文本回退列，原生补丁列为 0/5。观测零为 2/8，缺失为 7/8，八个缺失目标均在回退列。 [逐样本输出、实际输入路径与错误分类](../records/qwen-evidence/chatts-8b/seed741/finance/predictions.jsonl)

官方建议每条序列 64–1,024 点、每次至多 30 条。原先 60 日面板按原长输入。追加的 128 日对照取 2025 年连续的真实交易日、全部 30 个行业。相关对照只重排两列已有的内部收益，固定首末值、边际分布和行业名，形成强正负关系。数值路径和仅摘要路径的相关题均为 2/4，均未通过任何数值翻转对。另将同样的三个 128 点合成信号置于 3 或 30 个具名通道中，各自的文本摘要在数值翻转前后完全相同。两种宽度都回答四次 `true`，各为 2/4。这批结果将问题缩小到**按名称选取变量并使用它们的关系**，尚不能把失败归因于 30 列这一项因素。 [官方建议](https://github.com/NetManAIOps/ChatTS#3-deploy-with-transformers) · [追加对照的设计](../records/qwen-evidence/chatts-8b/seed741/width-design.json) · [逐条结果](../records/qwen-evidence/chatts-8b/seed741/width/predictions.json)

无序机构估计保留原协议中的元素长度、可见位、零和空集合，完整输入以文本给同一模型。`vec_mean` 的原集合及其元素重排真值均为 `1.5`，空集合应返回 `null`，模型三次都返回 `80.5`。该数值也出现在输入的全字段归一化元数据中。对这类 Vector，本轮只取得文本对照，原生时序补丁没有相应的集合语义验证。 [Vector 原始输入、表达式和生成](../records/qwen-evidence/chatts-8b/seed741/finance/vector.json)

## 同题开销与已有基线

在同一台 A100、同一 ChatTS 权重、同一组 44 道题上对照两种输入。完整有效位置数取自真实 decoder 的首次前向，包含坐标、字段、官方摘要、数值补丁和问题。耗时为同步计时的 `generate`，包含预填充和解码。数值路径另传平均 6,480 字节的 FP16 数值及有效位。

| 输入 | 平均完整输入位置 | 平均输出 tokens | 单题耗时中位数 | 峰值已分配显存 |
| --- | ---: | ---: | ---: | ---: |
| 全部逐值文本 | 30,462 | 60.3 | 5.48 秒 | 22.62 GiB |
| 时序补丁与整列缺失回退 | 5,840 | 39.7 | 1.70 秒 | 17.21 GiB |

完整输入位置减少 **80.8%**，两组实际生成长度也不同。相同 16 道比较题上，ChatTS 全文本答对 9 道，操作数与答案全对 1 道。相同 8 道相关题的全文本输出全部在 192-token 上限前未给出完整最终答案，这 8 道记为截断。128 日样本若按本次逐值文本布局输入，需要 64,842 个位置，超过该检查点的 40,960 上下文配置，保留完整样本做数值路径和摘要对照。 [实测运行记录](../records/qwen-evidence/chatts-8b/seed741/finance/run.json)

另复用 56 条已有 Qwen3.5-9B 文本输出。对相同四个比较窗口，Qwen 就近标轴并先写操作数，操作数和结论全对 **16/16**，24 项点读全对。相同 16 道相关题上，旧 Qwen 平铺文本为 8/16，ChatTS 数值路径为 9/16。跨基座比较同时改变了权重、布局与生成协议，仅用于选择可用基线。本次账户余额从 117.56 降至 111.14 CU，观测差 **6.42 CU**。完整金融评测进程含模型加载约 725 秒。逐样本结果回收校验后，服务端确认 GPU 活动分配为 0、使用率为 0.00 CU/小时。 [同题联结](../records/qwen-evidence/chatts-8b/seed741/cached-pairs.json) · [资源、权重与校验记录](../records/qwen-evidence/chatts-8b/seed741/runtime.json)

## 研究决策

保留 ChatTS 的有序序列压缩、显式尺度元数据和简单形态对照。精确金融比较采用已实测的 Qwen 就近标轴文本作为参照。ChatTS 分支提出的后续对照是在新窗口上冻结同一编码器及语言模型，保留连续补丁与位置计算，将字段和交易日范围从列首移到每个补丁旁，以数值翻转对的成功率和新增输入位置评价效果。这项补丁标注方案仍待实测。Qwen 分支已为四个新窗口冻结五日均值和首尾差值的配对问题。[Qwen 表达式迁移设计](qwen_expression_transfer.md)

## 复现

使用带 CUDA 的 PyTorch 环境，并将此模型的 Transformers 4.52.4 环境与仓库的 Qwen3.5 环境隔离。`CHT_MODEL` 指向固定权重快照，`INDUSTRY_ZIP` 指向已冻结的 French 30 行业日收益 ZIP。两次推理均为零训练。

```bash
hf download bytedance-research/ChatTS-8B --revision 7216a84034063c2d394901fe45d20a1e8d773a1f --local-dir "$CHT_MODEL"
python -m scripts.chatts_baseline --source "$CHT_MODEL" \
  --panel records/qwen-evidence/generic-modality/seed741 --industry-zip "$INDUSTRY_ZIP" \
  --out runs/chatts-finance
python -m scripts.chatts_baseline --source "$CHT_MODEL" --width-control --out runs/chatts-width
```
