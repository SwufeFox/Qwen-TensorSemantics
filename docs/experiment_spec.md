# 合成张量 A/B 实验规格与复现

本页定义合成 Matrix 与 Vector 的可见输入、执行器、答证评分和训练门槛，并保留 SmolLM2 与 Qwen3.5-4B 的复现命令。真实行业收益上的五日表达式实验使用独立的日期窗口、答案键和精确操作数评分。[合成实验实测](results.md) · [五日表达式迁移](qwen_expression_transfer.md)

## 问题与可见输入

给模型数值张量 X、字段定义与轴语义 M，以及问题或 AST Q。研究目标是可核验问答和联合输入使用。生成器固定种子 20261202。两组使用完整数值、相同字段说明和问题，默认均不调用工具。

- Matrix 的 [time, asset] 坐标由升序 UTC 日期和显式资产标识共同定义。字段共享两个轴，允许资产顺序变化。
- Vector 的 [time, asset, element] 用于同一时点同一资产的无序机构估计。lengths[t][a] 定义实际槽位。长度内的 null,false 是缺失，长度外的 null,false 是 padding，长度为 0 是空集合，0,true 是观测零。有序期限或档位通过 kind=ordered 标识，由程序返回 unsupported。
- 字段保存物理单位、定义、可计算的 mapping 和按可见值拟合的 offset、scale、valid。offset 是范围中点，scale 是范围半宽，常数时为 1。无观测时为 (0,1,0)。B 同时接收原值、归一值和有效位。轴和坐标保留在文本及 token 位置中。
- JSON 的 input、question 和 query 供渲染。target、group、id、split、family、condition、region 只供训练目标、评分或分组。query.kind 仅供 oracle 和评分器分派。目标量和观测量的问题使用相同的输出说明，由问题措辞区分两者。
- JSON 中仅传有限数。NaN 和无穷在计算中按缺失解释，写入协议前应清理为 null,false。Mask 为假的值无论内存中是什么都不可用于计算。遮蔽时 oracle 不回查潜在值。

## AST 与证据

| 操作 | 结果及缺失规则 |
| --- | --- |
| at | Matrix 标量读取，单位继承字段，缺失为 null。作为深度 0 的叶子。 |
| sub | 将同量纲右操作数换算到左侧单位后相减。 |
| safe_div | 同量纲换算后作除法，结果单位 1，零分母或缺失给 null。 |
| ts_delta | 半开窗口的末值减首值，至少两个位置且端点均可见，单位沿用。 |
| ts_mean | 半开窗口有效值均值，忽略缺失，无有效值给 null，单位沿用。 |
| count_valid | Matrix 半开窗口有效点计数，空窗口给 0，单位 count。 |
| cs_rank | Matrix 指定时点在可见资产之间升序排名，从 1 起。并列用平均名次，缺失目标给 null，单位 1。 |
| vec_mean | 单个无序集合的有效值均值，忽略长度内缺失，不读取 padding，空集合或全缺失给 null。 |

白名单要求精确参数、坐标和深度。不支持的类型、坐标、量纲或算子返回 unsupported。单位域为 1、USD、cent、count，同量纲可换算。组合深度最多 2。计算使用有理数，序列化到八位小数。数值匹配的绝对及相对容差均为 1e-6。

answer 为 JSON 布尔、数值、单位字符串或 null。status 为 ok、insufficient 或 unsupported。评分接受坐标证据的等价顺序、两字段原值或对齐比较符号、无序集合证据的任意元素次序。联合题要求起末坐标和值，并核对目标量映射。首轮 ts_delta 需要两个端点。深度 2 使用子算式的可核验结果。vec_mean 使用含有效长度内缺失的集合，空集合证据用空数组。不适用的操作用空证据。独立评分器检查模型原样解码的 JSON，oracle 结果另跑上界审计。

## 数据隔离与干预

核心数据有 256、48、240 个训练、开发、测试场景。每个正控制场景从正数轨迹构成两个相反端点方向，分别和直接与倒数两种定义交叉，四联组标签 2 比 2。数值投影包含 mask、归一化统计、轴和问题，元数据投影包含定义、轴和问题。两者均逐组配平。同一 X 与 M 也询问观测量和目标量。在倒数定义下两问的真值相反。文件名只标 split，内部行标识不暴露给模型。

四联组、反事实、同一日期窗口、重排和改写共享场景。各场景使用互不重叠的日期块，拒绝跨场景重复的完整数值载荷。四分之一的测试场景预留新的数值区域，高区域的联合轨迹同时有训练未见的长度和极值位置。关系样本同步重排资产，并对单字段循环移位以保留两个边际、破坏跨字段配对。遮去必要端点后真值为 insufficient。开发集和测试集均有改写，测试使用不同的输入与随机别名。所有变体各自在可见数据上重算真值。

扩展用独立 manifest。子算式包含见过的 safe_div 和 vec_mean 原语，预留两个集合均值相除的深度 2 组合。训练中的深度 2 组合用减法。

## 历史 SmolLM2 A/B 与预算锁定

固定基座与 tokenizer revision，Apache-2.0。两组最后四层及最终 RMSNorm 参与 AdamW，其余语言权重冻结。训练种子 741。A 逐坐标序列化原值和 mask。B 在相同坐标处插入一个小编码器产生的数值 token，时间 patch 大小为 1。B 对 Vector 的有效长度内元素做共享映射和对称聚合。两组共享场景、目标、抽样 ID 序列、batch、步数与语言适配。两者 float32，保留完整提示词。B 的数值分支使用单独学习率。LM 使用贪心解码，评分器不修补生成文本。 [固定版 SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M/tree/93efa2f097d58c2a74874c7e644dbc9b0cee75a2)

默认 smoke 从同一个场景拟合全部核心训练行并真实生成。核心另评估同一四联组的观测量问题作为问题条件对照、一类对齐比较、一类深度 1 表达式。元数据单任务独立评估。GPU 流程先检查 smoke 的四联全对及整体联合率 ≥87.5%。用较慢组的实际训练和生成测速估计统一步数，按 1.35 倍留出开发和正式评估时间，步数下限 100、上限 800。开发和测试使用同一权重，测试前写出共同规模。开发至少一组联合题答证率 ≥55%，且四联全对率 ≥20%，才进入测试。正式测试至少 200 个场景。继续投入门槛为 B－A 的答证联合率至少 +5 个百分点，按场景 2,000 次配对 bootstrap 的 95% 区间下界大于 0，B 的四联全对率至少 50%，且留出区域联合题答证率至少 40%。区间反映单训练种子下的场景抽样变异。

API 对照使用同一测试 JSONL，记录工具选择、参数、结果、用量、按配置价格估算的费用和失败状态。程序 oracle 单独提供上界，工具协议无法访问标签。预算键为空时不会发出请求。

SmolLM2 首轮方案给 Colab 预留一次 T4 分配，控制端预算四小时，其中最后 15 分钟用于回收和释放。身份、配额或流程门控阻塞时保留状态和产物。两次实际分配、引导修复和样本内结果见运行记录。[T4 实测](results.md#正式-t4-流程的样本内门槛)

## Qwen3.5-4B Colab 对照

这轮 Colab 对照固定使用 Qwen3.5-4B 的文字主干、官方聊天模板和禁用思考模式的提示。A 序列化原始张量，B 在相同坐标注入数值 token。两组用末四层 FFN 的秩 16、缩放系数 32 的 LoRA，LoRA 参数为 FP32。优先使用 A100，A100、H100 和 L4 采用 BF16 权重，T4 采用 NF4 权重和 FP32 计算。每次成对比较固定同一 GPU、模型版本、精度和样本序列。[固定模型版本](https://huggingface.co/Qwen/Qwen3.5-4B/tree/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a)

两组各做 80 步样本内验证，再从同一基座各训练 800 步，评估冻结的 48 个开发场景。训练和评估按固定规模完成，无本地墙钟上限。样本内门槛以下的开发结果标记为探索性结果。正式测试要求两组都通过样本内门槛，且至少一组通过原开发门槛。零样本文字诊断使用历史对照的规范题和熟悉条款重组题。[Colab 运行入口](#google-colab)

## 本地复现

以下命令从仓库根目录运行，以 Bash 为例。Python 3.11 或 3.12 环境可用标准库生成合成数据，再安装测试依赖核验执行器。Windows PowerShell 中用 `.\.venv\Scripts\Activate.ps1` 激活虚拟环境。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test]'
tsl generate --out data/core
tsl generate --out data/extension --profile extension
python -m pytest -q tests/test_protocol.py tests/test_data_scoring.py
python -m tensor_semantics.audit --data data/core/test.jsonl --out runs/oracle-core
```

CPU 成对训练先安装 PyTorch 的 CPU wheel，再安装 `train` 依赖。下面的命令先保存第 40 步检查点，再恢复到原配置的 80 步。

```bash
python -m pip install 'torch==2.6.0' --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e '.[train]'
for variant in A B; do
  tsl train --config configs/smoke.json --data data/core --variant "$variant" \
    --out "runs/smoke-$variant" --steps 40 --eval-split none
  tsl train --config configs/smoke.json --data data/core --variant "$variant" \
    --out "runs/smoke-$variant" --resume
done
```

模型与 tokenizer 默认从同一固定 revision 下载。离线时可将 `--source` 指向该版本的完整快照，在快照目录运行 `sha256sum -c` 并传入仓库中 `records/base.SHA256SUMS` 的绝对路径。检查点保存可训练参数、优化器、随机状态、步数、配置和数据摘要。`--resume --eval-split dev` 或 `test` 可从达到目标步数的检查点生成，`--eval-group-limit` 可限定诊断规模。

```bash
tsl score --data data/core/dev.jsonl --predictions runs/smoke-A/dev.predictions.jsonl --allow-partial
tsl compare runs/smoke-A/dev.predictions.jsonl runs/smoke-B/dev.predictions.jsonl
tsl infer --checkpoint runs/smoke-A/checkpoint.pt --input visible.jsonl --out runs/answers.jsonl
python scripts/extension_check.py --output runs/extension-cpu.json
```

独立推理接受包含 `input`、`query`、`question` 和可选 `id` 的 JSONL，输出原始 `decoded` 文本。核心门槛满足后，扩展训练由两组共享一份扩展 manifest，各写自己的输出目录。

```bash
tsl train --config configs/extension.json --data data/extension --variant A \
  --device cuda --out runs/extension-A --eval-split dev
tsl train --config configs/extension.json --data data/extension --variant B \
  --device cuda --out runs/extension-B --eval-split dev
```

### 联合正控制 CPU 诊断

诊断在同一场景筛选四道目标量题和四道观测量题。两组共享抽样序列，并按样本内门槛决定是否进入八个开发场景。原始预测、检查点、逐步日志、筛选 manifest 和阶段状态均写入指定目录，总墙钟预算为 60 分钟。离线时用 `--source` 传入固定基座快照。[联合正控制实测](joint_diagnostic.md)

```bash
python scripts/joint_diagnostic.py --data data/core --out runs/joint-diagnostic
python scripts/evidence_prefix_diagnostic.py --source /path/to/base-snapshot --out runs/evidence-prefix
python scripts/trend_progress.py --data data/core --out runs/trend-trace-mini
```

第二项复用已有检查点检验正确证据前缀，第三项从固定基座重训显式方向证据。两组在同一配置达到 8/8 后才进入冻结的开发场景。显式步骤配置使用 `trend_trace: true`。`tsl score --trend-trace` 可离线复评，`scripts/trend_failure_components.py` 分别检查端点、映射、方向和答案。[趋势方向组合实测](trend_progress.md)

### 纯文本规则与张量迁移

```bash
python scripts/train_rule_curriculum.py --out runs/rule-curriculum-base
python scripts/rule_tensor_transfer.py --data data/core --out runs/rule-tensor-transfer \
  --language-init runs/rule-curriculum-base/language-init.pt \
  --text-result runs/rule-curriculum-base/status.json
```

第一条命令评估规范八题及未见措辞。第二条命令核验两级通过记录与共享检查点摘要后启动 A/B 张量训练。需要离线快照时通过 `--source` 提供。[纯文本实测与门槛](rule_curriculum.md)

## Google Colab

历史 4B 对照使用 Google Colab CLI 0.8.0，默认申请 A100。`--probe-only` 可先查询会话与账户用量。凭据通过 CLI 支持的 ADC 或 OAuth 提供，首次 OAuth 由账户持有人完成。ADC 使用官方说明中的 `colaboratory`、`userinfo.email`、`openid` 和 `cloud-platform` 权限，可用 `colab --auth=adc sessions` 验证。[官方操作文档](https://github.com/googlecolab/google-colab-cli/blob/main/skills/colab-operator/SKILL.md) · [手动 notebook](../notebooks/Tensor_Semantics_Lab.ipynb)

```bash
python scripts/package_run.py --output runs/input.tar.gz
python scripts/colab_controller.py --auth adc --gpu A100 --out runs/colab-pilot
```

分配成功后，控制器安装依赖、校验输入、执行样本内验证和成对训练，记录吞吐并下载归档。核验 SHA-256 后，控制器终止会话并查询释放状态。分配超时后查询服务器并记录尚未确认归属的分配。正式扩展须通过核心门槛并单独安排预算。[冻结检查点与 thinking 诊断](qwen_bottlenecks.md) · [首轮趋势答证](qwen_evidence_experiment.md#首轮实测)

## API 工具调用

在 `configs/api.json` 的副本中配置 HTTPS Chat Completions 兼容 endpoint、模型、用量单价、预算和请求上限，通过环境变量 `TSL_API_KEY` 提供对应凭据。下例使用仓库默认配置路径，使用副本时将 `--config` 指向副本。配置不全时记录 `not_run`，响应计费未知时终止运行。

```bash
python -m tensor_semantics.api --config configs/api.json --test data/core/test.jsonl --out runs/api
```

工具可读原值、计算窗口统计、换算单位或执行模型给出的 AST。评分器核验最终生成，逐次记录工具调用名、参数、结果和供应商返回的用量。使用 `--no-tools` 可运行同一接口的直接作答对照。
