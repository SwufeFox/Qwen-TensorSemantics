# Tensor Semantics Lab

给定可见的数值张量、字段定义、轴语义和问题，比较结构化文本序列化和数值 token 对可核验证据生成的影响。项目含 Matrix、无序机构估计 Vector、白名单 AST、CPU 生成器和评分器、两个真实自回归训练入口，以及独立的 API＋工具接口。

[研究规格](docs/experiment_spec.md) · [原始文献](docs/literature.md) · [实测报告](docs/results.md)

当前主线是让语言模型从完整张量中按坐标读取数值和缺失，再回答不同问题。在八个 60×30 窗口中，冻结 9B 从逐格文本精确读回了 80/80 个指定报价或缺失项。直接比较两个数通过 1/8 个四联，在同一次生成中先写出两个操作数再判断通过 7/8。双槽连续编码的单值抄写训练提高了单格校准成绩，完整矩阵读回从初始化的 32/80 降至 7/80。下文的 TensorReader 与字段路由保留为专用任务基线。[通用张量模态实测、检查点与研究决策](docs/qwen_generic_tensor_modality.md#逐格读回与双数比较)

公开的 ChatTS-8B 已完成零训练金融迁移对照。在 44 道同题中，完整行业列走时序补丁，含缺失的行业列逐值写成文本，平均节省 80.8% 的输入位置。60 日矩阵上的趋势翻转对通过 6/8，相关和指定坐标比较各通过 1/8。数值通路、官方文字摘要的贡献和无序 Vector 的适用边界均有逐样本记录。[ChatTS-8B 实测与研究决策](docs/chatts_transfer.md)

已训练的 Qwen3.5-4B 接收完整 60 日市场矩阵、列名及带干扰项的英文问题，选出相关字段并以原词表回答。2025 年的 1,248 道题全部选对字段。在同一台 A100 上，256 步配对训练与校准从 762 秒缩短到 126 秒。检查点、推理命令和复测结果见[完整矩阵问答](docs/qwen_market_experiment.md#从完整矩阵选择字段)。

同一任务现有可加载的 Qwen3.5-9B 检查点。与已发布的 4B 逐题配对，2025 年趋势八题全对均为 75/78，相关八题全对从 74/78 降至 67/78。[9B 检查点、推理命令与规模对照](docs/qwen_market_experiment.md#9b-同题规模对照)

## 历史实验的本地复现

Python 3.11 或 3.12。数据和评分只需标准库。训练的直接依赖按版本锁定，实测依赖见 records。

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e '.[test]'
tsl generate --out data/core
tsl generate --out data/extension --profile extension
python -m pytest -q
python -m tensor_semantics.audit --data data/core/test.jsonl --out runs/oracle-core
```

CPU 可先安装 PyTorch 的 CPU wheel，再安装训练依赖。

```bash
pip install 'torch==2.6.0' --index-url https://download.pytorch.org/whl/cpu
pip install -e '.[train]'
for variant in A B; do
  tsl train --config configs/smoke.json --data data/core --variant "$variant" \
    --out "runs/smoke-$variant" --steps 40 --eval-split none
  tsl train --config configs/smoke.json --data data/core --variant "$variant" \
    --out "runs/smoke-$variant" --resume
done
```

模型及 tokenizer 默认从同一个固定 Hugging Face revision 下载。离线时用 --source 指向该 revision 的完整快照，可在快照目录运行 sha256sum -c 并传入 records/base.SHA256SUMS 的绝对路径。检查点保存可训练参数、优化器、随机状态、步数、配置和数据摘要。输入或配置不一致时拒绝恢复。用 --resume --eval-split dev 或 test 可直接从达到目标步数的检查点生成。 --eval-group-limit 适合小样本诊断。

```bash
tsl score --data data/core/dev.jsonl --predictions runs/smoke-A/dev.predictions.jsonl --allow-partial
tsl compare runs/smoke-A/dev.predictions.jsonl runs/smoke-B/dev.predictions.jsonl
tsl infer --checkpoint runs/smoke-A/checkpoint.pt --input visible.jsonl --out runs/answers.jsonl
python scripts/extension_check.py --output runs/extension-cpu.json
```

独立推理入口接受仅含 input、query、question 和可选 id 的 JSONL。它输出未经修补的 decoded 文本，不需要监督标签。

核心门槛满足后，可单独启动扩展训练。每组仍使用自己的输出目录，训练共享同一个扩展 manifest。

```bash
tsl train --config configs/extension.json --data data/extension --variant A \
  --device cuda --out runs/extension-A --eval-split dev
tsl train --config configs/extension.json --data data/extension --variant B \
  --device cuda --out runs/extension-B --eval-split dev
```

## 联合正控制 CPU 诊断

```bash
python scripts/joint_diagnostic.py --data data/core --out runs/joint-diagnostic
```

无网络时，可用 --source 传入已校验的固定基座快照。诊断筛出同一场景的四条目标量题和四条观测量题，按门槛决定是否重训输出顺序消融或进入八个开发场景。两组共享同一条抽样序列。原始预测、检查点、逐步日志、筛选 manifest 和阶段状态写到指定的新目录。总墙钟预算为 60 分钟。 [CPU 诊断实测](docs/joint_diagnostic.md)

CPU 后续诊断复用已有检查点来测试正确证据前缀，再用相同八条题从固定基座重训显式方向证据。只有同一配置下两组都达到 8/8 时，后续入口才接受该状态文件并在已冻结的八个开发场景上运行。正常评分和干预评分分别记录。 [趋势方向组合实测](docs/trend_progress.md)

```bash
python scripts/evidence_prefix_diagnostic.py --source /path/to/base-snapshot --out runs/evidence-prefix
python scripts/trend_progress.py --data data/core --out runs/trend-trace-mini
```

显式步骤配置使用 `trend_trace: true`。通过 `tsl score --trend-trace` 可离线复评分，并用 `scripts/trend_failure_components.py` 分别检查端点、映射、两个方向和答案。

## 纯文本规则与张量迁移

```bash
python scripts/train_rule_curriculum.py --out runs/rule-curriculum-base
python scripts/rule_tensor_transfer.py --data data/core --out runs/rule-tensor-transfer \
  --language-init runs/rule-curriculum-base/language-init.pt \
  --text-result runs/rule-curriculum-base/status.json
```

第一条命令评估规范八题，再检查未见措辞。另一命令校验两级通过记录与共享检查点摘要，才启动 A/B 张量训练。需要离线快照时统一通过 --source 提供。 [纯文本实测与门槛](docs/rule_curriculum.md)

## Google Colab

当前 Colab A/B 固定使用 Qwen3.5-4B 的文字主干，默认申请 A100。A100、H100 和 L4 使用 BF16 基座，T4 使用 NF4 权重和 FP32 计算。两组采用同精度、末四层 FFN 的 FP32 LoRA 和关闭思考模式的官方聊天模板。两组各训练 800 步并评估冻结的 48 个开发场景。样本内门槛以下的开发结果用于探索性比较。正式测试须通过样本内和开发门槛。 [固定模型版本](https://huggingface.co/Qwen/Qwen3.5-4B/tree/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a)

```bash
python scripts/package_run.py --output runs/input.tar.gz
python scripts/colab_controller.py --auth adc --gpu A100 --out runs/colab-pilot
```

请在装有官方 google-colab-cli 0.8.0 的环境运行。可加 --probe-only 先查询会话与账户用量。凭据通过 Colab CLI 支持的 ADC 或 OAuth 提供。首次 OAuth 须由账户持有人完成。ADC 先按官方技能配置包含 colaboratory、userinfo.email、openid 和 cloud-platform 的权限范围，再验证 colab --auth=adc sessions。脚本不自动购买配额。手动运行入口是 [Colab notebook](notebooks/Tensor_Semantics_Lab.ipynb)。 [官方操作文档](https://github.com/googlecolab/google-colab-cli/blob/main/skills/colab-operator/SKILL.md)

分配成功后，控制器安装依赖、校验输入、执行样本内验证与成对训练，并记录实测吞吐。本流程以固定步数和评估门槛控制实验规模。控制器下载并验证归档，终止本次会话，再查询释放状态。分配超时后查询服务器并记录尚未确认归属的分配。正式模型扩展须通过核心门槛并单独安排预算。

冻结检查点读出、thinking 零样本对照及复现命令见 [Qwen 张量理解瓶颈诊断](docs/qwen_bottlenecks.md)。

首轮 Matrix 趋势答证结果见 [Qwen 趋势答证实测](docs/qwen_evidence_experiment.md#首轮实测)。新的真实数据研究见 [高维金融张量与候选表达式预筛选实验](docs/qwen_market_experiment.md)。

## API＋工具

复制 configs/api.json，设置明确的 HTTPS Chat Completions 兼容 endpoint、model、用量单价、预算和请求上限。以环境变量 TSL_API_KEY 提供已配置凭据。缺一项时记录 not_run。适配器依赖供应商返回逐次 usage，以便据实估计金额。出现计费未知的响应时终止运行。

```bash
python -m tensor_semantics.api --config configs/api.json --test data/core/test.jsonl --out runs/api
```

工具可读取原值、计算窗口统计、换算单位，或执行模型明确构造的 AST。API 适配器按同一评分规则评估最终生成，并记录工具调用名、参数和结果。使用 `--no-tools` 运行同一接口的无工具对照。
