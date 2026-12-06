# Qwen3.5-9B 直接感知金融张量

同一份完整对象可以用来提问、自由描述和连续追问。模型看到日期、列名、字段定义、单位、观测值和缺失位置。问题出现在对象之后，编码器接收的输入与所问问题无关。矩阵保留时间与行业两个轴。每周行业收益样本保留当周的全部成员和重复值，组内顺序没有时间含义。空集合、含一个缺失成员的集合和含一个观测零的集合有不同表示。原项目带 `mask` 和 `lengths` 的多字段金融输入可直接用于对话。[实验方案](../records/qwen-evidence/perception-744/protocol.json) · [对象渲染](../scripts/qwen_perception_interface.py) · [对话入口](../scripts/qwen_perception_chat.py)

## 行业与无序集合留出

在同一批完整对象上，连续接口答对了 56/72 道矩阵题和 66/72 道无序集合题。逐值文本分别为 50/72 和 72/72。两路同时答对 108 道，各有 14 道只有本路答对。每个完整场景有两个相反问法和三种输入，六问全对才计入最后一列。[1,560 条原词表生成的独立复算](../records/qwen-evidence/perception-744/primary-results.json)

| 同一 9B 的输入或适配方式 | 判断正确 / 144 | 原始与改数都对 / 48 | 原始与重排都对 / 48 | 完整场景 / 24 |
| --- | ---: | ---: | ---: | ---: |
| 预先整理的事实描述 | 129 | 38 | 41 | 17 |
| 完整原值文本 | 122 | 36 | 39 | 15 |
| 遮住数值 | 72 | 0 | 24 | 0 |
| 历史单值转录双槽 | 84 | 13 | 18 | 3 |
| **完整对象训练后的连续双槽** | **122** | **34** | **34** | **11** |
| 同一新双槽加语言 LoRA | 116 | 33 | 34 | 12 |
| 共享尺度的精确整数文本 | 98 | 21 | 27 | 5 |
| 学习的数位嵌入 | 99 | 21 | 28 | 5 |
| 保留符号和位数，遮住数字 | 82 | 12 | 24 | 4 |

有 40 对改数输入的全部文字、槽位、可见位和成员结构相同，只有连续数值载荷不同。主模型在其中通过 26 对，历史双槽 7 对，完整原值文本 28 对。主模型相对历史双槽在 16 个场景的正确数提高，8 个持平。按场景配对自助抽样，整板正确率增量为 26.4 个百分点，描述性 95% 区间为 17.4 至 36.1 个百分点。样本中 20 个场景取自真实日收益或周集合，4 个为合成测量集合。自然场景有 2,535 次源日期与行业坐标曝光，包含 2,534 个不同坐标。完整 60×30 大表只有一个留出场景。[配对与结构控制](../records/qwen-evidence/perception-744/primary-results.json) · [来源重叠审计](../records/qwen-evidence/perception-744/sampling-audit.json)

矩阵和无序集合的错题分别由语言模型逐条对照源数据复核，共 22 题。可见证据中，9 题有足以解释结论错误的读数或坐标绑定问题，5 题读出了决定性证据却推错或给出相反结论，其余 8 题的可见推导不足以定位。一个例子是模型正确认出 2021-12-07 和 2021-12-14 都是 Oil 高于 Util，最终却判断领先者被反超。[矩阵错题](../records/qwen-evidence/perception-744/primary-matrix-errors.jsonl) · [无序集合错题](../records/qwen-evidence/perception-744/primary-set-errors.jsonl)

独立复训沿用相同的单值初始权重、优化器和 256 步预算，更换上下文层初始化及抽样种子。种子 746 答对 97/144，改数两侧都对 19/48，40 对纯数值干预通过 12 对，完整场景通过 3/24。种子 744 的对应结果为 122、34、26 和 11。两次各看过 256 个训练对象，重叠 126 个，其中 52 个承担了相同的训练目标。两个种子都比历史双槽更能响应数值变化，改善幅度对这次训练抽样和初始化敏感。[逐场景对照](../records/qwen-evidence/perception-744/replication-results.json) · [复训权重和曝光顺序](../records/qwen-evidence/perception-744/gpu/replication/fit)

## 跨来源和绝对尺度

国债面板使用 12 个真实周窗口的 2 年、5 年和 10 年期年化收益率。每种输入都回答相同的期限关系、期初期末重新定价和同日数据充分性问题。下表另列 16 对遮罩与槽位结构完全一致的数值干预，避免把识别缺失标记计作分辨细小利率变化。[国债逐题复算](../records/qwen-evidence/perception-744/treasury-results.json)

| 输入 | 判断正确 / 72 | 原始与改数都对 / 24 | 结构相同的数值干预都对 / 16 |
| --- | ---: | ---: | ---: |
| 完整原值文本 | 72 | 24 | 16 |
| 连续双槽 | 53 | 11 | 3 |
| 学习的数位嵌入 | 70 | 23 | 15 |
| 共享尺度的精确整数文本 | 70 | 23 | 15 |
| 仅保留系数符号和位数 | 47 | 7 | 0 |
| 遮住数值 | 32 | 0 | 0 |

连续双槽对同日报价是否充分答对 24/24，在 5 年期重新定价上答对 12/24，8 对应翻转的输入两侧都对为 0 对。另从上述面板固定取四周，把每个观测收益率都除以十。共享整数系数逐格相同，公共指数减一。连续双槽、数位嵌入和原值文本都在 8/8 对上正确响应绝对水平变化。当前缺口集中在相近数值的区分和可靠引用。尺度诊断复用了四周数据。[尺度设计](../records/qwen-evidence/perception-744/scale/design.json) · [尺度结果](../records/qwen-evidence/perception-744/scale-results.json)

在 5×3 常数矩阵中只把中心格提高 0.01，基准值 0 附近的双槽嵌入相对位移为 71.8%，基准值 4.5 附近为 0.40%。后者在 8,192 个 BF16 分量中仍改变了 4,851 个。相同的一基点变化进入了接口，其在嵌入空间内的距离随数值水平显著变化。这项固定邻域测量只描述输入几何，无法单独定位生成错误。[数值接口分辨率](../records/qwen-evidence/perception-744/representation-resolution.json)

四个原始重定价窗口的实际首尾变化分别为 +13、−15、+2、−26 个基点。6 月 10 日至 14 日，五年期收益率从 4.48% 降至 4.22%。连续接口找对了日期，却在两个问法中分别引用 4.30%→4.35% 和 4.30%→4.50%，都判为上升。即使变化达到 26 个基点，这一错误也会出现。[原始端点](../records/qwen-evidence/perception-744/treasury-repricing-evidence.json) · [该条件的原生回答](../records/qwen-evidence/perception-744/gpu/treasury/baselines/soft/predictions.jsonl)

## 相同追加步数和尺度增强

两组从同一主检查点再训练 192 步。逐步复核确认，源对象、坐标、目标类型和学习率均相同。增强组仅在一半更新中给整个字段的观测值施加共同的缩放与平移，平移量取自训练集中同单位的观测。矩阵和集合、抄数和描述四个组合各增强 24 次。两次实际优化分别用时 162.7 和 162.5 秒。[预先登记](../records/qwen-evidence/perception-744/scale-continuation-protocol.json) · [训练轨迹配对](../records/qwen-evidence/perception-744/scale-continuation-training-audit.json)

| 输入或训练 | 新行业判断 / 60 | 纯数值改动两侧都对 / 20 | 新国债判断 / 72 | 纯数值改动两侧都对 / 16 |
| --- | ---: | ---: | ---: | ---: |
| 完整原值文本 | 46 | 12 | 72 | 16 |
| 遮住数值 | 30 | 0 | 32 | 0 |
| 256 步主检查点 | 46 | 12 | 58 | 6 |
| 原分布续训 192 步 | 46 | 11 | 52 | 3 |
| 加入尺度增强续训 192 步 | 45 | 12 | 50 | 0 |

行业取 2017–2020 年的 10 个新场景，国债取前轮未用的 12 周。增强相对普通续训在行业上少答对 1 题，在国债上少答对 2 题。三个连续接口在新国债的五年期重定价上都答对 12/24，8 对应翻转的输入均未两侧都对。全对象尺度增强在这次配对实验中没有改善跨来源数值利用。[行业逐项结果](../records/qwen-evidence/perception-744/fresh-industry-scale-results.json) · [国债逐项结果](../records/qwen-evidence/perception-744/fresh-treasury-scale-results.json) · [两组权重和原答](../records/qwen-evidence/perception-744/gpu/scale-continuation)

## 同一金融对象里的两个真实字段

每个季度原样取 2025 年最初五个共同交易日、30 个行业的市值加权和等权组合收益，共 300 个观测值。模型读取匿名字段名、两份加权定义和整张表。四个季度分别保留发表数据、仅交换数值、仅交换定义、同时交换定义和数值、调换完整字段展示顺序。12 个原始判断中有 7 个应随单项交换翻转，其余包含方向一致的判断和一次胜负打平。[源数据和干预](../records/qwen-evidence/perception-744/multifield/design.json) · [独立评分](../records/qwen-evidence/perception-744/multifield-results.json)

| 输入 | 判断正确 / 60 | 仅改数，两侧都对 / 7 | 仅换定义，两侧都对 / 7 | 两种独立干预连同原题全对 / 7 |
| --- | ---: | ---: | ---: | ---: |
| 全字段的派生事实表 | 42 | 3 | 1 | 1 |
| 完整原值文本 | 44 | 3 | 2 | 1 |
| 遮住数值 | 31 | 0 | 0 | 0 |
| 连续双槽 | 39 | 0 | 1 | 0 |
| 数位嵌入 | 46 | 4 | 4 | 3 |

连续双槽在同日两份行业收益是否同号上答对 20/20。这一关系与哪份数据叫作市值加权无关。问及不同加权方式的下跌行业广度和相对胜负时，它分别答对 11/20、8/20。语言端的事实表也出现了解读错误。第一季度 Food 的五日记录给出等权 2 胜、3 负、0 平，模型在理由里将 2 和 3 解作百分比收益。单字段成功、跨字段数值比较、按定义解释金融行为，各有不同的实测边界。[四种同题干预](../records/qwen-evidence/perception-744/multifield-pairs.json) · [各条件原答](../records/qwen-evidence/perception-744/gpu/multifield)

在每组 12 篇自由说明中，匿名审阅认定连续双槽有 8 篇包含受数据支持的观察，7 篇含具体错误，只有 1 篇明确作出了归属正确的跨加权方式比较。完整文本相应为 12、7、5 篇，数位嵌入为 8、5、0 篇。闭式比较成绩和自由说明中主动提出的比较衡量不同的行为。[60 篇逐项盲审](../records/qwen-evidence/perception-744/multifield-reviews) · [分组结果](../records/qwen-evidence/perception-744/multifield-open-results.json)

双字段连续输入占 1,480 个对象位置，原值文本占 2,149–2,228 个。完整原值文本超过评估器的 2,048 位置分支阈值，72 次请求均采用对象前缀缓存，连续接口全部可以跨对象组批。72 次实测分别耗时 626.1 秒和 99.7 秒。这一时间差包含批处理路径的影响。[完整输入、显存与执行方式](../records/qwen-evidence/perception-744/multifield-costs.json)

## 开放说明的可靠性

在两个行业留出对象及其改数、重排视图上，每种模型回答 6 个自由描述和 6 个独立追问。按真实数据进行匿名模型审阅，连续接口的 12 段中有 11 段至少给出一项有依据的观察，12 段都包含具体错误，6 个定向追问达到完整精度的为 0 个。数位嵌入的相应计数为 12、6、6，逐值文本为 12、7、6。指标可以重叠。例如 Rtail 从 2024-06-12 的 0.24 降到 06-25 的 −0.70 个百分点，连续接口写对日期和方向，引用成了 0.28 与 −0.77。这些答复来自两个基础对象，适合核对能力边界。[盲审与分母](../records/qwen-evidence/perception-744/primary-open-results.json) · [逐段矩阵核对](../records/qwen-evidence/perception-744/primary-open-matrix-review.jsonl) · [逐段集合核对](../records/qwen-evidence/perception-744/primary-open-set-review.jsonl)

另外三个国债周及对应视图共 9 段开放说明。连续接口有 8 段包含正确的局部观察，数位嵌入有 9 段，两路都在 9 段中给出了至少一项与源数据冲突的细节。准确给出一道期限比较和写出一整段经得起核对的分析，在这轮实测中有明显差距。[国债逐段核验](../records/qwen-evidence/perception-744/treasury-open-results.json)

中文连续对话另外使用行业矩阵与周收益集合各一份，并各自改数。逐值文本、连续双槽、数位嵌入各跑 4 段对话。第二轮均能针对自己的第一轮说明作答。按源数据匿名核对，24 个单轮回答各自同时包含正确观察和具体错误。12 个后续回答里只有数位嵌入的 1 个明确纠正了先前事实错误。用户可以自由追问，肯定的语气和自我复核都不足以保证细节准确。[连续对话核验](../records/qwen-evidence/perception-744/dialogue-results.json) · [原生连续双槽与文本对话](../records/qwen-evidence/perception-744/gpu/dialogue/predictions.jsonl)

## 完整输入和推理开销

按主留出的 144 个判断和 12 个开放问题累计。首轮输入位置包括字段、轴、日期、单位、所有观测和问题。总输入位置还包括模型补写结论时再次读入的对象和自身证据。耗时覆盖同组的首轮与收尾推理，模型加载时间另记。连续接口的首轮位置比逐值文本少 29.3%，计入收尾后少 31.1%。[逐题开销](../records/qwen-evidence/perception-744/primary-results.json)

| 输入 | 首轮位置 | 含收尾的总输入位置 | 推理秒数 | 峰值已分配显存 GiB |
| --- | ---: | ---: | ---: | ---: |
| 完整原值文本 | 128,778 | 240,857 | 274.2 | 18.80 |
| 连续双槽 | 91,002 | 166,050 | 238.6 | 18.33 |
| 数位嵌入 | 109,536 | 231,000 | 277.5 | 18.50 |

主留出的 72 个对象视图合计含 7,890 个可见数值、39 个缺失成员和 36 个空格集合，42 个可见值为零。连续接口将数值转为 float32，按各字段原单位计算，最大绝对舍入误差为 0.00000153。108 次观测落在历史插值结点区间以外，按端部区间线性外推。数位接口在 19,047 个数位位置上的最大权重全部指向正确数字。这些是模型输入的保真测量，模型引用或解释这些值的准确性见开放说明和国债留出。[输入逐项核验](../records/qwen-evidence/perception-744/fidelity-holdout.json)

## 训练了什么

| 训练条件 | 接受的监督 | 更新范围 |
| --- | --- | --- |
| 完整对象上的连续双槽 | 在同一对象上对齐逐值文本与数值分支的第八层逐格状态。交替重建三个坐标和蒸馏冻结 Qwen 写自由描述时开头 12 个 token 的分布。 | 256 步，256 个完整对象，1,339,456 个数值参数。语言权重冻结。 |
| 连续双槽加语言 LoRA | 每步用原对象与保持轴、遮罩的数值平移对象，各生成对应的原值或短描述。损失强调随测量值改变的目标 token。训练描述包含单列范围、局部快照和无序样本的成员。 | 192 步，192 个训练对象及对应干预，只更新第 32 个语言块的 1,277,952 个 LoRA 参数。沿用上一行的数值权重。 |
| 共享小数尺度的数位嵌入 | 每个对象取一个十进制公共尺度，将原值精确写成有符号整数系数。根据系数和当前数位计算连续周期特征，学习十个原生数字嵌入的混合权重。整个训练过程只用原始训练数字和数位拼写。 | 576 个对象，18,833 个观测值，45,209 个数位。CPU 拟合，Qwen 权重冻结。 |

三种方法均使用 Qwen 原有词表生成答案。双槽直接接收原值和可见位，并引入同格、同日与同列的上下文。数位嵌入借用了 Qwen 已学会的十进制数字表示。它有两个同布局对照，一个显示精确整数系数，一个保留符号、位数、尺度和缺失位置，并把每个数位换成相同的平均嵌入。这两个对照可以检验普通文本解释了多少效果，以及模型额外用到了多少数位内容。[连续接口训练](../scripts/qwen_perception_fit.py) · [语言适配训练](../scripts/qwen_perception_grounded.py) · [数位映射训练](../scripts/qwen_perception_places.py)

训练对象来自 2000–2014 年日频行业收益、按行业和周组成的无序日收益样本，以及独立生成的测量集合。开发取 2015–2016 年，行业留出取 2021–2024 年。每个开发和留出面板均有六种用途、24 个场景，每个场景包含原对象、同题改数和列名随列一起置换三种输入。样本按能形成有意义干预的条件选取。另有 12 个未参与训练或选型的美国国债周窗口，检验跨来源使用。[数据设计与摘要](../records/qwen-evidence/perception-744/data/design.json) · [国债面板](../records/qwen-evidence/perception-744/treasury/design.json)

## 为什么要允许模型先写依据

直接给出两个数，让同一冻结基座写出操作数并判断，18 道全部严格正确。换成完整对象，直接判断时，派生事实描述、完整数值文本、遮住数值、旧双槽、新双槽分别答对 85、75、71、73、70 道，分母均为 144。连续接口的错误同时涉及作答方式和对输入的利用，单看这个分数无法定位原因。[原生标量答复与判分](../records/qwen-evidence/perception-744/gpu/expression/scalar.predictions.jsonl) · [780 条直接作答的独立复算](../records/qwen-evidence/perception-744/direct-dev.json)

在预先选定的 72 道开发题上，让模型先写依据再判断。事实描述组首轮给出 48 个可解析结论，其中 46 个正确。其余 24 个没有可解析结论，有些已经写出了判定所需的比较。由此固定了统一的收尾规则。完整保留首轮证据，对缺少结论的回答接上 `Answer:`，在相同输入和自身证据上由原词表再生成最多八个 token。有效结论直接计分，每题均进入分母。开放回答独立保留完整文本并核对证据。[开发校准](../records/qwen-evidence/perception-744/evidence-first-calibration.json) · [收尾协议](../records/qwen-evidence/perception-744/completion-protocol.json) · [开放回答核验方法](../records/qwen-evidence/perception-744/open-review-plan.json)

## 数值接口和语言端各有什么作用

同一冻结语言模型在 24 对开发改数题上，完整文本答对两侧 19 对，历史双槽 5 对，完整对象训练后的双槽 15 对。仅从新检查点移除同格、同日和同列的上下文增量，保留已更新的单值嵌入表，成绩降到 8 对。固定完整数值接口、启用新训练的语言 LoRA 后是 12 对。上下文增量对这套已拟合接口的行为有贡献。语言权重和数值接口相互配合，单项消融给出的是对应条件下的差值。[逐题配对与消融](../records/qwen-evidence/perception-744/calibration-attribution.json)

共享尺度的精确整数系数通过 15/24 对，学习得到的数位嵌入通过 14/24 对，保留符号和位数的遮蔽对照通过 8/24 对。数位嵌入在这批完整对象上的 28,878 个开发数位最大权重都落在源数字上，精确引用的定向追问通过 6/6，连续双槽通过 2/6。两种输入都能生成有依据的开放观察，也会在同一段回答中给出错误细节。选择连续双槽作为主模型，数位嵌入作为独立对照，在行业与国债留出生成前固定全部权重摘要。[数位与精度审计](../records/qwen-evidence/perception-744/fidelity-dev.json) · [开发开放回答盲审](../records/qwen-evidence/perception-744/open-calibration-review.json) · [选型记录](../records/qwen-evidence/perception-744/selection.json)

## 使用和复算

`QWEN9` 指向清单固定的原始 9B 快照。主模型由这个基座和一份数值适配器组成。对话程序接受任意自然语言问题，多次传入 `--question` 可以连续追问。比较数位嵌入时使用 `--arm place --codec "$R/places/codec.pt"`。语言端消融另有单独的权重，可在 `--arm soft` 下传入 `--language "$R/gpu/grounded/language.pt"`。[对话实例与原生输入](../README.md#当前实验) · [冻结权重摘要](../records/qwen-evidence/perception-744/selection.json)

从仓库根目录复跑主条件和校验已归档的同题生成，可使用下列命令。离线评分重新解码保存的 token，校验每个输入包和预测文件的摘要，再按场景配对。`--audit-structure` 额外计数遮罩、槽位或符号位数完全相同的改数对。[完整留出运行参数](../records/qwen-evidence/perception-744/holdout-plan.json) · [复算程序](../scripts/qwen_perception_report.py)

```bash
R=records/qwen-evidence/perception-744
python -m scripts.qwen_perception_eval --base9 "$QWEN9" --data "$R/data" --split test \
  --arm soft --adapter "$R/gpu/fit/adapter.pt" --answer-style evidence \
  --finish-incomplete --open-tokens 384 --batch-objects --batch-size 12 --out runs/perception-replay
python -m scripts.qwen_perception_report --tokenizer-dir "$QWEN9" --data "$R/data" --split test \
  --arms text="$R/gpu/primary/baselines/text" blank="$R/gpu/primary/baselines/blank" \
  trained="$R/gpu/primary/baselines/soft" --audit-structure --out runs/perception-verified.json
```

复训主数值接口使用 `python -m scripts.qwen_perception_fit --base9 "$QWEN9" --train "$R/data/train.jsonl" --out runs/perception-fit --steps 256 --seed 744`。训练程序默认从归档的单值转录权重开始。每次更新记录源对象行号、监督类型、损失和显存，完整导出可独立加载。[数值训练配置与轨迹](../records/qwen-evidence/perception-744/gpu/fit) · [语言端训练配置与轨迹](../records/qwen-evidence/perception-744/gpu/grounded)

普通续训和尺度增强使用以下同一入口。将 `affine` 换成 `none` 并指定另一个输出目录即可复跑同预算对照。远程计划中的 `qwen_perception_continuation_fit` 是这份训练文件在已运行会话中的副本。全量训练直接从历史单值权重开始，在上述主训练命令中使用 `--steps 576` 和 `--seed 744` 或 `--seed 746`。[续训计划](../records/qwen-evidence/perception-744/scale-continuation-plan.json) · [完整曝光方案](../records/qwen-evidence/perception-744/coverage-protocol.json)

```bash
python -m scripts.qwen_perception_fit --base9 "$QWEN9" --train "$R/data/train.jsonl" \
  --initial "$R/gpu/fit/adapter.pt" --steps 192 --seed 747 --scale-augmentation affine --out runs/perception-affine
python -m scripts.qwen_perception_open_fit --base9 "$QWEN9" --train "$R/data/train.jsonl" \
  --initial "$R/gpu/fit/adapter.pt" --steps 96 --seed 749 --objective contrast --out runs/perception-caption-contrast
```

开放描述的训练对照使用 `--objective absolute`。两个条件共用同一原值文本教师、同一组逐 token 前缀、原张量和对应的改数视图。`--adapter` 可以直接加载任一条件的 `adapter.pt` 进行自由对话。[开放描述方案](../records/qwen-evidence/perception-744/open-alignment-protocol.json) · [训练入口](../scripts/qwen_perception_open_fit.py)
