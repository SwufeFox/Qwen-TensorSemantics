# Tensor Semantics Lab

本项目研究语言模型如何直接观察数值张量，用同一份金融 Matrix 或无序 Vector 回答不同问题、描述整体特征并接受追问。完整输入保留数值、轴标签、字段定义、原始单位和缺失信息。项目包含连续数值接口、逐值文本和时序补丁对照，以及独立核验表达式的 AST 执行器。

## 当前实验

冻结的 Qwen3.5-9B 能用连续双槽中的数值举例，但还不能稳定概括完整张量。第 769 轮按日期取下一个 20 日窗口，在固定各期限数值集合、极值和首尾的条件下改变日期配对。让模型自由比较，再交换两表顺序。原值文本在两种轴布局下都只在原表放前时指出整体差异。双槽有一次认出长期限的跨表差异更小，同一回答也报出了不存在的缺失。DeepSeek Max 读取完整原值文本，两次都认出跨期限同步性和排序稳定性发生变化。样本有限，不能把跨模型差异归因于编码器。[顺序复验](docs/qwen_tensor_perception.md#按日期复验整体判断与表序) · [原始回答与算力](records/qwen-evidence/perception-replication-769/resources.json)

早期双槽在两个窗口的 4 次自选举证中，3 次点名的位置是全表 150 个位置中数值唯一最近的位置。两种旧对齐训练没有显示出可复现的整表收益。本轮沿用原父权重，没有新增训练。[近似定位](docs/qwen_tensor_perception.md#连续双槽中的近似证据能定位到哪里) · [权重迁移](docs/qwen_tensor_perception.md#旧适配器在完整思考下能否迁移) · [轴布局与采样](docs/qwen_tensor_perception.md#轴布局和生成随机性分别影响什么)

主线先测基座在完整输入和原生思考下能做什么。Qwen3.5-9B 的对话与面板评估默认使用模型自带的思考模板，留出完整提示之后全部可用的 262,144 位置上下文。回答要求限制的是交付形式，内部推理不设短上限。先比较精确文本、冻结数值通路、既有适配器与相同权重的遮数输入。算力受限时减少成组窗口，保留每次推理自然结束的机会。现有短预算结果按原协议解释，暂缓新增训练。[原生思考与输入保真](docs/qwen_tensor_perception.md#原生思考与输入保真)

## 强文本参照

未在本项目做适配的 DeepSeek V4.1 Flash 1214 读取完整原值文本，自选一条关系并举证。24 份输入来自 6 个独立窗口。关闭思考、上限 384 词元时两轮盲评分别通过 8 和 9 份。开启 `max` 并放宽上限后，两轮均通过 21 份，其中 18 份只在作答所见的那份数据上成立。`max` 仍限 384 时全部截断，没有正文。这个对照说明，考察数值接口之前，应先确认基座能在适当的思考预算下用精确文本完成任务。[思考预算、干预和成本](docs/qwen_tensor_perception.md#完整数值文本与思考预算) · [逐次响应](records/qwen-evidence/perception-deepseek-759/responses.jsonl)

## 自主复核实验

758 轮保留了 T4 上两组已完成的 NF4 短预算对照。9B 对 48 份草稿与张量的配对全部选择修改，包括原本正确的 4 份。两轮评阅分别确认 4 和 3 份错误草稿保留原主题并改到整段有据，等预算重写均为 1 份。三组未开始的短预算对照已撤下。这些记录只能说明量化直答条件下的表现。[复核方案与历史复评](docs/qwen_tensor_perception.md#自主说明写完后模型能否发现并改正错误) · [分配记录](records/qwen-evidence/perception-recheck-758/resources.json)

## 候选句和模型实际写出的说明

757 轮在同一批完整张量上比较了关系词分数、整句概率和模型实际写出的说明。**模型常先写数字，能从回答推得正确方向也不保证数字有据。** 给出两个行业名和统计量后，冻结数位 9B 的 32 段续写有 12 段直接说对方向，另有 17 段可从回答中推得正确方向，整段有充分依据的只有 4 段。改用从未居首尾的行业后，三项分别为 9、16、5。让模型完全自主选题，五组均未在同一份表的两种行序下同时写出整段有据的说明。保留默认模型。[评估与成本](docs/qwen_tensor_perception.md#模型在比较词之前想写什么) · [续写和自主说明](records/qwen-evidence/perception-judgment-757/review/) · [原始预测和回执](records/qwen-evidence/perception-judgment-757/)

## 改变行序和数值归属

756 轮训练了两份 Qwen3.5-9B 语言适配器。加上名称对比后，能凭关系认回来源的回答从 20/28 增至 26/28，整篇有据仍为 4/28。各组都没有一对行业说明在两种行序下整篇通过。原诊断对两个双字段窗口取错了等权列。按字段定义更正后，冻结数位和精确文本在 64 次两词偏好中有 63 次一致。两组各有 3/8 个窗口在全部数值分配、表格行序和主语顺序下选对，两份新权重各为 1/8。[研究报告和勘误](docs/qwen_tensor_perception.md#数字是否真的影响了比较) · [逐段回答](records/qwen-evidence/perception-view-756/review/delivered.jsonl) · [训练权重](records/qwen-evidence/perception-view-756/models.json)

## 同一张量换行序的对照

755 轮已在 L4 上完成两份 9B 语言适配器训练，峰值显存各 16.70 GiB。两组都见过同一表的两种行序，一组额外约束下一词分布。**分布更接近，没有带来更可靠的自由说明。** 六个留出行业窗口在换行序和换数据后都表现出较低的平均分布差异。冻结基座、双视图交叉熵和增加一致性约束的模型，分别有 5、2、1 对说明保留共同真实关系、没有相互矛盾且均自然结束，每组 12 对。没有一对的两段解释都完全有据。保留原默认模型。[训练与复验](docs/qwen_tensor_perception.md#同一张量换行序后能否给出一致的解释) · [末步权重](records/qwen-evidence/perception-view-755/models.json)

## 独立窗口的轨迹换名检验

754 轮换用 1990、1991 年的八个窗口，把 198 条有观测的完整轨迹分别换到别的行业或期限名下，不给模型指定主题。先举证组有 4/16 段整段有据，冻结数位和文本各 3/16，先结论组 2/16。**先举证组通过的四段全部来自改数表，五组都没有一个窗口两侧同时通过。** 先结论组还在 14/16 段中重复了整段回答。没有证据支持替换默认模型。[新窗口与输出复核](docs/qwen_tensor_perception.md#把完整轨迹换到别的名称下) · [逐段输出](records/qwen-evidence/perception-transfer-754/review/delivered.jsonl)

## 相同证据的顺序对照

753 轮把完全相同的观测和结论按两种顺序训练。**先写证据的优势集中在关键观测缺失时。** 16 个关键缺失输入中，先写证据与先写结论分别有 12 和 5 次正确指出缺失对象并保留判断。16 个可答输入只差 1 次。先写证据组有 3/8 个窗口的四项判断全对，但换用更严格的口径后为 2/8，四段解释全部有据仍为 0/8。无指定主题的说明在续写后也未见改善。保留默认模型。[逐项对照和原表复算](docs/qwen_tensor_perception.md#相同证据放在结论前后) · [权重索引](records/qwen-evidence/perception-order-753/models.json) · [算力记录](records/qwen-evidence/perception-order-753/resources.json)

## 改变证据可用性的训练

752 轮用 36 个完整行业窗口训练了两份 9B 语言适配器，同一问题下改变比较方向和证据是否可用。**正确配对训练增加了有依据的拒答，也损失了原有的比较能力。** 放宽回答长度后，冻结数位基座在 16 个可答输入上选对 13 次，训练组只对 2 次。16 个关键缺失输入上，正确指出缺失方并拒答的次数从 0 增至 7。自选主题的 16 段说明中，训练组有一段全篇有据，但两张表都支持这段话，不能用它区分来源。两份新权重仅供实验，默认模型不变。[训练、留出和逐题核验](docs/qwen_tensor_perception.md#教模型判断证据是否齐全) · [权重索引](records/qwen-evidence/perception-support-752/models.json)

## 自选问题的对照

751 轮让冻结的 Qwen3.5-9B 看完整张量，自选一个问题，再把同一问题分别交给原表和改数表。数位组的 16 对回答全部随数值改变，遮数位后每对都逐词元相同。**先提问没有改善自主说明。** 在出题的那张表上，一次直接说明有 5/16 段完整合格，先提问再用数位或精确文本回答都是 0/16，两阶段输入位置增至 2.03 倍。即使明确询问证据够不够，两种输入也都会把五天全缺的报价说成五天齐全。沿用原默认权重。[方法、边界与原值核对](docs/qwen_tensor_perception.md#自选问题能否帮模型看清证据) · [匿名评分和逐题记录](records/qwen-evidence/perception-question-751/review)

## 自主说明的训练对照

在 750 轮，模型先看完整张量，自选要说明的关系，再分别用原稿和独立核验过的修订稿训练。两组在 1994、1995 年的新窗口上各生成 16 段回答。修订稿组的无依据推断从原稿组的 5 段减至 1 段，整段合格却从 4 段变为 3 段，冻结基座为 5 段。三组都没有在同一窗口的原表和改数表上同时通过。保留训练权重和全部失败记录，默认模型不变。[修订稿对照与原值复算](docs/qwen_tensor_perception.md#修订自主说明后再训练) · [检查点索引](records/qwen-evidence/perception-revision-750/models.json)

## 给定陈述时的核验能力

已补回上次停机时未保存的两组事实核验训练。固定 Qwen3.5-9B 和完整输入，同一批 32 道定性判断题，冻结数位模型直接回答时对 17 道，先举证再判断时对 29 道，其中 26 道的解释也通过核验。真实标签微调组先举证时答对 30 道，连同解释通过 25 道。遮掉数位后没有一段连同理由通过。这组诊断同时改变了指令和输出预算。它表明数值证据能用于核验已有陈述。

**自主解释仍有明显缺口。** 在另一批 16 份输入上，由模型自行选择要说明的关系，真实标签组、错配组和冻结数位组都只通过 2 段。没有证据支持把新检查点设为默认模型。[749 轮方法与实测](docs/qwen_tensor_perception.md#事实核验训练能否迁移到自由解释) · [两组权重与可用命令](records/qwen-evidence/perception-verdict-749/models.json) · [判断原答](records/qwen-evidence/perception-verdict-749/answers.jsonl) · [完整解释](records/qwen-evidence/perception-verdict-749/gpu/evidence-long)

## 数位校准和逻辑式训练对照

本轮把数值输入、关系判断和自由解释分开检验。固定 Qwen3.5-9B，只替换一个数位的嵌入，模型在相同前文下把首选整数位从错误的 `1` 改回 `0`，反向替换又恢复为 `1`。修正数位边界后，模型在 24 个窗口的 44 对不引用数字的陈述中，有 30 对的偏好随数字向正确方向移动，只有 9 对在原表和改数表上都首选真句。它能利用数值证据，但还不能可靠解释整表。[双向替换与独立复验](docs/qwen_tensor_perception.md#一个数位能否改变整段解释) · [校准后的数位权重](records/qwen-evidence/perception-decoder-746/symmetry/fit/codec.pt)

用三个随机种子比较了先学逻辑式、先学相同事实的自然语言写法和直接微调。三组自由解释均通过 3/48 段，在同一窗口的两份数据上都通过的均为零。要试用冻结语言的校准数位接口，在下方的对话命令中加上 `--arm place --codec records/qwen-evidence/perception-decoder-746/symmetry/fit/codec.pt`，省略 `--language`。746 轮语言适配器对应原数位权重，749 轮对应校准后的数位权重。[训练与原答](docs/qwen_tensor_perception.md#从已验证的命题迁移到自由说明) · [模型与加载方式](records/qwen-evidence/perception-decoder-746/models.json) · [用量](records/qwen-evidence/perception-decoder-746/resources.json)

## 此前的对照

冻结 Qwen3.5-9B 后，即使把正负号、小数点、位数和缺失位置全部固定，数值变化仍会改变模型主动讲出的关系。四个金融窗口各有原表和改数表，学习数位输入的八段说明中有七段能凭关系认回来源，五段还满足完整结束且全段定性无误。两边同时满足的只有国债窗口。连续双槽把平均首轮输入从 1,522 个位置降到 1,055 个，两边同时满足的为零。新增的两份训练权重保留为实验对照，默认检查点未变。[固定布局、原答与训练对照](docs/qwen_tensor_perception.md#只改变数字时模型能否跟着解释) · [逐样本记录](records/qwen-evidence/perception-confirm-745)

Qwen3.5-9B 可以在看到问题前读入整份金融张量，保留数值、坐标、缺失位置和字段定义。两批互不重叠的 16 个窗口都做了同题改数。盲评者凭冻结语言权重、使用数位嵌入的模型主动描述的关系，能认回 13/16 对来源。完整文本通过 16/16，遮值通过 0/16。逐段核对时，数位模型的 32 段说明全部含定性错误，完整文本也有 29 段含错。换列并同步换列名的独立检查中，连续接口的 Qwen 隐状态认回 6/8 个对象，编码器在进入 Qwen 前通过 8/8。[两批逐类结果](records/qwen-evidence/perception-744/object-alignment/disjoint-financial-open.json) · [整张量表示、自由说明与训练对照](docs/qwen_tensor_perception.md#跨重排认回整份张量)

行业与无序集合留出的 144 道判断中，默认检查点和完整原值文本各答对 122 道，独立种子复训答对 97 道。保持文字、遮罩和槽位不变的 40 对数值干预中，三者两侧都对的分别为 26、28、12 对。主权重在留出前选定，开放描述续训权重可通过 `--adapter` 单独加载。[默认权重](records/qwen-evidence/perception-744/gpu/fit/adapter.pt) · [开放描述续训权重](records/qwen-evidence/perception-744/gpu/open-alignment/absolute/fit/adapter.pt) · [训练与逐样本记录](records/qwen-evidence/perception-744)

外部 VisText 人写描述提供了独立的数据来源。保留相同的标题、轴标签和数值集合，只改变数值归属，冻结语言权重的数位嵌入在首批 32 张表上有 29 张更偏好真实来源，在后来独立入组的 16 张表上有 14 张。遮值在两批数据上都精确打平。 [来源、真值与实测](docs/qwen_tensor_perception.md#已发表的人类描述与外部数值表)

两批互不重叠的 SciGen 论文各取 16 篇，每次向同一模型提供完整原表或保持每列取值集合的改数表。在作者原文本身足以靠关系区分两表的 20 篇中，冻结的 9B 读原值文本时有 18 篇更偏好真表，原数位接口有 16 篇，对称数位接口有 17 篇。完全遮值时，32 篇的两份输入全部打平。让同一基座自己描述这批论文中的八对输入时，原值文本的 16 段都带有足以识别来源的关系，但有 14 段还含其他定性错误。[两批逐篇结果、相同权重及分母](records/qwen-evidence/perception-744/scigen-transfer/two-disjoint-cohorts.json)

在四个金融窗口的八份输入上，给冻结 9B 同样的原生思考和最终回答预算。按完整结束、凭关系认出来源且全段无定性错误计，原单位精确文本通过 6/8，同样写法的学习数位通过 5/8。把整表换成共享尺度的整数系数后，精确词元通过 5/8，学习数位通过 2/8。两个学习条件的数值权重逐位相同。原单位学习输入与文本等长，较紧凑的共享尺度平均少用 259 个首轮位置。[数值写法与嵌入的同题对照](docs/qwen_tensor_perception.md#数值表示与书写方式分别贡献多少) · [原单位数位权重](records/qwen-evidence/perception-744/object-alignment/native-thinking/decimal-notation/fit/codec.pt)

此前 744 轮余额归零时停止的复验已在 745 轮按原方案补完。两轮的训练、运行和计费分开记录。[744 封存记录](docs/qwen_tensor_perception.md#本轮结论与停机记录) · [745 用量快照](records/qwen-evidence/perception-confirm-745/resources.json)

在支持原生 BF16 的 CUDA 环境中，`QWEN9` 指向固定版本 `c202236235762e1c871ad0ccb60c8ee5ba337b9a` 的 `Qwen/Qwen3.5-9B` 快照。对话程序默认加载上面的数值检查点，`--adapter` 可指定其他已训练权重。以下命令读取原有的多字段金融输入，第二个问题会带上第一轮回答。[快照清单](records/qwen-evidence/full-matrix-qa/9b-a100-seed741/download.json) · [输入示例](records/qwen-evidence/perception-744/serving/fields.json)

对话入口和 `scripts.qwen_perception_eval` 默认使用官方通用思考采样参数。`--seed` 指定采样种子，`--no-thinking` 用于复现直接贪心基线。只有显式传入对话的 `--max-new-tokens` 或评估的 `--open-tokens` 才为相应回答设置额外诊断上限。历史强制收尾工具仅用于旧结果复算。模型未结束思考时不会把中间内容算作最终答案。

```bash
python -m scripts.qwen_perception_chat --base9 "$QWEN9" \
  --object records/qwen-evidence/perception-744/serving/fields.json \
  --question '这份记录中有哪些量？请用表中证据说明它们的关系。' \
  --question '你的哪项判断最有把握？请给出对应的日期和字段。'
```

749 轮的例子保留整张周收益表。下面的请求让模型同时检查周内时间顺序和跨周比较。省略 `--language` 及其路径即可使用同一数位接口上的冻结语言模型。[两种输入说明下的中文输出](records/qwen-evidence/perception-verdict-749/gpu/axis) · [算力记录](records/qwen-evidence/perception-verdict-749/resources.json)

```bash
R=records/qwen-evidence/perception-verdict-749
python -m scripts.qwen_perception_chat --base9 "$QWEN9" --arm place \
  --codec records/qwen-evidence/perception-decoder-746/symmetry/fit/codec.pt \
  --language "$R/gpu/verdictfit/matched/language.pt" \
  --object "$R/axis/weekly-display.json" \
  --question '请分别判断这两个说法，先引用相关观测，再逐项说明依据。第一，第一周 Coal 的收益在周内从低到高一路上涨。第二，从第一周到第二周，Coal 的最高单日收益下降了。'
```

要复跑经过整体来源配对训练的数位模型，可直接在同一入口加载数位权重和对应的语言权重。末层 LoRA 共 1,277,952 个参数，完整基座仍取上面的固定快照。[数位权重](records/qwen-evidence/perception-744/places/codec.pt) · [语言权重](records/qwen-evidence/perception-744/gpu/object-alignment/matched/fit/language.pt) · [中文对话原答](records/qwen-evidence/perception-744/gpu/object-alignment/chat.jsonl)

```bash
R=records/qwen-evidence/perception-744
python -m scripts.qwen_perception_chat --base9 "$QWEN9" --arm place \
  --codec "$R/places/codec.pt" --language "$R/gpu/object-alignment/matched/fit/language.pt" \
  --object "$R/serving/fields.json" --question '这份记录反映了哪些值得注意的关系？请用三句话说明。' \
  --question '哪一项判断最有证据支持？请指明所依据的字段及时间。'
```

A100 实测环境为 PyTorch `2.14.1+cu130`、Transformers `5.3.0`、PEFT `0.18.1`、Accelerate `1.13.0` 和 `fla-core 0.6.1`。在原生 Vector 上，默认入口与显式加载同一权重均在第 123 个生成 token 遇到聊天结束标记，两次输出逐 token 相同。[实际输入](records/qwen-evidence/perception-744/serving/unordered.json) · [默认入口原答](records/qwen-evidence/perception-744/gpu/object-alignment/first-eos/default-unordered.jsonl) · [显式加载复核](records/qwen-evidence/perception-744/object-alignment/within-object/dialogue-audit.json)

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
