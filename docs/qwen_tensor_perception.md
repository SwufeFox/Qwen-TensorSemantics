# Qwen3.5-9B 直接感知金融张量

同一份完整对象可以用来提问、自由描述和连续追问。模型看到日期、列名、字段定义、单位、观测值和缺失位置。问题出现在对象之后，编码器接收的输入与所问问题无关。矩阵保留时间与行业两个轴。每周行业收益样本保留当周的全部成员和重复值，组内顺序没有时间含义。空集合、含一个缺失成员的集合和含一个观测零的集合有不同表示。原项目带 `mask` 和 `lengths` 的多字段金融输入可直接用于对话。[实验方案](../records/qwen-evidence/perception-744/protocol.json) · [对象渲染](../scripts/qwen_perception_interface.py) · [对话入口](../scripts/qwen_perception_chat.py)

## 本轮结论与停机记录

同一个冻结 9B 能利用完整数值张量改变对关系的判断。把已学到的数位放回原单位小数，八份金融输入中有五份得到能认回来源、全段定性无误且自然结束的说明，原值文本为六份。较紧凑的多变量续训在另一组新日期上仍是 0/8。现有证据支持局部关系感知和部分跨来源迁移，通用、可靠的张量理解仍待验证。开放解释采用模型辅助的独立盲评，分母与原始回答一并保存。[原单位输入对照](../records/qwen-evidence/perception-744/object-alignment/native-thinking/decimal-notation/outcomes.json) · [新日期盲评](../records/qwen-evidence/perception-744/compact-published/financial-continuation/open-outcomes.json)

本次 Colab A100 40 GB 分配期间账户从 111.14 CU 降到 0.00 CU。已完成的各组训练合计 4,800 次优化器更新，实测优化时间约 1.04 小时，其余记录分别列出生成、模型加载和其他运行阶段。归档核验覆盖 8,872 条面板预测、234 条表达式输出、83 个对话或命令行轮次和 31 个检查点条目。可推理权重随仓库保存，28 份可恢复优化器状态在本地运行目录按摘要登记。[资源账本](../records/qwen-evidence/perception-744/resources.json) · [逐项核验与权重摘要](../records/qwen-evidence/perception-744/verification.json)

余额归零后，原会话接受了一次独立确认任务。收到停止指令时，首个窗口的精确文本条件已运行约 128 秒，输出文件为零字节。任务进程组已停止，独立确认得到 0 条预测，不计入以上成绩。2026-12-06 10:09 UTC 的服务端复核仍列出该 A100，分配保持手动释放设置。[独立确认的停机回执](../records/qwen-evidence/perception-744/object-alignment/native-thinking/decimal-notation/independent-confirmation/stop-receipt.json) · [服务端余额及分配状态](../records/qwen-evidence/perception-744/allocation-status.json)

## 同一基座能否借思考读懂完整金融张量

取四个窗口，分别来自日收益、周内无序收益、双字段行业组合和国债。每个窗口都保留原表和重排数值后的表。给冻结的 Qwen3.5-9B 同一个开放问题，让它自己决定值得向同事说明什么。每组共八份输入。完整原值文本测量同一语言基座在能按原生数字读表时可以做到什么。连续双槽和数位嵌入都在同一个基座前提供整表。[输入与权重](../records/qwen-evidence/perception-744/object-alignment/native-thinking/protocol.json)

| 输入 | 直接回答中凭关系认对且无定性错误 / 8 | 自然思考 4,096 token 内交付最终回答 / 8 | 给结论留出预算后凭关系认对且无定性错误 / 8 | 两个数值世界均交付完整、定性无误的关系说明 / 4 |
| --- | ---: | ---: | ---: | ---: |
| 原值文本 | 1 | 2 | 6 | 2 |
| 连续双槽 | 0 | 0 | 2 | 0 |
| 数位嵌入 | 0 | 0 | 2 | 0 |

三组直接回答都自然结束。启用原生思考时，达到长度上限的输入保留全部 4,096 个已生成 token，再接上聊天模板的思考结束符，留出最多 384 token 作答。已经结束的回答原样计分。这样三组都实际交付了八份最终回答，文本、连续、数位分别有七、六、六份自然结束。第二组盲评者给三组的合格单段数分别为 5、1、2。同一基座读原值文本时能写出可靠的整表说明，两个数值接口在相同预算下仍有差距。四个窗口只能支持这批配对上的结论。按 A100 实测，文本的直接推理用时 64.7 秒，原生思考及后续收尾分别用时 1,312.4 和 65.6 秒。[逐答原始结果](../records/qwen-evidence/perception-744/object-alignment/native-thinking/outcomes.json) · [复评敏感性](../records/qwen-evidence/perception-744/object-alignment/native-thinking/repeat-sensitivity.json) · [原生收尾协议](../records/qwen-evidence/perception-744/object-alignment/native-thinking/finalization/protocol.json)

### 数值表示与书写方式分别贡献多少

原值文本与数位嵌入原本有两处不同。一处是 Qwen 接收精确的数字词元还是十个词元的学习混合，另一处是每个数直接用原单位小数表示，还是先把整张表换成共享小数尺度的整数系数。将两项交叉，给同一冻结基座、同一批金融输入和同一个开放请求分配相同的思考与收尾预算。两种学习输入的 20 个浮点参数逐位完全相同。每个回答先由模型决定讲什么，再按两份候选数据匿名核对。[交叉实验方案](../records/qwen-evidence/perception-744/object-alignment/native-thinking/decimal-notation/protocol.json) · [权重和输入核验](../records/qwen-evidence/perception-744/object-alignment/native-thinking/decimal-notation/fit-identity.json)

| 书写方式及数字嵌入 | 完整结束、凭关系认对且无定性错误 / 8 | 原表和改数表都达到该条件 / 4 | 平均首轮输入位置 | 两阶段推理共用秒数 |
| --- | ---: | ---: | ---: | ---: |
| 原单位小数，精确词元 | 6 | 2 | 1,521 | 1,378.0 |
| 原单位小数，学习混合 | 5 | 2 | 1,521 | 1,420.6 |
| 共享尺度系数，精确词元 | 5 | 2 | 1,262 | 962.3 |
| 共享尺度系数，学习混合 | 2 | 0 | 1,262 | 976.7 |

复评者给四组的合格单段数依次为 5、5、5、2。学习混合改回原单位小数后，日收益和双字段两对都能给出可核验的完整说明，纯文本也通过这两对。保留整数系数、改用精确词元则通过国债和双字段两对。两种改动都能缩小原来的差距。原单位学习输入与原值文本逐题等长，因此这种改进没有压缩收益。在 4,632 个金融原单位数位上，原分类器有 22 个位置给错误数字分配最高权重，均为接近 1 的小数开头的零。八份表上单纯消灭数位错误也无法解释自由说明成绩的排序。[逐段双评与对照复核](../records/qwen-evidence/perception-744/object-alignment/native-thinking/decimal-notation/outcomes.json) · [逐位置保真和真实权重](../records/qwen-evidence/perception-744/object-alignment/native-thinking/decimal-notation) · [完整原始生成与收尾](../records/qwen-evidence/perception-744/gpu/object-alignment/native-thinking/decimal-notation)

在 SciGen 的第二批 16 篇论文上，保留符号、位数和小数点位置，把每个原单位数位替换成相同的平均嵌入后，作者原文对真表是 7 胜、6 平、3 负。其中六对表在遮数位后逐位置相同，恢复学习数位后为三胜、三负。整数系数布局的遮数位对照是 5 胜、8 平、3 负，其中八对逐位置相同，恢复数位后为四胜、四负。数值内容能改变概率，改变的方向有对有错。符号、精度和位数本身也能给出来源线索。[等长遮数位与逐论文对照](../records/qwen-evidence/perception-744/object-alignment/native-thinking/decimal-notation/mask-control)

## 论文作者的原文能否对应到正确的科学表格

SciGen 的两个官方测试分区共有 1,038 张表，117 张满足本实验完整数表的准入条件。首批按固定哈希顺序从每区各取八篇不同论文，原表共 337 个测量值，保留行名、各列指标、单位、精度和原表题。对照将整行数值循环分派到其他行名。项目的适配训练只使用其他来源。Qwen 基座的预训练语料与这些文章的重叠未知。逐 token 比较作者同一段原文在两份表上的条件概率。盲审原文时，16 篇中有 11 篇能凭关系指认真表，一篇只能凭坐标指认，四篇无法区分。部分原文还引用了表外背景。[SciGen 官方数据](https://github.com/UKPLab/SciGen) · [入组范围、原表与许可](../records/qwen-evidence/perception-744/scigen-transfer/data/manifest.json) · [原文逐篇核对](../records/qwen-evidence/perception-744/scigen-transfer/human-audit.jsonl)

| 输入 | 作者原文更偏好真表 / 16 | 其中能凭关系指认的原文 / 11 | 模型自由说明凭关系认对 / 8 | 自由说明同时无定性错误 / 8 |
| --- | ---: | ---: | ---: | ---: |
| 完整原值文本 | 14 | 10 | 8 | 1 |
| 完全遮值 | 0，16 平 | 0 | 0 | 0 |
| 连续双槽 | 8 | 6 | 5 | 0 |
| 原数位嵌入 | 13 | 10 | 7 | 3 |
| 对称数位嵌入 | 14 | 11 | 8 | 1 |

数位接口接到冻结 Qwen 的十个预训练数字嵌入。原接口在两篇论文共六个原值上给错误数字分配了最高权重。新接口约束十个相位中心均匀分布，用原有 576 份训练对象和 45,209 个数位拟合一个共享尺度，CPU 耗时 5.22 秒。原表 1,208 个数位的最高权重全部恢复正确。接近数位边界时软权重仍可能接近各半，在 $10^{15}$ 量级的位置压力测试中也会受浮点精度限制。固定原文与模型时，精确整数系数在 16 篇上通过 13 篇，只给符号、位数和尺度的对照为 2 胜、9 平、5 负。外推数位可以修正，辨认作者写出的关系和自发给出可靠整段解释仍有距离。[原生逐词概率](../records/qwen-evidence/perception-744/gpu/scigen-transfer) · [数位复训权重和误差](../records/qwen-evidence/perception-744/scigen-transfer/decimal-geometry) · [40 段自由说明双盲复核](../records/qwen-evidence/perception-744/scigen-transfer/open-results.json)

## 用人写的整表描述直接训练紧凑数值接口

从已有的可逆字段中心化权重开始，冻结全部 Qwen 参数，只更新连续双槽的 1,339,456 个参数。输入是 VisText 官方训练集的 64 份带人写描述的数表，每表一个数值列，32 份时间轴、32 份无序类别轴。正确配对组让每段作者原文看两次原表，对照组各看一次原表和一次数值重排表。两组都是 128 步、6,320 个目标 token、48,802 个前向位置。实际优化耗时 46.8 秒和 47.5 秒，峰值已分配显存均为 17.33 GiB。训练两种视图的 1,828 个值全部可以精确反解，未触发补写原值。[训练数据的来源核验](../records/qwen-evidence/perception-744/published-grounding/data) · [目标、梯度及逐步曝光](../records/qwen-evidence/perception-744/compact-published/training-audit.json) · [可加载数值权重](../records/qwen-evidence/perception-744/gpu/compact-published/matched/fit/adapter.pt)

| 输入 | 新论文原文更偏好真表 / 16 | 其中原文本身能区分的论文 / 9 | 金融关系偏好随干预向正确方向移动 / 24 | 两份金融对象分别选对真句 / 24 |
| --- | ---: | ---: | ---: | ---: |
| 中心化父模型 | 7 | 4 | 11 | 1 |
| 正确配对训练 | 8 | 4 | 17 | 1 |
| 等预算错配对照 | 6 | 4 | 12 | 1 |

新论文与前批的文章、原始数值矩阵和描述均无重叠，原表有 277 个数值。主评和复评在九篇可以凭关系认来源、七篇无法区分上完全一致。原值文本在这两项论文指标上是 10/16 和 8/9。正确配对组在 24 组金融陈述中有 22 组在原表和改数表上都偏爱同一句话。换表会影响措辞偏好，影响常常小到无法改变首选描述。[论文逐词得分](../records/qwen-evidence/perception-744/compact-published/scientific-results.json) · [金融逐组偏好及分解](../records/qwen-evidence/perception-744/compact-published/financial-caption-preferences.json)

同一句开放请求得到的八段金融回答中，正确配对、错配和父模型分别有 6、3、4 段能靠所说的关系认回输入。三组各八段都含定性错误。新论文的八段自由说明分别有 2、4、3 段能靠关系认回，整段也无定性错误的分别是 0、1、0 段。金融完整输入平均占 1,109 个位置，原值文本占 1,523 个。科学表格上的相应数字为 352 和 375。在独立的中文双轮对话中，原生两字段三天的六次比较全部是 a 高于 b，正确配对组却回答 b 始终高于 a。[金融自由说明双评](../records/qwen-evidence/perception-744/compact-published/finance-open-results.json) · [论文自由说明双评](../records/qwen-evidence/perception-744/compact-published/scientific-open-results.json) · [完整输入成本](../records/qwen-evidence/perception-744/compact-published/open-costs.json) · [中文对话原答](../records/qwen-evidence/perception-744/gpu/compact-published/chat.jsonl)

复训这一组时，`QWEN9` 指向项目固定的 9B 快照。将 `matched` 换为 `decorrelated` 并改用独立输出目录即可重跑对照。两份归档数值权重都可作为对话程序的 `--adapter` 使用。[完整训练和推理参数](../records/qwen-evidence/perception-744/compact-published/compact-published-plan.json)

```bash
R=records/qwen-evidence/perception-744
python -m scripts.qwen_perception_brief_fit --base9 "$QWEN9" --arm soft --train-numeric \
  --adapter "$R/gpu/field-frame/fit/adapter.pt" --objects "$R/published-grounding/data/objects.jsonl" \
  --captions "$R/published-grounding/data/captions.jsonl" --published-captions \
  --alignment matched --epochs 2 --seed 754 --out runs/public-caption-adapter
```

### 用多变量和无序金融张量继续训练同一数值接口

两组都从上面的正确配对 VisText 数值权重出发，学习 32 对完整训练张量的自由描述。每对有两段经过独立核对的定性陈述，分别适合原表和改数表。每步对两份对象和两段描述的四种组合各做一次原生前向，同时学习生成真陈述和每份对象上的真假偏好。正向组始终奖励真实归属，均衡组对每个窗口分别使用一次正向和一次反向奖励。语言权重全部冻结。两组各训练两遍、64 步、94,732 个前向位置，优化分别耗时 93.5 和 92.3 秒，峰值已分配显存均为 17.56 GiB。[训练来源、目标与事前方案](../records/qwen-evidence/perception-744/compact-published/financial-continuation/protocol.json) · [四个原生损失和检查点核验](../records/qwen-evidence/perception-744/compact-published/financial-continuation/training-audit.json)

| 数值接口 | 训练期两份表都选对定性描述 / 32 | 留出金融两份表都选对真句 / 24 | 独立论文中能靠关系区分的原文更偏好真表 / 9 |
| --- | ---: | ---: | ---: |
| VisText 父模型 | 3 | 1 | 4 |
| 金融正向续训 | 10 | 1 | 5 |
| 金融均衡方向续训 | 7 | 0 | 5 |

留出金融陈述中，偏好随改数向正确方向移动的计数分别是 17、11、10。包含全部 16 篇论文时，对应计数为 8、6、7。正向组对已训练对象的描述更敏感，在新来源上未显示同幅度的收益。相同父权重的两次金融复算有两份无序周窗口出现逐 token 概率差异，24 项干预方向和两侧选句的判定均相同。[训练与留出逐组比较](../records/qwen-evidence/perception-744/compact-published/financial-continuation/fit-versus-transfer.json) · [父权重独立复算](../records/qwen-evidence/perception-744/compact-published/financial-continuation/reference-replay.json) · [正向组可加载权重](../records/qwen-evidence/perception-744/gpu/compact-published/financial-continuation/matched/fit/adapter.pt)

另冻结四个此前未用过日期的窗口，分别覆盖日收益、周内无序收益、双字段行业组合和国债，逐项核对了 805 个源观测。每个窗口的原表和改数表各自作答，五个条件的 40 段说明全部自然结束。靠说出的关系辨认来源，原值文本通过 8/8，VisText 父模型 2/8，正向续训 3/8，均衡方向续训 5/8，完全遮值 0/8。再要求整段定性无误，三个紧凑模型均为 0/8，原值文本为 2/8。复评者对 40 段的定性错误全数一致。所有有数值的条件在四对输入上都改变了作答，遮值在四对上都逐 token 相同。在中文双轮追问中，正向模型把原始单位为美元的观测写成 −0.5 和 0.5。就这组模型而言，数值进入了解码器，但可逆输入和训练期偏好的提高仍不足以保证可靠地解释新对象。[源日期、数值与轴](../records/qwen-evidence/perception-744/compact-published/financial-continuation/enrollment.json) · [盲评原件与计数](../records/qwen-evidence/perception-744/compact-published/financial-continuation/open-results.json) · [逐条件完整输入成本](../records/qwen-evidence/perception-744/compact-published/financial-continuation/open-costs.json) · [实际中文追问](../records/qwen-evidence/perception-744/gpu/compact-published/financial-continuation/chat.jsonl)

## 跨重排认回整份张量

新留出的八份对象包括日收益矩阵、周内无序收益、双字段行业组合、国债曲线各两份。逐项对照了 1,610 个来源观测和相应坐标。对每份对象做两个独立变换。一种在字段内重新分配数值，保持标签、单位、全部数值的集合、可见位和每格成员数。另一种将列名和整列一起换位，保持实际数据含义。对原表和改数表使用相同的换列方式，因此每个窗口有四份输入。未用日期的范围及以往各面板实际接触的日期有单独清单。[来源与日期排重](../records/qwen-evidence/perception-744/object-alignment/views/provenance.json) · [数值和换列逆变换核验](../records/qwen-evidence/perception-744/object-alignment/views/fidelity.json)

每次只呈现一个张量和同一句通用描述请求。在生成首个答案 token 之前，直接保存 Qwen 最后一个提示位置的全部 4,096 个隐状态分量。以原表和改数表分别在两份换列表中找最近的余弦邻居，再反过来找一次。四个方向全部认对才计为该窗口严格成功。另计两项正确配对的余弦之和能否超过交叉配对之和。模型没有见到候选对象，也没有为这个读出训练分类头。成对比较可以借鉴 Winoground 的图文匹配设计，此处保持相同的是完整数值集合和标签，测量的是同一张量跨展示次序的表示。[原始数值状态与输入快照](../records/qwen-evidence/perception-744/gpu/object-alignment/states) · [Winoground](https://arxiv.org/abs/2204.03162)

在 Qwen 之前，将两个数值槽分别对所有观测取平均。独立标量编码对八组原表和改数表均给出完全相同的均值。加入同格、同行与同列上下文后，原连续编码器和中心化编码器单凭这个均值均能在 8/8 个窗口认回对象。数位接口的整数系数、尺度和符号在每个字段内均有相同的多重集合。这个对照说明，稳定辨认来源可以由位置与数值留下的特征实现。判断模型是否理解这些特征，还需要核对它能用它们作出哪些真实陈述。[编码器读出](../records/qwen-evidence/perception-744/object-alignment/encoder-parent.json) · [数位输入多重集合核对](../records/qwen-evidence/perception-744/object-alignment/encoder-controls.json)

另外训练了两组 Qwen 末层 LoRA，在同一批 32 对完整张量上对两段描述逐一做四次原生交叉熵计算。两组都学习从每个对象生成正确的描述。一组额外奖励两段描述同时匹配各自真正来源，另一组对每个窗口轮换这个奖励的方向以抵消它的来源信息。两组各 128 步，四种配对的 31,784 个目标 token 和 211,000 个处理位置完全相同。带引数的训练描述在每轮的 32 个窗口中都已有正的分配差，正确配对组从第一轮平均 0.254 提高到 0.292 nats/token，均衡组从 0.250 变为 0.245。两组在外部 16 张表上各认对 15 张，在金融留出的 24 对无引数关系陈述中，偏好随数据正确改变的分别为 19 和 18。[配对训练方案](../records/qwen-evidence/perception-744/object-alignment/protocol.json) · [逐步损失复算](../records/qwen-evidence/perception-744/object-alignment/training-audit.json) · [金融定性迁移](../records/qwen-evidence/perception-744/object-alignment/finance-recognition.json)

### 隐状态里的对象和模型能说清的关系

| 输入与训练 | 隐状态双向认回换列表 / 8 | 改数前后两段说明都凭关系认回来源 / 8 | 单段凭关系认对且无定性错误 / 16 |
| --- | ---: | ---: | ---: |
| 原值文本 | 2 | 8 | 2 |
| 遮值 | 0 | 0 | 0 |
| 连续父模型 | 6 | 4 | 3 |
| 中心化连续模型 | 3 | 0 | 0 |
| 数位嵌入，冻结语言权重 | 0 | 6 | 0 |
| 数位嵌入，带引数的描述训练，普通 CE | 0 | 8 | 0 |
| 数位嵌入，同一描述加真实来源对比 | 0 | 8 | 0 |
| 数位嵌入，同一描述加均衡方向对比 | 0 | 8 | 0 |
| 数位嵌入，无引数的描述加真实来源对比 | 0 | 4 | 0 |
| 数位嵌入，无引数的描述加均衡方向对比 | 0 | 4 | 0 |

隐状态的比较只用生成前的单个位置。原值文本在这项比较中通过 2/8，读者能凭自由说明中的关系认回全部八对来源。连续父模型更容易在这个读出上保留对象身份，进入语言模型前的编码器均值可以通过全部八组。对数位接口，改数改变了每一对自由回答，描述也传达了足以辨认来源的市场关系。同一段话中仍普遍混有错误关系。所有条件在“两份来源均认对，且两段说明全段定性无误”上均为 0/8。[逐条件结果](../records/qwen-evidence/perception-744/object-alignment/results.json) · [余弦独立复算](../records/qwen-evidence/perception-744/object-alignment/state-audit.json) · [原生自由回答](../records/qwen-evidence/perception-744/gpu/object-alignment/open)

匿名评阅按完整原答核对每项定性判断，并将引数错误另计。主评八个条件共 128 段，四个窗口复评 64 段。同一场景、同一轮评阅中完全相同的回答只评一次，再按物理来源映回每个真实输出。实际直接评阅 110 段主评文本和 54 段复评文本。复评对归属或弃判的 64 项判断全部一致，定性错误标记有 63 项一致。两组连续接口的自由说明是在知道隐状态差异后增加的同窗对照，另评全部八个窗口。两个评阅批次在共同的 16 段数位基线原答上，来源和定性错误标记均完全一致。[主评与复评](../records/qwen-evidence/perception-744/object-alignment/open-results.json) · [连续接口补充评阅与共同基线](../records/qwen-evidence/perception-744/object-alignment/compact-open-bridge.json)

无引数训练沿用相同的 32 对对象。模型辅助撰写者自行选取值得叙述的关系，两段话共用观察范围。另一组匿名评阅者核验每段话在两份物理张量上的四种组合，128 项真值核对通过。数字依据单独归档。一处原文用“均分”给出了精确比例，经改写并重新独立核对后保留。冻结数位接口已能让 32/32 对带引数描述各自更偏好真来源，无引数目标为 22/32。要求每个对象都选对自己的描述时，分别为 16/32 和 6/32。重新撰写也改变了措辞、长度和选取的关系。[真值与修订记录](../records/qwen-evidence/perception-744/object-alignment/qualitative/truth-audit.json) · [训练前同提示实测](../records/qwen-evidence/perception-744/object-alignment/qualitative/before-comparison.json)

无引数两组各训练 128 步，正确配对的目标曝光为 8,996 token，另两种错配条件一同前向后共 17,992 个目标 token。在原训练对象上，以同一个中性提示复测，两组都将“两个对象都选对无引数描述”从 6/32 提至 10/32。外部 16 张表上两组都认对 15 张，在未直接训练的金融定性陈述上，给两份对象都选对真句均为 9/24。缩短监督、移除引数线索确实提高了初始辨认难度。这一小规模实验仍未测得正确配对奖励给自由解释带来独立而稳定的收益。[训练内同提示比较](../records/qwen-evidence/perception-744/object-alignment/qualitative/same-prompt-training-comparison.json) · [留出语义判断](../records/qwen-evidence/perception-744/object-alignment/qualitative/finance-recognition.json) · [无引数训练权重](../records/qwen-evidence/perception-744/gpu/object-alignment/qualitative/matched/fit/language.pt)

八个新窗口的全部 320 份回答前隐状态都已按原始 BF16 位保存。首轮 256 份状态和追加的 64 份分别经第二种 float64 实现复算，余弦的最大绝对差小于 $6\times10^{-16}$。同一开放请求的首轮完整输入平均占 1,516 个逐值文本位置，数位输入占 1,233 个位置，减少 18.6%。在 16 次完整自由生成中，两者分别用时 99.2 和 56.3 秒，包含不同的实际输出长度。[按条件实测的生成成本](../records/qwen-evidence/perception-744/object-alignment/open-inference.json) · [补充状态复算](../records/qwen-evidence/perception-744/object-alignment/qualitative/state-audit.json)

在仓库根目录，以下两条命令可直接用保存的状态和原始 token 分数复算，均不需要 GPU。每个外部描述的逐词条件概率、真实原表及改数表的完整内容在对应目录中。

```bash
R=records/qwen-evidence/perception-744
python -m scripts.qwen_perception_view_state score --directory "$R/gpu/object-alignment/states" --out runs/view-state-replay.json
python -m scripts.qwen_perception_human_score --directory "$R/gpu/field-frame/confirm" \
  --sentences "$R/field-frame/public/sentences.jsonl" --index "$R/field-frame/public/source-index.json" \
  --audit "$R/field-frame/public/human-audit.jsonl" --out runs/public-caption-replay.json
```

### 逐张量训练真假描述的偏好

同一对张量共用两段经过核验的定性描述。保持原语言权重，使用已学得的数位嵌入时，32 对中有 28 对的整体匹配方向正确，只有 6 对能让两个张量分别选对自己的描述。新的训练目标对每份完整张量单独比较真假描述的平均逐 token 损失，再平均两份损失。两种训练都保留正确描述的生成监督。对照组每两轮对同一个窗口各用一次正向和反向的偏好奖励。每组有 128 次更新、8,996 个正确配对的目标 token、197,208 个处理位置，优化分别用时 50.9 秒和 50.8 秒。[预先登记的比较](../records/qwen-evidence/perception-744/object-alignment/within-object/protocol.json) · [逐步损失及预算复算](../records/qwen-evidence/perception-744/object-alignment/within-object/training-audit.json)

相同输出上，单独计损失比按整对计损失多出一项非负惩罚。当一份表上的优势掩盖另一份表的劣势时，这项惩罚更大，交换偏好的方向时其大小相同。用中性提示重问训练张量，原整对训练的正向和均衡组各有 10/32 对能分别选对真句，逐张量训练后两组都是 11/32。未直接监督的金融定性陈述上，两组各从 9/24 变为 7/24。在外部 16 张表上，四份模型给出同样的 15 次正确归属。[目标函数与四个损失的核验](../records/qwen-evidence/perception-744/object-alignment/within-object/objective-audit.json) · [按来源配对的迁移结果](../records/qwen-evidence/perception-744/object-alignment/within-object/paired-native-transfer.json)

另外留出八个窗口，四种数据形式各两个。排除旧面板的实际交易日后，2025 年行业数据已无合格的连续双周，因此在训练前登记使用同一公开文件的 2026 年部分。国债保留 2016 年，所有新窗口与先前已登记的同来源日期无交集。1,610 个源值中有 11 个零，这八个窗口恰好没有缺失观测。所有字段和可见数值均进入模型。[日期范围与修订依据](../records/qwen-evidence/perception-744/object-alignment/within-object/calendar-amendment.json) · [源值、遮罩和无序成员核对](../records/qwen-evidence/perception-744/object-alignment/within-object/input-controls.json)

| 输入与训练 | 两段都能凭关系辨认来源 / 8 | 段内有定性错误 / 16 | 单段凭关系认对且无定性错误 / 16 |
| --- | ---: | ---: | ---: |
| 完整数值文本 | 8 | 15 | 1 |
| 遮住数值 | 0 | 8 | 0 |
| 数位嵌入，冻结语言权重 | 7 | 16 | 0 |
| 整对损失，正向奖励 | 5 | 15 | 1 |
| 整对损失，均衡方向 | 2 | 16 | 0 |
| 逐张量损失，正向奖励 | 7 | 16 | 0 |
| 逐张量损失，均衡方向 | 6 | 16 | 0 |

112 段回答都生成至首个结束标记。56 段独立复评的来源、依据类型、定性错误和引数错误判断全部一致，主评和复评均由模型辅助完成。逐张量正向组与冻结语言权重都能认回 7/8 对，其中各有一个窗口只有本组通过。七组在“两段均靠关系认回且均无定性错误”上都是 0/8。数位输入平均占 1,264 个位置，完整文本占 1,520 个位置，减少 16.9%。[逐窗口结果](../records/qwen-evidence/perception-744/object-alignment/within-object/open-paired.json) · [完整原答及耗时](../records/qwen-evidence/perception-744/object-alignment/within-object/open-inference.json) · [可加载权重](../records/qwen-evidence/perception-744/gpu/object-alignment/within-object/matched/fit/language.pt)

把两个日期互不重叠的八窗口面板合起来，只看使用同一权重、同一开放请求和相同生成配置的条件，共有 16 个物理窗口，每种数据形式占四个。完整文本的 16 对全部能凭关系认回，冻结语言权重的数位输入通过 13 对，遮值通过 0 对。32 段自由说明中，完整文本有 29 段、数位输入有 32 段含定性错误。这是事后按窗口汇总的描述性结果，全部样本来自两种公开金融数据源，评阅者为语言模型。[两批权重、原答摘要和逐类计数](../records/qwen-evidence/perception-744/object-alignment/disjoint-financial-open.json)

这两批张量的原表与改数表合计有 6,440 次观测值输入。逐位检查数位编码器，15,206 个位置的最高权重都落在来源数字上，各字段的有符号系数和尺度均可还原原值。连续接口的输入也全部处于训练插值区间。Qwen 实际接收的是混合嵌入。数位组有 31/32 段写出了真实关系，其中 29 段的关系能指认正确来源。31 段有真实关系的说明也都包含了另一项错误判断。[逐对象表示保真](../records/qwen-evidence/perception-744/object-alignment/open-numeric-fidelity.json) · [同一段内的支持与冲突](../records/qwen-evidence/perception-744/object-alignment/disjoint-open-supported-and-incorrect.json)

### 把相同的训练参数移到较早的解码块

此前的描述训练只更新最后一个解码块。用相同的 1,277,952 个 LoRA 参数训练第 24 个块，使改动的表示还能经过八个后续块。两处初始化的参数值与首步四个原生交叉熵逐项相同。输入、词表、学习率和每一个训练目标都相同。这个对照根据训练期和先前用过的迁移面板登记，登记时尚未查看八个新窗口的自由回答。[位置对照与时间记录](../records/qwen-evidence/perception-744/object-alignment/decoder-depth/protocol.json) · [训练核验](../records/qwen-evidence/perception-744/object-alignment/decoder-depth/training-audit.json)

| 可训练块与配对方向 | 两份金融张量上都选对真句 / 24 | 外部人写原文更匹配真表 / 16 | 新窗口两段均靠关系认回 / 8 | 单段靠关系认回且无定性错误 / 16 |
| --- | ---: | ---: | ---: | ---: |
| 第 32 块，正向 | 7 | 15 | 7 | 0 |
| 第 24 块，正向 | 10 | 14 | 6 | 1 |
| 第 32 块，均衡 | 7 | 15 | 6 | 0 |
| 第 24 块，均衡 | 9 | 14 | 5 | 1 |

较早位置在两种配对下均提高了金融两侧选择，均少辨认一张外部表和一对新窗口。在中文追问中，第 24 块正向组正确引用了两字段、两资产、三天的全部 12 个值，并指出六项比较都是 a 高于 b。它在首轮也把最后一天均回落的四条轨迹概括成同步上升。两次优化各用 67.1 秒、68.2 秒，峰值已分配显存均为 21.14 GiB。每个位置只训练了一个随机种子。[逐条件结果及权重](../records/qwen-evidence/perception-744/object-alignment/decoder-depth/results.json) · [原生中文对话与源值](../records/qwen-evidence/perception-744/object-alignment/decoder-depth/dialogue-audit.json)

在固定 9B 快照上复训第 24 个块的正向组，可运行下面的命令。对话入口通过 `--language` 读取导出文件里登记的块位置。[该组可加载的权重](../records/qwen-evidence/perception-744/gpu/object-alignment/decoder-depth/matched/fit/language.pt) · [实际双轮输出](../records/qwen-evidence/perception-744/gpu/object-alignment/decoder-depth/chat.jsonl)

```bash
R=records/qwen-evidence/perception-744
python -m scripts.qwen_perception_brief_fit --base9 "$QWEN9" --arm place --adapter "$R/places/codec.pt" \
  --objects "$R/object-alignment/qualitative/train-pairs.jsonl" --captions "$R/object-alignment/qualitative/captions.jsonl" \
  --within-object --language-layer 23 --alignment matched --epochs 4 --seed 751 --out runs/decoder-depth-replay
```

### 同一段原答重新看表能纠正什么

四个预定窗口各保留原表和改数表。给模型看自己首轮的原话，再请它按原表修订三句话。两种数位输入使用同一份语言权重、首轮原话、第二轮问题和完全相同的输入长度。遮数位时仍保留符号、位数、尺度和缺失标记，首轮原话也可能含有数值证据。完整文本使用自己首轮的原答。三组的 24 段修订全部自然结束。[事前方案](../records/qwen-evidence/perception-744/object-alignment/recheck/protocol.json) · [逐次输入及生成核验](../records/qwen-evidence/perception-744/object-alignment/recheck/input-audit.json)

| 条件 | 单段凭关系认回来源 / 8 | 含定性错误 / 8 | 含引数错误 / 8 |
| --- | ---: | ---: | ---: |
| 完整文本首答 | 8 | 8 | 7 |
| 完整文本修订 | 8 | 8 | 8 |
| 已训练数位模型首答 | 8 | 8 | 8 |
| 同模型看完整数位修订 | 8 | 8 | 8 |
| 同模型遮住数位修订 | 7 | 8 | 8 |

数位可见与遮蔽时，八段修订的 token 全部发生变化。复评的 20 段在归属及定性错误上均一致。逐项看，模型确实修对过一处。2016 年 9 月 12 日的一个月、十年期国债收益率分别是 0.24%、1.68%，它在修订时纠正了把曲线称为倒挂的说法。遮数位时它也纠正了这一措辞，但把两个利率改写成 0.45%、4.65%。可见数位时两个首日报价准确，它仍把十年期从 1.68% 升至 9 月 15 日的 1.71% 写成下跌。重新看表能改变具体断言，这批整段说明的定性可靠性没有提升。[逐段匿名复核](../records/qwen-evidence/perception-744/object-alignment/recheck/open-results.json) · [三段原答及源利率](../records/qwen-evidence/perception-744/object-alignment/recheck/treasury-example.json)

同轮修正了独立解码路径的停止条件，使它和批量路径都在首个已登记的模型或聊天结束标记处停止。回放历史预测时有 85 条在首个结束标记之后还有 token，其中 48 条是判断题。截到首个结束标记后，48 项最终判断均相同，额外 token 没有实质正文。中心化模型 16 段自由回答重新上机，13 段与原记录直到首个结束标记逐 token 相同，3 段无序集合回答出现了不同措辞。对受影响的两个窗口重新盲评后，能靠关系认回来源的单段从 2/16 变为 3/16，16 段仍全部含有定性错误。历史输出与重跑输出均已保留。[历史停止审计](../records/qwen-evidence/perception-744/object-alignment/early-eos-audit.json) · [实际重跑](../records/qwen-evidence/perception-744/object-alignment/first-eos-replay.json) · [新评阅及合并结果](../records/qwen-evidence/perception-744/object-alignment/first-eos-review/merged-centered.json)

## 自由描述能否让读者认出原张量

每次只给 Qwen 一份完整对象，请它用三句话向没看过数据的同事说明自己认为重要的关系、变化或例外。评测提前留出八个窗口，日收益矩阵、周内无序收益、多字段行业组合和国债曲线各两个。每个窗口制作一份对照，字段内的全部可见值重新分派到各位置，保持原来的数值集合、重复次数、轴、遮罩、单位和每格成员数。Qwen 分别描述每份对象，候选配对在事后审阅时提供。[来源、日期和提问](../records/qwen-evidence/perception-744/open-source/design.json) · [八对结构核验](../records/qwen-evidence/perception-744/open-source-structure.json)

匿名审阅者看到两份候选数据和一段原答，在有可核对的独特证据时辨认其来源。核心计数要求同一窗口的两段说明都凭正确的关系或形态归属到各自的对象。某个坐标上的单值可以单独指认来源，这种情形另计。审阅同时记录与真实来源冲突的陈述。每类输入的首个窗口由第二组审阅者独立复评。[开放描述与盲审方案](../records/qwen-evidence/perception-744/open-alignment-protocol.json) · [归属评分](../scripts/qwen_perception_open_score.py)

还从主检查点做了两次各 96 步的数值接口续训。冻结的原值文本教师先描述某一训练视图，再在相同的描述前缀上给两份视图逐 token 打分。两组都拟合教师分布和格位状态，其中一组额外拟合调换数值位置引起的 token 对数概率差。独立核对确认两组看见同样的对象、视图和 4,608 个教师 token，其中 782 个随视图改变了至少 0.25 自然对数单位。两组实际优化分别用时 364.1 和 365.2 秒。[两组监督逐步核对](../records/qwen-evidence/perception-744/open-alignment-training-audit.json) · [权重和全部原答](../records/qwen-evidence/perception-744/gpu/open-alignment)

六组共 96 个回答都自然生成至 EOS。五个有数值的条件都在八对输入中给出了不同的说明，遮住数值的条件在八对中逐 token 相同。这个结果证明数值位置影响了生成，描述传达的关系是否正确则由候选数据盲审衡量。[原词表逐条复算](../records/qwen-evidence/perception-744/open-native-generations.json) · [同题输出变化](../records/qwen-evidence/perception-744/open-generation-changes.json)

| 输入或训练 | 单段凭关系认对来源 / 16 | 同一窗口两段都凭关系认对 / 8 | 指认了错误来源 / 16 | 盲审发现具体冲突 / 16 |
| --- | ---: | ---: | ---: | ---: |
| 完整原值文本 | 14 | 6 | 0 | 14 |
| 遮住数值 | 0 | 0 | 0 | 16 |
| 预先选定的 256 步连续接口 | 10 | 3 | 2 | 16 |
| 连续接口再做开放描述分布与状态对齐 | 13 | 6 | 0 | 16 |
| 同预算再加入反事实概率差损失 | 13 | 6 | 1 | 16 |
| 数位嵌入 | 14 | 7 | 1 | 13 |

两份开放续训在两个行业矩阵、两个无序集合和两个真实双字段窗口上都通过了整对辨认，在两个国债窗口上均未通过。双字段对象中的一条字段内关系也可能足以辨认来源，后文单独检验交换字段定义的效果。原值文本同样通过 6/8，其中包括两个国债窗口。相对主检查点的改善共同涉及追加训练、配对视图和更长的教师前缀。同预算两组之间只改变了概率差损失，成对正确数相同。对预定的 48 段独立复评，两组模型审阅者在 47 段选了相同来源或同时判为无法确定，对 48 段的冲突标记均一致。只有八个独立窗口。[逐段判定与复评](../records/qwen-evidence/perception-744/open-source-results.json) · [盲审输入、证据与答案键](../records/qwen-evidence/perception-744/open-source-reviews)

表中最后一列按完整来源核对。遮值组实际看到的是问号。按可见输入另行核对，其中 4 段正确说明了证据被遮住，其余 12 段把原始测量说成全部缺失或报错行业数。16 段都没有辨认数值来源。对于有数值的模型，一段话能凭某个正确关系辨认来源，也可能在别处报错。[遮值原答复核](../records/qwen-evidence/perception-744/open-withheld-view-audit.json)

例如第一份行业窗口的 1 月 13 日，原表的 Smoke 和 Beer 分别上涨 0.22 和 1.50 个百分点。重排同一批数值后，两者变为 +2.90 和 −1.81。模型读到重排表时主动挑出了这两个行业的反向走势，引作 +2.73 和 −1.84，同时把行业数从 30 说成了 31。这个关系足以帮助读者辨认来源，同一段话中的引数和范围仍需逐项核对。[两份完整来源](../records/qwen-evidence/perception-744/open-source/test.objects.jsonl) · [主模型自由说明](../records/qwen-evidence/perception-744/gpu/open-alignment/descriptions/shared/soft/predictions.jsonl)

为区分解释错误和引数不准，另将三份连续模型的 48 段原答匿名交给审阅者，对照各自真实来源逐句核验。默认模型、普通开放续训、加入概率差损失的续训，分别有 16/16、14/16、16/16 段至少错判了一项可以核实的关系、走势、排序或轴语义。普通开放续训的 16 段里，14 段写出有依据的关系，12 段同时写出了错误的定性判断，2 段仅引数有误。比如重排后的 6 月 3–7 日国债数据中，2 年期从 4.72% 降至 4.31%，主模型仍概括成三个期限一致上涨。这个错误在只看方向时依然成立。[定性与引数核验](../records/qwen-evidence/perception-744/open-meaning-errors.json) · [逐段证据](../records/qwen-evidence/perception-744/open-error-reviews)

将两份开放续训权重用回相同的行业、国债及双字段问题，复用了既有文本、遮值和主模型原答。逐题校验了新增的 354 条输入，问题和首轮位置数与主模型完全相同。普通开放续训把新行业的纯数值翻转从 12/20 变为 11/20，新国债从 6/16 变为 4/16。加入概率差损失时分别是 10/20、8/16，原值文本是 12/20、16/16。在七组同时要求读数与解释字段的完整干预中，三份连续模型均只通过 1 组，文本通过 3 组。开放来源辨认的进步尚未稳定迁移到这些用途。[三类任务逐项汇总与权重核验](../records/qwen-evidence/perception-744/open-transfer-results.json)

## 用经核验的张量描述训练语言端

从 2000–2014 年训练集取 16 个日收益矩阵、8 个周收益无序集合和 8 个其他测量集合。每个对象再产生一份保持所有标签、遮罩和数值集合的改数视图。模型辅助标注者各看一份匿名张量，自选关系写成说明。另一组标注者对照来源核对所有论断，改正一处由周标签推断具体月份的表述。64 段说明共引用 180 个可独立查回的数值。[训练张量与说明](../records/qwen-evidence/perception-744/grounded-captions) · [独立核验](../records/qwen-evidence/perception-744/grounded-captions/training-annotation-audit.json)

固定 256 步数值接口，两组从同一组语言 LoRA 初始权重训练，各自只更新 Qwen 末层的 1,277,952 个参数。两组在每一步看到相同的两份完整张量、两个描述、问题和学习率。正确配对组始终学习对应说明。对照组让每个张量恰好两次配自己的说明，两次配同一来源的改数说明。每组连续训练 128 步、监督 15,892 个 token，优化用时分别为 27.1、26.9 秒。此对照可以检验说明的写作风格和张量内容配对各自带来的影响。[逐步曝光核验](../records/qwen-evidence/perception-744/grounded-captions/fit-audit.json) · [训练入口](../scripts/qwen_perception_brief_fit.py)

留出的八对新张量覆盖 2025 年行业日收益、未排序的周收益成员、两种真实加权方式，以及两个完整的十一期限美国国债周。它们与此次训练和此前开放辨认面板的日期均无重叠。每对输入的文字、轴、遮罩、字段内数值集合完全相同。每个模型读完整对象，自行选择阐述哪些关系。匿名审阅分别核对能否辨认数据来源、是否有有据的关系、是否还有错误的定性判断及引数。[新窗口及来源](../records/qwen-evidence/perception-744/grounded-captions/open/design.json) · [输入保真审计](../records/qwen-evidence/perception-744/grounded-captions/open-integrity.json)

六组各生成 16 篇简报，96 篇全在 192-token 上限停止。盲审按截断前实际表达的论断计分。表中第三列要求同一段文字既能凭关系区分来源，又没有走势、排序、轴或其他定性错误。这个要求排除了只描述两份数据共有结构的回答。[原生输出与停止原因](../records/qwen-evidence/perception-744/grounded-captions/open-inference.json) · [逐项盲审](../records/qwen-evidence/perception-744/grounded-captions/reviews)

| 输入及语言权重 | 两段均凭关系认对来源 / 8 | 单段凭关系认对且无定性错误 / 16 | 段内出现定性错误 / 16 |
| --- | ---: | ---: | ---: |
| 原值文本 | 4 | 2 | 12 |
| 遮值 | 0 | 0 | 10 |
| 数位嵌入 | 2 | 4 | 9 |
| 连续接口，原语言权重 | 2 | 0 | 12 |
| 连续接口，描述正确配对 | 5 | 0 | 16 |
| 连续接口，描述在两份输入间均衡分配 | 4 | 0 | 16 |

正确配对和均衡分配都通过了两个国债窗口及一个双字段窗口。另外两个窗口仅正确配对通过，一个仅对照组通过。对同一批 48 段回答的独立复评，两组审阅者 44 次选了同一来源或都弃判，48 次对真实来源的定性错误标记一致。正确配对后，读者较常认得出张量，16 篇中仍未出现一篇既能辨认来源又没有定性错误的简报。[关系归属与成对差异](../records/qwen-evidence/perception-744/grounded-captions/open-paired.json) · [完整计数](../records/qwen-evidence/perception-744/grounded-captions/open-results.json)

使用新语言权重回答原有问题，正确配对组、均衡分配组和父模型在行业纯数值翻转上分别通过 12/20、13/20、12/20，在国债上分别通过 8/16、6/16、6/16。仅看五年期重新定价，对应为 1/8、0/8、0/8，而完整文本为 8/8。字段定义与数值的两种干预连同原题一起答对，三组分别为 2/7、2/7、1/7。正确配对相对对照组的收益随用途变化。[354 条新增原生生成与同题复算](../records/qwen-evidence/perception-744/grounded-captions/transfer-results.json)

四个固定窗口又使用三句话的开放提示，解码上限增至 384。六组的 48 个回答全部自然结束。每组八段里，正确配对和均衡分配训练都在相同的两对上让读者认对关系，两组的八段说明均含定性错误。父模型通过 4/4 对，数位嵌入 3/4，完整文本 2/4，遮值 0/4。父模型与数位嵌入各有一段既能辨认来源又没有定性错误。截断影响了先前能核对的文字范围，完整作答也出现了相同的可靠性问题。这次同时改了提问措辞和长度预算。[停止原因与输入成本](../records/qwen-evidence/perception-744/grounded-captions/short-open-inference.json) · [逐段盲评](../records/qwen-evidence/perception-744/grounded-captions/short-open-results.json)

### 能自己写出来，还是能认出来

另外两组标注者分别出题、核验。在八个窗口各取三组定性陈述。每组两句话使用相同的字段、坐标和范围，表达相反的关系，不引用收益或利率的具体读数。每句话在一份张量上成立，在另一份上为假。Qwen 每次只看到一份张量和一句通用提示，研究者逐个计算两种可能续写的原生 token 对数概率。真值和验算数字只供离线评分。[24 对陈述与 96 项真值核验](../records/qwen-evidence/perception-744/grounded-captions/qualitative-recognition) · [原词表计算](../scripts/qwen_perception_recognition.py)

偏好变化一项比较改数前后两句对数概率的相对变化，能抵消模型固定偏爱某句话的影响。另两项分别要求每句话在其真实来源上的概率较高，以及给定任一份张量时，模型在两个候选中都更偏好当时为真的一句。下表取每个句子单独前向的结果。六个条件下各抽查一句，独立计算与 Qwen 原生带标签交叉熵相差最多 0.00000017 nats/token。[逐句原生分数](../records/qwen-evidence/perception-744/gpu/grounded-captions/recognition-serial) · [单句复算](../records/qwen-evidence/perception-744/grounded-captions/qualitative-recognition/serial-results.json)

| 输入及语言权重 | 偏好变化方向正确 / 24 | 两句话都更偏好自己的来源 / 24 | 两份张量都更偏好真句 / 24 |
| --- | ---: | ---: | ---: |
| 原值文本 | 20 | 9 | 10 |
| 遮值 | 0 | 0 | 0 |
| 数位嵌入 | 19 | 8 | 9 |
| 连续接口，原语言权重 | 14 | 4 | 7 |
| 连续接口，描述正确配对 | 16 | 3 | 4 |
| 连续接口，描述均衡分配 | 14 | 6 | 4 |
| 数位嵌入，描述正确配对 | 20 | 12 | 9 |
| 数位嵌入，描述均衡分配 | 19 | 12 | 9 |

遮值的 24 组相对变化均精确为零。原值文本能够识别多数改动的方向，但只有 10 组能在两个对象上都选对陈述。连续双槽在相同语言基座上额外损失了部分辨认能力。六句一起计算时，数位嵌入有两组的变化符号与单句前向不同，父模型和正确配对各一组。两个运行方式与所有小分差均已保留。[批处理敏感性](../records/qwen-evidence/perception-744/grounded-captions/qualitative-recognition/execution-comparison.json)

### 同一组描述改用数位嵌入

两份新语言权重使用同一初始 LoRA、相同训练期张量和全部 15,892 个目标 token。逐步对照了提示、两侧原文、监督位置和学习率。相对于连续输入，只更换进入 Qwen 的数值表示。数位嵌入在三种语言条件下都能在 9/24 组上对两个张量选对真句。正确配对和均衡分配都比原语言权重多了 4 组“两句话更偏好自己的来源”。所以这项变化不能单独归因于描述配对正确。[训练轨迹交叉校验](../records/qwen-evidence/perception-744/grounded-captions/digit-grounding/training-audit.json) · [新权重逐句概率](../records/qwen-evidence/perception-744/grounded-captions/digit-grounding/recognition-results.json)

四对自然结束的开放说明，数位输入上的两种语言训练都通过 4/4 对关系辨认。两组八段中也都出现了至少一处定性错误。重新混入的 16 份既有原答两次来源判断完全一致，关系或点值的证据类型有 1 次分歧，使原数位模型的成对结果在两次盲审中分别为 3/4 和 4/4。[第二次匿名审阅](../records/qwen-evidence/perception-744/grounded-captions/digit-grounding/open-results.json) · [同一原答的交叉核对](../records/qwen-evidence/perception-744/grounded-captions/digit-grounding/open-bridge-agreement.json)

| 数位输入上的语言权重 | 行业判断 / 60 | 行业纯数值翻转 / 20 | 国债判断 / 72 | 国债纯数值翻转 / 16 | 五年期重定价翻转 / 8 | 字段与数值三种输入全对 / 7 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 原语言权重 | 42 | 10 | 68 | 14 | 8 | 1 |
| 正确配对 | 43 | 12 | 71 | 15 | 7 | 1 |
| 均衡分配 | 50 | 12 | 69 | 13 | 6 | 1 |

数位正确配对模型在国债纯翻转上通过 15/16，连续正确配对模型通过 8/16，同一基座的完整文本通过 16/16。数位训练在真实字段定义绑定上仍只有 1/7。在一次中文自由追问中，模型从字段 `g` 正确引用并比较了相对增幅 300% 和 120%。第一轮却把字段 `f`、`g` 称为日期组，还把 `4→10→7` 描述成稳定增长。[三类迁移的 531 条新增原答与评分](../records/qwen-evidence/perception-744/grounded-captions/digit-grounding/transfer-results.json) · [中文对话核验](../records/qwen-evidence/perception-744/grounded-captions/digit-grounding/dialogue-audit.json)

## 已发表的人类描述与外部数值表

VisText 的标准测试集提供了众包撰写的高层描述。同一句原文分别配给真实数据和重排后的数据，比较冻结 Qwen 对整句话的平均逐 token 对数概率。16 张年度表按时间反转观测值，16 张类别表在原类别标签间轮换观测值。两种输入保留同样的标题、单位、坐标和数值集合。已逐格对照原始 CSV 核验 463 个观测，其中六张表用原来源印出的百分数及百分号。盲审认为 27 句带有能指认原表的关系，其中 14 句还通过原表事实核对。测试集公开，基座预训练是否接触过有关内容未知。[VisText 原始研究](https://aclanthology.org/2023.acl-long.401/) · [数据选择与范围](../records/qwen-evidence/perception-744/vistext-transfer/protocol.json) · [来源与原文事实核验](../records/qwen-evidence/perception-744/vistext-transfer/human-audit.jsonl)

| 输入及语言权重 | 原文更匹配原表 / 32 | 年度 / 16 | 类别 / 16 | 有可辨认关系的原文 / 27 |
| --- | ---: | ---: | ---: | ---: |
| 原值文本 | 26 | 15 | 11 | 21 |
| 遮值 | 0 | 0 | 0 | 0 |
| 数位嵌入 | 29 | 16 | 13 | 24 |
| 连续双槽 | 15 | 5 | 10 | 13 |
| 连续双槽，描述正确配对 | 18 | 5 | 13 | 16 |
| 连续双槽，描述均衡分配 | 16 | 4 | 12 | 14 |
| 数位嵌入，描述正确配对 | 27 | 14 | 13 | 22 |
| 数位嵌入，描述均衡分配 | 26 | 14 | 12 | 21 |

遮值组 32 张全部打平。数位嵌入能把金融训练中未使用的表格关系交给同一语言基座辨认。连续父模型在年度表上的损失尤其明显，外部数据有 303/463 个观测落在它的训练结点区间以外。两种接口上，额外训练语言权重均未给出一致收益。[512 次原生条件打分](../records/qwen-evidence/perception-744/gpu/vistext-transfer/likelihood) · [逐表分差](../records/qwen-evidence/perception-744/vistext-transfer/likelihood-results.json)

另取每类前两张表，让六个条件分别描述原表和改数表，共 48 段，全部生成至 EOS。原值文本和数位嵌入各有 4/4 对的两段都能靠关系认回来源，连续父模型为 1/4，正确配对的语言权重在连续和数位输入上分别为 0/4、3/4。若还要求整段没有可核实的定性错误，文本通过 1/4，数位嵌入通过 0/4。24 次独立复评分辨来源的判断全部一致，定性错误标记有 23 次一致。这一小组覆盖了主动选取描述证据的行为，尚不足以估计一般写作可靠性。[逐段生成](../records/qwen-evidence/perception-744/gpu/vistext-transfer/open) · [匿名审阅结果](../records/qwen-evidence/perception-744/vistext-transfer/open-results.json)

### 改变每个字段的数值尺度

两个连续接口从同一个 256 步父检查点出发。追加的 192 步使用相同的金融对象、坐标、教师 token 数、训练目标、种子和学习率。新接口把字段内每个观测转成相对于十进制原点的残差，并在完整输入中写出原点、倍率和反变换舍入单位。三项元数据对字段内的数值重新排列保持不变。原始精度超出 binary32 残差可还原的范围时，原值也写在对应位置。另保留只改表示、权重逐项相同的零步对照。[数学变换与极端精度测试](../tests/test_qwen_perception_frame.py) · [两组逐步核对](../records/qwen-evidence/perception-744/field-frame/fit-audit.json) · [可加载权重](../records/qwen-evidence/perception-744/gpu/field-frame/fit/adapter.pt)

另从同一 VisText 官方测试集按预先固定的顺序取 16 张新表，年度、类别各八张。与首轮的 32 张相比，原始 CSV、图表编号和数值向量均无重合。新表有 176/212 个观测落在旧插值区间之外，变换后全部进入区间。两批共 675 个原始观测和对应的改数视图都能从实际输入恢复到来源精度，这些表均未触发原值补写。表中三列用同一模型读取各自完整对象。[48 张表的来源边界](../records/qwen-evidence/perception-744/field-frame/public/input-fidelity.json) · [实际输入逐格核验](../records/qwen-evidence/perception-744/field-frame/external-fidelity.json)

| 输入 | 原先 32 张中，原文更匹配原表 | 新 16 张中，原文更匹配原表 | 新表平均完整输入位置 |
| --- | ---: | ---: | ---: |
| 原值文本 | 26 | 14 | 307 |
| 遮值 | 0 | 0 | 264 |
| 数位嵌入 | 29 | 14 | 331 |
| 连续父权重 | 15 | 6 | 277 |
| 普通续训 192 步 | 21 | 12 | 277 |
| 只换尺度，零步训练 | 25 | 10 | 320 |
| 换尺度并续训 192 步 | 21 | 11 | 320 |

换尺度续训与普通续训在新表上同时辨认正确 10 张，只有前者正确 1 张，只有后者正确 2 张。自由描述另取两张新表及其改数版本，换尺度续训的 4 段里有 3 段能凭关系认出来源，4 段都有可核实的定性错误。数位和原值文本都认回 4 段，各有 3 段和 4 段含定性错误。[逐表来源概率、开销与配对差异](../records/qwen-evidence/perception-744/field-frame/source-comparison.json) · [两组匿名评阅](../records/qwen-evidence/perception-744/field-frame/open-results.json)

在新国债周的 16 对数值干预中，标签、非数值位置和字段尺度都相同。换尺度续训两侧都答对 12 对，普通续训答对 3 对。同一模型在单独的绝对利率面板却由普通续训的 24/24 降为 18/24。每字段相对位置有助于部分国债判断，模型恢复绝对单位和自由说明的可靠性仍限制这条路线。192 步实际优化用时 156.9 秒，峰值已分配显存 17.50 GiB。[金融逐题复算](../records/qwen-evidence/perception-744/field-frame/financial-transfer.json) · [训练记录](../records/qwen-evidence/perception-744/gpu/field-frame/fit/summary.json)

### 用公开训练集中的人写描述适配 Qwen

从 VisText 正式训练集按登记的哈希顺序取 64 张完整表，年度和类别各 32 张，共 914 个真实观测。原始 CSV、数值向量和描述与前述 48 张测试表均无重合。每个条件在冻结的数位嵌入上训练 Qwen 最后一层的 1,277,952 个 LoRA 参数，两遍共 128 步。正确配对组每次从原表学习其人写描述。均衡组每份描述各看一次原表和改数表。两组的原文、顺序、每步完整输入长度、6,320 个目标 token 和学习率完全相同。抽查的八份训练原文中，六份有可辨认来源的关系，两份与真实表格有具体冲突，全部样本纳入训练。[训练来源与排重](../records/qwen-evidence/perception-744/published-grounding/data/enrollment.json) · [抽查理由](../records/qwen-evidence/perception-744/published-grounding/training-caption-audit.json) · [两组真实训练轨迹核对](../records/qwen-evidence/perception-744/published-grounding/training-audit.json)

| 模型 | 发表的描述更匹配真实数据 / 16 | 金融定性陈述随数据正确改变偏好 / 24 | 四个金融窗口两段自由说明都能认回 / 4 | 金融字段、数值三种输入全对 / 7 |
| --- | ---: | ---: | ---: | ---: |
| 数位嵌入，冻结语言权重 | 14 | 19 | 4 | 1 |
| 真实来源配对训练 | 15 | 18 | 3 | 0 |
| 每份描述均衡配真实和改数表 | 15 | 19 | 2 | 2 |

两份语言权重在完全相同的 15 张外部表上成功。正确配对组的八段金融说明全部有可核实的定性错误，两个独立窗口的 12 项复评在来源、定性错误和引数错误上完全一致。在另一个中文双字段对话中，模型却能在追问时正确引用全部 12 个数，说明资产 a 在全部六个字段与日期组合中都高于 b。首轮把两项资产概括为共同增长，字段 f 中 b 的始末值均为 2。这个结果支持模型按问题回到数据，同时暴露了它主动概括时的错误。两组实际优化各用 15.0 和 15.1 秒。[金融与公开表逐项迁移](../records/qwen-evidence/perception-744/published-grounding/transfer-results.json) · [中文对话复核](../records/qwen-evidence/perception-744/published-grounding/dialogue-audit.json) · [可加载语言权重](../records/qwen-evidence/perception-744/gpu/published-grounding/matched/fit/language.pt)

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

独立复训沿用相同的单值初始权重、优化器和 256 步预算，更换上下文层初始化及抽样种子。种子 746 答对 97/144，改数两侧都对 19/48，40 对纯数值干预通过 12 对，完整场景通过 3/24。种子 744 的对应结果为 122、34、26 和 11。两次各看过 256 个训练对象，重叠 126 个，其中 52 个承担了相同的训练目标。两个种子都比历史双槽更能响应数值变化，改善幅度对这次训练抽样和初始化敏感。[逐场景对照](../records/qwen-evidence/perception-744/replication-results.json) · [两次训练的对象与目标](../records/qwen-evidence/perception-744/replication-exposure.json) · [复训权重](../records/qwen-evidence/perception-744/gpu/replication/fit)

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

## 完整训练一遍能否稳定迁移

让两个固定种子各看一遍全部 576 个对象，包括 288 个矩阵、288 个集合和 18,833 次可见数值曝光。训练矩阵最多 10 个日期、6 列、60 格，集合最多 4 个日期、5 列、每个对象最多 75 个成员。每个种子前 256 步的源对象、目标类型和坐标都与自己的短训练一致。总步数延长也改变了余弦学习率轨迹。两个长训练使用同一批对象，有 252 个对象在两次承担了相同目标。[完整曝光审计](../records/qwen-evidence/perception-744/coverage-training-audit.json)

| 种子和步数 | 新行业判断 / 60 | 纯数值改动两侧都对 / 20 | 新国债判断 / 72 | 纯数值改动两侧都对 / 16 |
| --- | ---: | ---: | ---: | ---: |
| 744，256 步 | 46 | 12 | 58 | 6 |
| 744，576 步 | 44 | 11 | 42 | 0 |
| 746，256 步 | 40 | 10 | 51 | 3 |
| 746，576 步 | 51 | 14 | 52 | 4 |

四份权重都能对新行业数据中的一部分数值改动正确响应，同一面板遮值为 0/20 对。完整曝光使种子 746 的行业判断多答对 11 题，种子 744 少答对 2 题，两者的名次反转。新国债周的五年期重定价，四份连续权重都未通过任何一对翻转，原值文本通过 8/8。两个种子的长训练各用时 492.6 和 481.0 秒。最高单次成绩不能代表这套训练过程的稳定表现。[新行业对照](../records/qwen-evidence/perception-744/fresh-industry-coverage-results.json) · [新国债对照](../records/qwen-evidence/perception-744/fresh-treasury-coverage-results.json) · [两份完整权重](../records/qwen-evidence/perception-744/gpu/coverage)

对以上四份权重及两份尺度续训重复固定邻域探针，在数值 0 处提高 0.01 的嵌入相对位移为 43.1%–74.0%，在 4.5 处提高相同数值为 0.34%–0.58%。六次拟合都保留了这种水平相关的分辨率差异。[各权重逐项位移](../records/qwen-evidence/perception-744/training-resolution-comparison.json)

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

仅颠倒两个完整字段的展示顺序，12 个问题的真实答案全部相同。连续双槽有 3 个答案随顺序改变，6 个两侧都正确。原值文本 12 次都保持原答案，其中 8 个两侧都正确。单纯的一致性也会保留原有错误。[按干预逐对计数](../records/qwen-evidence/perception-744/multifield-pairs.json)

在每组 12 篇自由说明中，匿名审阅认定连续双槽有 8 篇包含受数据支持的观察，7 篇含具体错误，只有 1 篇明确作出了归属正确的跨加权方式比较。完整文本相应为 12、7、5 篇，数位嵌入为 8、5、0 篇。闭式比较成绩和自由说明中主动提出的比较衡量不同的行为。[60 篇逐项盲审](../records/qwen-evidence/perception-744/multifield-reviews) · [分组结果](../records/qwen-evidence/perception-744/multifield-open-results.json)

双字段连续输入占 1,480 个对象位置，同一行业同一天的两个字段相距 728 或 731 个位置。原值文本占 2,149–2,228 个对象位置，超过评估器的 2,048 位置分支阈值。文本的 72 次请求均采用对象前缀缓存，连续接口全部可以跨对象组批。两组实测分别耗时 626.1 秒和 99.7 秒。这一时间差包含批处理路径的影响。[对应坐标距离](../records/qwen-evidence/perception-744/multifield-coordinate-distance.json) · [完整输入、显存与执行方式](../records/qwen-evidence/perception-744/multifield-costs.json)

### 对应字段靠近后会怎样

另取四个季度的第 31–35 个交易日，每个窗口保留全部 30 个行业的两种收益。列标签显式记录 `(行业, 字段)`，两个字段的定义、公共单位和原始轴说明完整可见。一次按字段分块，一次让同一行业的两个字段相邻。各条件的 24 个问题、原值和实际输入长度逐题相同。在连续输入中，对应位置的距离从 90 缩至 3；在原值文本中，各对象的中位距离从 164–170 缩至 5–6。按物理坐标还原后，CPU 数值编码的 29,491,200 个 BF16 分量中有 984 个受浮点求和次序影响，最大绝对差为 0.00098。[坐标与长度核验](../records/qwen-evidence/perception-744/field-order-input-audit.json) · [实验方案](../records/qwen-evidence/perception-744/field-order-protocol.json)

| 输入与列排列 | 判断正确 / 24 | 仅改数，两侧都对 / 7 | 仅改定义，两侧都对 / 7 | 原始、改数、改定义全对 / 7 |
| --- | ---: | ---: | ---: | ---: |
| 原值文本，分块 | 13 | 0 | 3 | 0 |
| 原值文本，相邻 | 14 | 3 | 3 | 3 |
| 连续双槽，分块 | 14 | 1 | 4 | 1 |
| 连续双槽，相邻 | 11 | 2 | 2 | 1 |
| 遮值，两种排列各自 | 10 | 0 | 0 | 0 |

调换完整坐标的展示次序，文本组在 24 个问题中改变了 15 个回答，连续组改变了 9 个，遮值组改变了 0 个。相邻布局帮助文本在三组完整干预上做对，连续接口在两种布局下均只有一组全对。仅缩短对应值之间的距离，未使该检查点可靠地按字段定义作答。[成对结果](../records/qwen-evidence/perception-744/field-order-comparison.json) · [分块与相邻原答](../records/qwen-evidence/perception-744/gpu/field-order)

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

主留出的 72 个对象视图合计含 7,890 个可见数值、39 个缺失成员和 36 个空集合，42 个可见值为零。连续接口将数值转为 float32，按各字段原单位计算，最大绝对舍入误差为 0.00000153。108 次观测落在历史插值结点区间以外，按端部区间线性外推。数位接口在 19,047 个数位位置上的最大权重全部指向正确数字。这些是模型输入的保真测量，模型引用或解释这些值的准确性见开放说明和国债留出。[输入逐项核验](../records/qwen-evidence/perception-744/fidelity-holdout.json)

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

默认入口读取带可见位和成员长度的原生 Vector 时，首个聊天结束标记位于第 123 个生成 token。原先的默认与显式权重两次运行逐 token 一致，额外记录了结束标记后的两个 token。模型指出首日有观测零和缺失成员、次日为空集合。原始估计值为 4 和 143 美元的两项，它分别引用为 3.63 和 33 美元。[默认推理校验](../records/qwen-evidence/perception-744/serving-verification.json) · [输入](../records/qwen-evidence/perception-744/serving/unordered.json) · [修正停止条件后的原答](../records/qwen-evidence/perception-744/gpu/object-alignment/first-eos/default-unordered.jsonl)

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

重新汇总匿名审阅使用 `python -m scripts.qwen_perception_open_score --reviews "$R/open-source-reviews" --out runs/source-identification.json`。程序按每条回答独立随机的 A/B 顺序找回真实来源，分别计数关系证据、单点证据、弃判和事实冲突，并核对复评与主评是否选择同一物理对象。[原始盲审包和逐条理由](../records/qwen-evidence/perception-744/open-source-reviews)

第一次开放训练在写第一个检查点时遇到优化器说明与状态键重名，耗时 81.1 秒。修正一个元数据键后，两组从登记的同一父权重重新开始。重跑首步的对象、教师 token 和前向损失相同，裁剪前梯度范数分别为 3.060 和 3.026。最终在 A100 上从真实优化器检查点运行 `--resume`，恢复 96 步记录，重新导出的八个状态张量和整个权重文件的 SHA-256 都与原导出一致。[中断和重跑记录](../records/qwen-evidence/perception-744/open-fit-recovery.json) · [恢复校验](../records/qwen-evidence/perception-744/gpu/open-resume-verification.json)
