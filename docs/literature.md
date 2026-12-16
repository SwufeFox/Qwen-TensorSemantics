# 原始研究核对

## 自己检查已经写出的说明

[Huang 等，ICLR 2024](https://proceedings.iclr.cc/paper_files/paper/2024/file/8b4add8b0aa8749d80a34ca5d941c355-Paper-Conference.pdf) 讨论缺少外部反馈时模型能否自行改进推理。[Zhang 等，ACL 2025](https://aclanthology.org/2025.acl-long.1314/) 进一步分析复核提示对已作出判断的干扰。给出已有答案再请模型检查，会同时改变输入内容和生成开销。要判断额外一轮究竟有何帮助，需要对照等预算的重新表述，分开统计找出错误、修复错误和把正确内容改错。

在金融张量实验中，模型可以重新查看完整观测和字段说明。只有原数据、先前的完整回答和新的用户请求进入模型。评阅意见、程序复算、真实标签都留在评分端。把同一回答与另一份数值配对还能检验模型是否会因为新证据而改变原来的判断。该配对是人为干预，只有原始配对能评估模型对自身输出的复核能力。

## 首词分差、整句概率与实际续写

[Wang 等，ACL Findings 2024](https://aclanthology.org/2024.findings-acl.441/) 比较指令模型在选择题上的首词概率与实际文本回答。只给一个字母打分会漏掉先解释后作答的情形。[Vamvas 与 Sennrich，BlackboxNLP 2021](https://aclanthology.org/2021.blackboxnlp-1.5/) 讨论仅用最小句对评估模型的局限。两者都提示要核对模型自己的输出。我们的两条完整说明只有一个关系词不同，先比较该位置的分数，再比较整句和包含结束标记的概率。让模型自由续写时不提供后半句，开放描述时连比较对象都不指定。正确起句、能写出有据的结论、能自主找到值得解释的关系，分别核验。

## 显示顺序与观测归属

[Qiu 等，PairCFR，ACL 2024](https://aclanthology.org/2024.acl-long.646/) 研究了成对反事实训练中只盯住编辑位置的风险。他们在分类问题中结合反事实线索和整体特征对齐。我们借用成对干预的思路，把每个行业的完整数据同时做两种变换。行业名和数据一起换位时，整段说明应保持有效。数据移到另一行业名下时，原说明中的相关名称也要变。额外损失只比较两份说明在共同前缀后首次分歧的词元。若模型只学会了选对名称，未见过的关系词和自由说明仍可能出错，这两项需要独立检验。

[Sun 等，Logit Standardization in Knowledge Distillation，CVPR 2024](https://openaccess.thecvf.com/content/CVPR2024/html/Sun_Logit_Standardization_in_Knowledge_Distillation_CVPR_2024_paper.html) 研究了教师与学生输出尺度不一致时的蒸馏。我们用它提醒自己区分分布差异和候选词之间的相对关系。除全词表 KL 外，取两个条件各自前 32 个候选的并集，在同一组词元上分别减去均值并归一化，再比较方向。这个诊断对正的整体倍数与平移不敏感。它只覆盖局部候选，也没有验证生成内容的真实性。

## 同一张量的不同显示顺序

[TAMO，NeurIPS 2025](https://proceedings.neurips.cc/paper_files/paper/2025/file/2a0a3449c661a33ae093b0825705e150-Paper-Conference.pdf) 用结构保持的行列重排检验表格模型。这里仅允许没有内在次序的行业或测站与完整轨迹一起换位。日期、字段定义、单元格内部的无序性以及国债期限顺序都不改变。如果只换轨迹而保留原名，那就是另一个数值对象，应当允许描述改变。

[R-Drop，NeurIPS 2021](https://proceedings.neurips.cc/paper/2021/hash/5a66b9200f29ac3fa0ae244cc2a51b39-Abstract.html) 在两次随机丢弃得到的子模型之间约束双向 KL 散度。755 轮借用这一训练目标，在相同的已知答案前缀下比较两种完整布局上的下一词分布。固定模型随机性，两组都学习原布局和重排布局下的同一份纠正稿。比较增加一致性损失前后的自由说明、证据归属和纯文本表现。总给同一个空泛答案也可能降低散度，所以要另查回答是否仍随数据变化。[事前方案](../records/qwen-evidence/perception-view-755/protocol.json)

## 举证和结论的顺序

[Wadhwa 等，EMNLP 2024](https://aclanthology.org/2024.emnlp-main.349.pdf) 发现，在他们的蒸馏实验里，把理由放在标签后面仍能提高下游表现，有些设置还优于理由在前。因而不能仅凭增加理由后得分上升，就判断模型在作答时利用了先前生成的依据。746 轮交换过简短证据句和判断句。753 轮检验 752 轮新发现的缺失处理与比较能力之间的冲突，要求模型学习写出被比较行的观测、日期及空缺，再比较相同内容的两种顺序。每份目标的原生词元多重集完全相同，保留每次曝光的全部标签。[方案](../records/qwen-evidence/perception-order-753/protocol.json) · [逐表核对](../records/qwen-evidence/perception-order-753/fit/alignment.json)

## 同一问题下改变证据

[Robustifying Multi-hop QA through Pseudo-Evidentiality Training，第 3.2 节](https://aclanthology.org/2021.acl-long.476.pdf) 把答案出现和推理链所需证据齐全分开。[EviScope](https://aclanthology.org/2026.groundlm-1.20/) 固定问题，分别改变支持信息、干扰信息和矛盾证据，联合检查四种输入上的回答。两篇论文研究文本问答，不能直接说明金融张量上的迁移效果。

752 轮用完整张量改变证据。每份输入都缺一行，缺少无关行业时所问关系仍能判断，缺少被比较行业时应说明缺口。保留其余行业、日期、字段、单位和全部可见观测。可答的两份输入保持遮数位后的格式相同，正确关系相反。模型用同一词表生成解释。另让每份输入等量配到四种说明，控制模板、词频和训练曝光。给定关系的四种回答和没有指定主题的整表说明分别检验。[训练设计](../records/qwen-evidence/perception-support-752/protocol.json) · [实际数据和对应关系](../records/qwen-evidence/perception-support-752/fit/design.jsonl)

## 自选问题和证据是否充分

[Dhuliawala 等，ACL Findings 2024](https://aclanthology.org/2024.findings-acl.212/) 在 Chain-of-Verification 中先生成草稿，再设计核验问题，独立作答后重写。751 轮只借用把提问和回答分开的做法。Qwen 先看完整张量，自选一个问题。新对话只接收完整张量和原样问题，另把这道题移到同一窗口的改数表上。模型提问时选定的对象本身可能泄露结论，所以另查问题是否中立、遮数后能否答对，以及表中证据改变时同一问题的实质答案是否应当变化。[问题和交叉输入方案](../records/qwen-evidence/perception-question-751/protocol.json)

[SQUAB](https://aclanthology.org/2025.emnlp-main.906/) 区分措辞含混与信息不足。[AnTBench](https://aclanthology.org/2026.findings-emnlp.1039/) 区分主动指出异常与被明确要求检查时发现异常。这里保留原始缺失。模型可能询问表里从未记录的期限，也可能没有定义“高波动”或询问没有观测的市场预期。后两种情况涉及解释空间，报告保留逐题理由，不能把所有分歧都归因于缺失值处理。[问题评阅](../records/qwen-evidence/perception-question-751/review/topics/result.json) · [另问证据是否充分的方案](../records/qwen-evidence/perception-question-751/sufficiency/design.json)

## 用模型自己的错误构造监督

[Thorne 与 Vlachos，ACL 2021，第 3 节](https://aclanthology.org/2021.acl-long.256.pdf)要求纠正后的陈述能独立读懂、有证据支持、与待纠正的内容相关。只换成同一主体的另一件真事也可能偏离原意。750 轮让编辑者保留原来的主要对象和比较，再独立检查是否换了话题；额外记录行名保留率和文字变化，不把复用名称等同于语义一致。

[Balachandran 等，EMNLP 2022](https://aclanthology.org/2022.emnlp-main.667.pdf)讨论了手工注入的错误和模型实际产生的错误之间的差距，提出用语言模型填空合成训练数据来训练后编辑模型。这里直接采集 Qwen 在训练张量上的草稿，用原稿、纠正稿分别训练同一模型的语言适配器。测试时两组都直接从完整张量写说明，不会收到草稿、编辑建议或独立核验结果。目标的措辞和长度也会随编辑改变。[训练设计](../records/qwen-evidence/perception-revision-750/protocol.json) · [修订与复核指令](../records/qwen-evidence/perception-revision-750/draft/review-protocol.json)

## 事实核验与证据范围

| 研究 | 对本项目的启发和限制 |
| --- | --- |
| [Eisenschlos 等，Findings of EMNLP 2020](https://aclanthology.org/2020.findings-emnlp.27.pdf) | 作者把表格蕴涵放在中间训练阶段，再检验问答迁移。749 轮在完整张量上监督真假，用同一组输入各见一次正确和错误标签作对照。训练陈述在两个版本上分别执行，核实真假确实相反。 |
| [Table-Text Alignment，Findings of EMNLP 2025](https://aclanthology.org/2025.findings-emnlp.135.pdf) | 作者让标注者给出核验论断所需的表格单元，观察到判断正确和找对证据经常分离。本项目另评理由是否充分，以及调换不同区域对模型回答的影响。推理时仍给全表，不提供参考证据。 |
| [TabFaith，SURGeLLM 2026](https://aclanthology.org/2026.surgellm-1.21.pdf) | 论文区分数值、关系、比较、时间和归属错误，并研究定位和编辑错误片段。这里采用已有的数值、定性与范围、无依据推断评分。匿名核验只在模型回答后进行，不修订回答。 |
| [Yeo 等，EMNLP 2025](https://aclanthology.org/2025.emnlp-main.529.pdf) | 论文通过替换激活研究回答与解释。本项目在输入端交叉替换陈述涉及的行与其余行，测量外部行为的变化。该对照不能证明模型内部采用了何种算法。 |

[核验训练与对照](../records/qwen-evidence/perception-decoder-746/verdictfit/protocol.json) · [举证诊断](../records/qwen-evidence/perception-verdict-749/evidence/protocol.json) · [行级干预](../records/qwen-evidence/perception-verdict-749/row-intervention/protocol.json)

## 从完整张量生成有依据的解释

| 研究与核对位置 | 作者如何处理这个问题 | 与本项目的关系和限制 |
| --- | --- | --- |
| [PLOG，EMNLP 2022，第 4–6 节](https://aclanthology.org/2022.emnlp-main.373.pdf) · [训练入口](https://github.com/microsoft/PLOG/blob/main/train_logicnlg.py) · [预处理](https://github.com/microsoft/PLOG/blob/main/Datasets.py) | 从训练表采样并执行逻辑式。先训练从表生成真命题，再从该模型出发做自然语言生成。作者区分错误、部分正确和完整正确，也区分程序解析失败和执行为假。 | 746 轮沿用两阶段思路。为了检验形式化监督本身的效果，对照组先学相同命题的自然语言表述。原实现允许相关列、指定单元格和预计算排名、和、均值，本项目保留全表，运算只用于离线生成和评分。原文 LOGICNLG 预训练集有 42.66 万条，本实验是小规模迁移检验。 |
| [Eisenschlos 等，Findings of EMNLP 2020，第 3–4 节](https://aclanthology.org/2020.findings-emnlp.27.pdf) | TAPAS 在中间阶段用同类型实体替换和可执行的合成语句训练蕴涵，再测试另一种问答。作者抽查发现，替换实体并不保证新陈述为假。 | 对本表和改数表分别执行每条目标，要求两侧真值相反。保留全部列。三个随机种子共享同一批评测对象，推断时按来源窗口分组。 |
| [ReasTAP，EMNLP 2022，第 2 节](https://aclanthology.org/2022.emnlp-main.615.pdf) | 使用有类型约束的模板生成七类推理样本，程序计算答案，并控制各类分布。 | 训练语料按关系类型均衡，避免某一类标签数量主导。保留未直接训练的表达式和国债期限曲线供迁移检验。合成语法的执行成绩只能说明相应能力。 |
| [TableFormer，ACL 2022](https://aclanthology.org/2022.acl-long.40.pdf) · [TableLoRA，ACL 2025，第 3 节](https://arxiv.org/html/2503.04396v2) · [代码](https://github.com/microsoft/TableLoRA) | 前者用结构注意力偏置处理保持真值的行列重排。后者把行、列位置编码为低秩向量，加到语言层的投影中。 | 先用标签随数据同步移动的干预检查顺序敏感性。行业位置可以重排，时间和期限有序，周内集合不能臆造顺序。结构编码的收益需要另做匹配参数预算的对照。 |
| [TableGPT2，第 2、4 节](https://arxiv.org/html/2411.02059) · [TaMo，第 2 节](https://arxiv.org/html/2512.00947v2) | TableGPT2 让同表不同采样视图中的同一列构成正对，用行列注意力与查询适配器形成列表示。TaMo 将结构编码和序列化原表同时交给语言模型。 | 前者的列语义可能在换数后保持，但本项目要检验模型对变化本身的感知。后者保留了文本路径，必须分别核对两路贡献。两篇论文都不能直接证明单独的数值通道足够。 |

[事先固定的实验设计](../records/qwen-evidence/perception-decoder-746/logical/protocol.json) · [命题生成和执行](../scripts/qwen_perception_logic.py) · [对照与早期结果](qwen_tensor_perception.md#关系说明能否随张量改变)

## 区分输入误差、格式错误和语言偏好

| 原始研究 | 本项目采用的方法与边界 |
| --- | --- |
| [PICARD，EMNLP 2021](https://aclanthology.org/2021.emnlp-main.779.pdf) · [Logic-Level Evaluation，CoNLL 2026](https://aclanthology.org/2026.conll-main.41.pdf) | PICARD 用增量解析拒绝不合法的生成。后者分开检查执行、给定逻辑式生成和无逻辑式生成。本次保留 Qwen 全词表自由输出，另给明确语法，再单独比较合法命题的条件概率。不把语法合规计作事实正确。 |
| [Zhang 与 Nanda，ICLR 2024](https://arxiv.org/html/2309.16042) · [Heimersheim 与 Nanda，2024](https://arxiv.org/html/2404.15255) | 干预方式和衡量方法会影响归因。用同一份数值的两种实际嵌入做双向替换。在完全相同的回答前文后比较下一词的对数概率差，另看自由生成。这个实验只定位输入向量的影响，没有识别语言模型内部的计算过程。 |
| [Holtzman 等，EMNLP 2021，第 3 节](https://aclanthology.org/2021.emnlp-main.564.pdf) · [Zhao 等，ICML 2021](https://proceedings.mlr.press/v139/zhao21c.html) | 前者用领域条件概率校正答案措辞偏好，后者用缺少内容的输入估计标签偏差。本项目用同一张量遮掉数位后的句子概率作参照，保留轴、符号和缺失位置。主分析逐词平均，另列整句对数概率之差。该方法需要候选句和额外前向计算。 |

[自由生成与候选辨认](qwen_tensor_perception.md#能写出命题和能辨别命题) · [定性关系复验](qwen_tensor_perception.md#改数后模型会不会换选)

## 早期数值与时序研究

下表七项研究均已核对全文。

| 原始研究 | 作者直接报告的结论或方法 | 本项目的设计推论 |
| --- | --- | --- |
| [温良剑等，Dependency, Compression, and Synergy](https://arxiv.org/html/2609.14421v1) | MI 描述依赖，IB 组织任务相关的信息保留和压缩，PID 刻画冗余、独有和协同信息。作者还提出广义多模态信息拉格朗日框架。 | 对实际可见输入构造数值和语义分别均衡、联合可解的控制。 |
| [InfMasking](https://proceedings.neurips.cc/paper_files/paper/2025/file/16fe204707eac76cfd0e94296fe98cef-Paper-Conference.pdf) | 随机遮蔽保留不同模态子集，以近似的对比损失对齐部分融合和完整融合表示。作者在受控试验和联合信息重要的任务上报告收益。 | 首轮采用同一监督目标。遮蔽训练损失留到监督基线有效后再做独立消融。 |
| [FactorCL](https://proceedings.neurips.cc/paper_files/paper/2023/file/6818dcc65fdf3cbd4b05770fb957803e-Paper-Conference.pdf) | 多视图共有信息可能遗漏任务相关的独有信息。FactorCL 用互信息上下界和增强近似分解共有与独有信号，并报告六个基准结果。 | 分别保留纯数值、纯元数据和联合任务。 |
| [ChatTS v3](https://arxiv.org/html/2412.03104v3) | 作者用合成时间序列和问答对齐时序编码器与语言模型，在其真实数据基准上报告时序对齐和推理收益。 | 用小型数值编码器产生 token，让同一个语言基座走自回归解码。监督标签由可见数据和程序计算。 |
| [Language Models Still Struggle to Zero-shot Reason about Time Series](https://aclanthology.org/2024.findings-emnlp.201.pdf) | 在该基准上，零样本语言模型在病因推断和问答上只小幅超过随机或简单时序模式匹配，落后于人类，使用上下文预测的收益也有限。 | 准确率和反事实配对正确率一起报告。改写样本和原始样本共用场景分组。 |
| [Do Time-Series QA Systems Read the Time Series?](https://arxiv.org/pdf/2610.05686) | 保持问题和目标的干预可能在相近整体分数下改变单条预测。解释中的数值陈述也经常缺少输入证据。 | 要求可重算的证据和答案同时正确。反事实改变真值时重算标签，另记遮蔽导致不可判定的样本。 |
| [Set Transformer](https://proceedings.mlr.press/v97/lee19d/lee19d.pdf) | 将集合元素交互建模为注意力，用不变池化产生集合输出。诱导点版本降低自注意力复杂度。 | 首轮用共享逐元素映射与对称池化，用元素重排核对不变性。 |

未经验证的假设包括短的数值 token 能改善证据正确率、这个改进会保留在未见数值区域，以及较短序列能抵消额外编码器开销。四联组检验这个数据生成过程需要联合输入。模型分数、删除输入后的掉分和 A/B 差异均不足以量化 PID synergy。

项目另用公开的 ChatTS-8B 权重复测了时序补丁、官方文字摘要和整列缺失回退。报告给出 60 日金融矩阵上逐题配对的结果，可与上表所引论文的训练设计一并查阅。[ChatTS-8B 金融迁移实测](chatts_transfer.md)
