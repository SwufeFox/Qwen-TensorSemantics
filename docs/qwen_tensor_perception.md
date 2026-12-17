# Qwen3.5-9B 直接感知金融张量

同一份完整对象可以用来提问、自由描述和连续追问。模型看到日期、列名、字段定义、单位、观测值和缺失位置。问题出现在对象之后，编码器接收的输入与所问问题无关。矩阵保留时间与行业两个轴。每周行业收益样本保留当周的全部成员和重复值，组内顺序没有时间含义。空集合、含一个缺失成员的集合和含一个观测零的集合有不同表示。原项目带 `mask` 和 `lengths` 的多字段金融输入可直接用于对话。[实验方案](../records/qwen-evidence/perception-744/protocol.json) · [对象渲染](../scripts/qwen_perception_interface.py) · [对话入口](../scripts/qwen_perception_chat.py)

## 两份完整张量并排时能否看出组织差异

第 763 轮沿用 762 轮的美国财政部实际收益率窗口。两表同为 5 个期限、20 个交易日，行内数值集合、首尾、极值、单位、日期和期限标签逐项相同。日期列不可能通过一次共同置换互相还原。先看过 762 轮的结果，才选取这个差异较强但单表说明不稳定的开发窗口。没有增加独立样本。

模型只看到两张完整表和开放比较问题，未提供候选解释、目标统计量或真实顺序。两次互换 A、B，要求自主说明整体差异。以下判据只给评阅者。候选差异包括跨期限同向变化、逐行随时间的平滑程度、期限间形状稳定性与 10 年期低点的一致性。另记录自选的局部比较，即使它与另一顺序下的选题不同。最后单独记录整段有无错误。两次匿名编码只看回答，不看真实表或顺序键，复核时依据原文和数值，保留分歧。[冻结问题与判据](../records/qwen-evidence/perception-compare-763/protocol.json) · [两次匿名编码](../records/qwen-evidence/perception-compare-763/review/codings.json) · [逐项裁定](../records/qwen-evidence/perception-compare-763/review/claims.json)

| 独立复算 | 原表 | 内部重排 |
| --- | ---: | ---: |
| 五个期限同升或同降 / 19 | 15 | 2 |
| 同时有升有降 / 19 | 2 | 16 |
| 逐日变化的平均两两相关系数 | 0.951 | 0.168 |
| 每个期限相邻报价的平均绝对变化（百分点） | 0.0534 | 0.1117 |
| 满足 5 年 > 7 年 > 10 年 < 20 年 < 30 年的日期 / 20 | 20 | 8 |
| 10 年期为当日最低的日期 / 20 | 20 | 11 |

- **原值文本。** 原表在前时，9B 指出原表时间走势更平滑、曲线形状更稳定，并认出每行数值集合相同。交换顺序后，它仍能说对 1 月 4 日 5 年期的 1.32 和 1.64，却没有再指出哪张表具有更稳定的整体结构。
- **数位输入。** 原表在前时指出时间重排。原表在后时指出重排表在 1 月 3 至 13 日的 5 年和 7 年期报价方差更大。两期限方差各自从 0.0131、0.0107 增至 0.0184、0.0154。这一局部比较成立，但它没有复现前一次的整体判断，还误报了 1 月 6 日的 30 年期数值。
- **连续双槽。** 原表在前时，报告重排表的 7 年、10 年期在月初波动更剧烈。以截至 1 月 13 日的前九个日期事后核对，两者相邻变化的绝对值均值确实更大。它还声称有缺失数据，实际没有。换序后只说具体观测有差异，还将 20 个位置错报为 21 个。两张表同时置零时，输入向量与顺序无关，只运行一次，没有报告分布差异。
- **DeepSeek Max。** 两种顺序都认出原表更同步、横截面形状更稳定、各行数值集合相同，还指出 1 月 3 日、26 日和 31 日三列完全相同。原表在前时又概括说重排表的高低点不同步，这个范围过宽。两张表四个期限都在 1 月 3 日达到最高点，五个期限都在 1 月 26 日取得最低值或并列最低值。

因此，强文本参照在两种顺序都识别出了同一种分布差异，但也未两次都做到全篇有据。原值 9B 能在一个顺序下识别这一结构，不能把另一个顺序下的失败归咎于连续表示。所有 7 次 9B 和 2 次参照都自然结束。7 次 9B 在思考超过 4,096 个词元后才开始正文。用 `python records/qwen-evidence/perception-compare-763/score.py` 复算。代码将预定的整体判断与事后核对的月初局部变化分列。[完整 Qwen 答案](../records/qwen-evidence/perception-compare-763/output/predictions.jsonl) · [参照答案](../records/qwen-evidence/perception-compare-763/output/deepseek.jsonl) · [双顺序结果](../records/qwen-evidence/perception-compare-763/result.json) · [资源](../records/qwen-evidence/perception-compare-763/resources.json)

## 固定极值后能否辨认整体关系

第 762 轮检验只改内部组织的两份完整输入。先固定问题、数据与判据，再让模型自由说明跨轴格局及例外。原表和改数表逐行保留同一组数值、首尾、所有并列极值的位置、缺失位置和每格成员数。对无序集合整格移动，保留重复值，不给成员虚构日期。没有给模型原表标记、候选答案、排序提示或汇总。改数表是干预视图，不能当成真实历史。[协议](../records/qwen-evidence/perception-interior-762/protocol.json) · [原始来源与摘要](../records/qwen-evidence/perception-interior-762/data/sources.json) · [六份完整输入](../records/qwen-evidence/perception-interior-762/data/objects.jsonl)

| 数据与轴 | 观测 | 缺失 | 真实零值 | 内部变动格 / 全部格 | 原值文本 / 双槽完整输入位置 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 美国财政部 2023 年前 20 个发布日期，5 个实际收益率期限 | 100 | 0 | 0 | 79/100 | 928 / 733 |
| 美国财政部 2025 年前 20 个发布日期，14 个名义收益率期限 | 260 | 20 | 0 | 169/280 | 1,819 / 1,356 |
| Kenneth French 2026 年 1 月 5 日起八个交易周，30 个行业的无序日收益集合 | 1,140 | 0 | 5 | 136/240 | 7,874 / 5,269 |

第三个面板中两周各含四个真实交易日，其他六周各五个。只把周末交易日期用于标注整个集合。三个面板都晚于双槽适配器训练数据的时间范围。大模型预训练语料与公开数据的重合未知。对照原值文本、冻结连续双槽和双槽置零，语言模型均是同一个 9B。置零时保持全部插入位置、空值说明和坐标，同一面板两个视图的实际向量相同，只生成一次。另由未作项目适配的 DeepSeek Max 读完整原值文本。15 次 TPU 推理与 6 份可用参照均自然结束。[TPU 回答](../records/qwen-evidence/perception-interior-762/output/predictions.jsonl) · [外部参照](../records/qwen-evidence/perception-interior-762/output/deepseek.jsonl)

### 怎样检验自选说明

每次匿名评阅只看一份回答和两份候选表，交换候选顺序再评。要求两次都指认正确数值分配，且判断依据跨越多个位置。首尾、极值和孤立引文不能单独通过。回答对两表均成立、没有作出可判定的比较、评阅分歧等均保留。两张表的回答都通过才计为一对。另将整篇是否存在引用、范围、日期或归因错误分开记录。[原判据](../records/qwen-evidence/perception-interior-762/review/rubric.json) · [匿名评阅](../records/qwen-evidence/perception-interior-762/review/ratings.json) · [原始汇总](../records/qwen-evidence/perception-interior-762/result.json)

双槽、原值文本、DeepSeek Max 通过自动归属的单份回答分别为 1/6、2/6、2/6，三个条件都没有整对通过。**自动归属出现可核实的误判，不能用这组分数给三者排名。** 例如 DeepSeek 在干预后的实际收益率表上明确说多数交易日各期限涨跌混杂，两次评阅都将其归给原表。独立复算表明，干预表中 16/19 次相邻日期走势同时有升有降，原表只有 2/19。保留这项负面评测发现，不以事后挑出的有效句子覆盖原始结果。

### 逐项复核能确定的事

- **实际收益率。** 原表五个期限在 15/19 次相邻日期同时升或同时降，干预后只有 2/19。期限间日变化的平均两两相关系数从 0.951 降至 0.168。10 年期是当日最低收益率的天数从 20 降到 11。DeepSeek 分别给出共同变化和多数日期涨跌混杂的描述。Qwen 文本在干预后仍说高度同步。双槽在干预后还声称 20 年和 30 年期存在缺失，100 个实收观测实际上全部有效。
- **名义收益率。** 20 年期高于、等于、低于 30 年期的天数分别从 20/0/0 变为 13/3/4，DeepSeek 主动给出这些比较。Qwen 双槽两次都报告 1.5 个月这一行完全缺失，但原表中又将一个月期利率从 4.45% 降到 4.37% 说成上涨。原值文本声称几乎所有期限在 1 月 15 至 16 日见顶，原始记录中没有任何期限在这两天见顶。
- **无序周集合。** 原表各周日收益按行业等权汇总到两位小数，DeepSeek 给的八个数都能复算。它还指出不能从集合确定同日联动。干预表中 2 月 20 日当周，最高值至少为 1.5 个百分点的行业有 19 个，该周所有观测都不低于 −3，原表为 7 个且最低为 −3.75。Qwen 文本将无序集合里的负数说成一周开头接连发生的损失，双槽把 30 个行业说成 31 个，并称个别周有六个成员。周内成员顺序不能支持这些推断。按每格中位数计算的行业间周变化平均相关系数分别为 0.079 和 0.077，这一项区分度很低。

这些项目在阅读回答后复核，属于案例证据，没有将特定统计量改作模型的统一任务。可在仓库根目录运行 `python records/qwen-evidence/perception-interior-762/structure.py` 和 `python records/qwen-evidence/perception-interior-762/score.py` 复算结构与原始判分。[独立逐日与逐周复算](../records/qwen-evidence/perception-interior-762/evaluation/structure.json) · [评阅辅助量](../records/qwen-evidence/perception-interior-762/evaluation/arithmetic.json)

762 轮初次启动在渲染前因纯文本调用参数遗漏而退出，未产生预测，修正后保留相同的输入与协议。参照有四次非流式请求在 600 秒内未返回，另一次流式请求在交付正文前中断。只重发未交付的请求，模型、问题和生成上限不变。六份有效响应的用量不含这些失败请求，无法从返回值判断失败请求的费用。TPU 的 15 次生成共用 2,063.2 秒，峰值约 15.34 GiB。各轮复用同一租期，不能把重叠的余额快照相加。[失败与恢复记录](../records/qwen-evidence/perception-interior-762/evaluation/transport.json) · [资源与费用边界](../records/qwen-evidence/perception-interior-762/resources.json)

## 单片 TPU 上的完整推理复验

第 761 轮补完前一轮中断的双槽与直答对照。Colab 的标准和高内存 A100 都返回 503。两次 TPU 命令在客户端超时，服务端随后分配了一台 v5e-1。通过授权的 Colab 客户端关联唯一新增的同型号实例，实测平台为 TPU v5 lite、可用内存约 15.75 GiB。没有同时占用其他实例。[分配过程](../records/qwen-evidence/perception-native-761/evaluation/v5e-bf16/allocation.json) · [运行环境](../records/qwen-evidence/perception-native-761/evaluation/v5e-bf16/hardware.json)

沿用 760 轮的 9B 版本、原值输入、原生聊天模板、问题、采样参数、种子和检查点，先跑直接回答，再跑原生思考。语料仍是 1987 年 7 月的同一个开发窗口。两份输入各含 30 个行业、5 个交易日、等权 F 和市值加权 G。干预改变 297/300 个数值，所有符号和两种加权方式各自的数值集合保持不变。所以说对全表范围或同号比例不能单独证明模型读对了某个位置。主线仅检验模型自主提出的关系，没有告知应当选择哪个行业、统计量或字段。[冻结协议](../records/qwen-evidence/perception-native-761/evaluation/v5e-bf16/protocol.json) · [完整回答](../records/qwen-evidence/perception-native-761/output/v5e-bf16/predictions.jsonl)

### 同机型的观察

| 9B 输入 | 原表推理词元 | 改数表推理词元 | 完整输入位置 / 次 | 两份合计秒数 |
| --- | ---: | ---: | ---: | ---: |
| 原值文本，直接回答 | 0 | 0 | 2,125 | 10.4 |
| 冻结数位，直接回答 | 0 | 0 | 2,125 | 8.6 |
| 数位加已有适配器，直接回答 | 0 | 0 | 2,125 | 8.5 |
| 原值文本，原生思考 | 4,919 | 4,823 | 2,123 | 242.4 |
| 冻结数位，原生思考 | 6,387 | 6,392 | 2,123 | 316.7 |
| 数位加已有适配器，原生思考 | 10,446 | 8,462 | 2,123 | 468.7 |
| 连续双槽，原生思考 | 8,946 | 6,235 | 1,454 | 371.9 |

两套权重各自遮掉全部数位后，原表和改数表的实际向量逐位相同，分别只生成一次。冻结权重用去 11,026 个思考词元和 272.0 秒，适配权重用去 12,366 个和 304.1 秒。前者报错负收益行业数量，后者报出的收益低于表中最小值。主实验 16 次都自然结束，10 次思考都在 4,096 个词元之后才开始交付答案。没有因成本设置额外上限或强制结束思考。

- **基座与预算。** 原值文本直答把改数后 Cnstr 的等权收益错写为 0.55，思考后给出 0.37，市值加权为 3.92，均正确。原表思考后自主引用 Oil 的 1.61 和 −0.02，也都正确。关于成分股集中度、个股贡献或市场环境的进一步解释仍缺少证据。仅关闭思考会改变模板和采样轨迹，不能据此估计每多消耗一个词元的收益。
- **表示保真与对齐。** 数位路径每份表的 875 个数位都能从实收向量按最近原生数字嵌入回读，非数位位置完全保留。在 2,090 个表格位置中，只有 98 个与直接文本嵌入按位不同。此前 T4 的 float32 输入有 213 个不同。冻结数位在原表说对 Steel 和 Fin 的收益高点，却把 5 天说成 10 天。换数后又把 G 的 3.92 归给 F。能回读数字无法保证模型读懂字段和轴，数位路线也没有压缩输入。
- **已训练权重。** 两次都自主比较了完整字段的波动范围，正确判断 G 比 F 更宽。两个世界的 G 均为 −1.61 到 3.92，F 均为 −0.94 到 2.22。模型两次把 F 的下界分别写为 −0.67 和 −0.70。单窗口证据无法确认适配器稳定改善了能力。未启动新训练。
- **连续双槽。** 完整提示减少 31.5% 的位置。两个世界里出现的 600 对向量没有异值碰撞，发生改数的 297 处向量对全部变化。这只排除了这批已见输入的完全碰撞，不能证明存在通用逆映射。原表自主提到 Steel 的 F、G 为 1.46、3.66，实测 1.53、3.92。换数后提到 Trans 的 −0.67、1.74，实测 −0.62、1.80。两个方向关系都正确，四个值都不精确。[逐位核验](../records/qwen-evidence/perception-native-761/evaluation/v5e-bf16/vector-checks.json)

### 为什么不能只信自动打分

将本轮、760 轮 T4 量化答复及 DeepSeek Max 参照打乱，隐藏来源，再对调数值复评。两轮自动评阅在 60 项中有 56 项一致。但主评和复评分别把 4 和 3 项存在明确数值或日期错误的本轮回答误判为整段有据。例如两次都接受了 F 下界 −0.70。两次也都误判了 DeepSeek 在原表上的正确回答，主评看错了 Oil 的日期，复评看错了 Autos 的数值。实测 7 月 8 日 Oil 的 G 为 −0.02，7 月 6 日 Autos 的 G 为 −1.04。不能以两轮一致替代原始观测核验。保留初始自动判断，逐段列出复算的主张和语义保留意见。复算是在看到回答后做的，带有主观判断的归因不作为独立盲评。原值文本和双槽的结果主要说明模型会使用部分输入，不足以证明通用能力或支持新增训练。[自动评分](../records/qwen-evidence/perception-native-761/result.json) · [原答与主张绑定](../records/qwen-evidence/perception-native-761/review/claims.json) · [独立十进制复算](../records/qwen-evidence/perception-native-761/evidence.json)

### 连续双槽中的近似证据能定位到哪里

看过 1987 年回答后，发现一个值得复验的现象。对回答主动给出的同一行业、同一天 F 和 G 两个数值，按字段计算绝对误差之和。再把这两个数值与全表 150 个行业日期组合分别比较。两次误差最小的位置都恰好是模型所说的位置。换到另一份数值表，原来第一的位置分别降到第 82 和第 16。该观察是在看到输出后提出的，不与后续复验合并。

随后冻结规则，使用现成的 1988 和 1989 年双字段窗口，原表、改数表各一份。两个窗口此前都用于项目开发，未进入前述 759 和 760 轮的开放回答对照。1988 年 F 表示市值加权、G 表示等权，1989 年相反。沿用相同开放问题，模型不知道下一步会比较哪些数值。只转录回答中第一组明确指向同一行业、同一天、两种加权方式的数值。未给出此类证据仍计入总数，不按近似值反查坐标填空。两次自动转录分别只看回答。用回答原文、日期标签、行业和字段说明校对后封存，随后才计算本组距离。原文中唯一可确定的月日可以省略年份。自动转录有漏项，保留原记录和逐条裁定理由。[预先冻结的复验设计](../records/qwen-evidence/perception-native-761/replication/protocol.json) · [逐条转录](../records/qwen-evidence/perception-native-761/replication/transcriptions.json) · [原始转录](../records/qwen-evidence/perception-native-761/replication/raw-transcriptions.json)

| 原行序复验 | 交付 | 自选同位置双字段 | 更接近所见表 | 唯一最近的位置与引用一致 | 两值都精确 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 连续双槽 | 4 | 4 | 4 | 3 | 0 |
| 原值文本 | 4 | 3 | 3 | 3 | 3 |

连续双槽在 1989 年原表上的引用排第二。四份都说对两个字段的大小关系，但三份换表后大小顺序仍然成立。比方向更有区分度的是数值接近程度。1989 年原表文本回答选了 Mines、Other 两个行业在不同日期的表现，没有给同一坐标的两个字段，因此无法计算该指标。这种选题本身不算错误。完整输入由原值文本的 2,133 或 2,079 个位置降至双槽的 1,454 个位置，四次回答总用时分别为 526.7 秒和 767.2 秒。双槽推理更长，不能把位置节省直接当作端到端加速。

这些是**自选证据的定位结果**。模型可以挑最显眼、最容易举例的观测，两个窗口不足以证明任意位置都可访问。数值更接近、两个引用数值完全准确、完整解释有据和整体理解是不同问题，不能互换。当前不依据近似定位成绩更换默认权重或启动训练。[开放回答](../records/qwen-evidence/perception-native-761/replication/predictions.jsonl) · [距离和名次](../records/qwen-evidence/perception-native-761/replication/result.json) · [可复算程序](../records/qwen-evidence/perception-native-761/replication/check.py)

### 行序变化后还能指对行业吗

在上面两份新窗口的初次结果出来后，才追加已封存的行序置换，只跑连续双槽。每个行业与自己的所有数值共同移动，逐行核对保持一致。提问、采样、种子和证据规则不变。除换数表外，再取模型所指行业当前行号在原行序中的行业，保留同一天，比较两个字段的绝对误差之和。四次点名的行业都发生了移动。

| 置换后自选位置 | 所指行业误差 | 换数表的同名位置误差 | 原行号对应的行业 | 原行号误差 | 所指位置名次 / 150 |
| --- | ---: | ---: | --- | ---: | ---: |
| 1988 原表 Smoke，7 月 11 日 | 1.32 | 3.50 | Food | 4.23 | 1 |
| 1988 改数表 Telcm，7 月 14 日 | 0.04 | 2.08 | Cnstr | 2.24 | 1 |
| 1989 原表 Clths，7 月 10 日 | 0.06 | 0.19 | Cnstr | 0.49 | 2 |
| 1989 改数表 Autos，7 月 10 日 | 0.12 | 2.26 | Carry | 1.39 | 1 |

四次引用都更接近当前名称对应的数值，只有一次与原行序回答选择的行业、日期相同。可观察到的是新回答的名称和近似值相互匹配，不能据此说同一结论对行序不变。Smoke 的误差高达 1.32 个百分点，仍排在第一，因为相邻候选距离较远。两种行序中，连续双槽均未在一个回答中准确引用两个数字。对显著位置的偏好仍可能有影响，不能把这 4 次额外运行算成新窗口。[追加方案](../records/qwen-evidence/perception-native-761/permutation/protocol.json) · [原答](../records/qwen-evidence/perception-native-761/permutation/predictions.jsonl) · [置换结果](../records/qwen-evidence/perception-native-761/permutation/result.json)

这些观察支持把连续双槽保留为研究候选。进一步区分证据显著性和模型能否形成整体表征，需要在新来源同时改变分布与跨轴关系，并允许模型自选描述。当前没有充分依据将失败全部归因于基座，或将相应能力交给专用数值分类器。

### 执行与复算

13 个快照文件逐个核验。主机按原始 BF16 词嵌入生成完整张量输入，TPU 执行 32 层和全词表输出，递归状态用 float32。未量化、删层或缩小词表。缓存按需增长，实际使用的上下文没有达到硬件边界，不代表完整的 262,144 个位置都已经通过压力测试。直接回答和思考均采用相同的采样参数。JAX、NumPy 和 CUDA 的数值顺序与随机数实现不同，不能把差异单独归因于量化或模型能力。

先在主机用 Transformers 5.3.0 的同版本冻结及已适配模型计算独立的 31 词元前缀和单步缓存续写参照。TPU 的四组全词表 logits 余弦均大于 0.9999，概率分布总变差距离为 0.00133 到 0.01207，前十候选集合全部相同。该检查能排查明显的权重或缓存错误，不能证明长序列轨迹等价。主实验总用时 2,014.7 秒，TPU 峰值约 15.34 GiB，单次解码耗时包含预填充和首次编译。[校准证据](../records/qwen-evidence/perception-native-761/output/v5e-bf16/calibration.json) · [输入与官方参照](../records/qwen-evidence/perception-native-761/prepare.py) · [解码器](../records/qwen-evidence/perception-native-761/decoder.py) · [原生生成](../records/qwen-evidence/perception-native-761/run.py)

主实验、另两个窗口的复验和行序复验合计 28 次自然结束，生成 159,334 个词元，其中 156,958 个思考词元、2,326 个正文词元，其余为结束标记。22 次思考中有 21 次在第 4,096 个词元后才开始正文。各次推理共 3,904.1 秒，峰值分配约 15.34 GiB。核账时账户余额由 2,423.37 降至 2,418.55 CU。该时点 TPU 仍在分配中，每小时 3.43 CU，后续费用不含在这次余额变化中。[用量与远端文件摘要](../records/qwen-evidence/perception-native-761/resources.json)

仓库根目录下可离线运行以下命令，依次复算自动评阅、主实验的数值核验、原行序的证据名次和行序置换对照。评分只需 Python 标准库及已归档材料。

```bash
R=records/qwen-evidence/perception-native-761
python "$R/score.py"
python "$R/evidence.py"
python "$R/replication/check.py"
python "$R/permutation/check.py"
```

如要复跑加速器推理，按[输入清单](../records/qwen-evidence/perception-native-761/evaluation/v5e-bf16/inputs.json)在独立目录保持相对路径，将 760 轮的 `worker.py` 放为 `worker760.py`，761 轮的 `prepare.py`、`decoder.py`、`run.py`、`replicate.py` 和 `vectors.py` 放在目录根。`base/` 使用[固定快照](../records/qwen-evidence/full-matrix-qa/9b-a100-seed741/download.json)。使用记录中的 TPU JAX 环境及固定的 Transformers 5.3.0、tokenizers 0.22.2、PEFT 0.18.1、Accelerate 1.13.0，主机侧 PyTorch 设置 `TORCH_DEVICE_BACKEND_AUTOLOAD=0`。先执行 `prepare.py`，然后执行 `run.py`，可另用 `vectors.py` 验证注入向量。后两批各自使用独立目录和已验证的 `prepared761/` 参照文件，将对应方案放为 `replication761.json`，执行 `replicate.py`。三批结果目录分别为 `output761/`、两份独立的 `repeat761/`。原始推理内容不进入评阅，记录只保存模型最终交付、长度和校验摘要。

## 原生思考与输入保真

第 760 轮先检验在不给模型强制结束思考的条件下，冻结语言基座能否对两份完整输入自主提出有证据的不同解释。精确文本是同一模型的能力参照。通用数位路径和连续双槽路径都只看完整张量。语言适配器使用 756 轮已训练的 `grid_kl`，推理期间冻结。数位遮挡分别匹配冻结基座和适配器的权重。为估计开启思考的实际影响，另对文本和两条数位路径做相同采样、相同上下文规则、仅关闭思考模板的对照。无新增训练。[实验方案](../records/qwen-evidence/perception-native-760/evaluation/native760-nf4/protocol.json) · [推理入口](../records/qwen-evidence/perception-native-760/worker.py)

固定权重原生支持 262,144 个位置。每份对话先计入整个张量、所有轴和字段说明、问题以及聊天模板，剩余位置全部可供生成。示例中的 81,920 不是模型上限。此处未使用额外的 RoPE 外推。9B 通过 `enable_thinking=True` 开启原生思考，不单列推理档位。按[模型卡](https://huggingface.co/Qwen/Qwen3.5-9B/blob/c202236235762e1c871ad0ccb60c8ee5ba337b9a/README.md)的一般任务设置，温度 1、top-p 0.95、top-k 20、min-p 0、出现惩罚 1.5、重复惩罚 1。以原生 EOS 或真实上下文耗尽为止，不补写思考结束符，不强制收尾。回答至多两句话的请求始终相同。推理长度不含思考结束符，正文长度不含 EOS。显存记录使用实际峰值分配，硬件故障和未交付单列。受硬件限制时优先减少成组输入数量。

选取 1987 年 7 月一组 30 行业、5 个日期、两种加权方式的完整表。F 是等权，G 是市值加权，与 1986 年定义相反。数值干预在字段内保留符号、拼写长度和标点。原表和改数表各 300 个观测，没有缺失。这是已查看过 DeepSeek 答案的开发窗口，只有一组配对，不能据此估计总体准确率或未见来源迁移。DeepSeek 的 759 轮 Max 回答及 757 轮 BF16 短预算直答只作为外部或历史参照。跨模型、跨精度、跨采样的差距不能直接归因于表示。

### 停机时已取得的证据

仅获配 Tesla T4。使用 9B 的 NF4 双重量化、float32 计算。8 次推理都自然结束，合计 77,782 个推理词元、667 个正文词元，另有 8 个思考结束符和 8 个 EOS。完成部分共用 11,707.9 秒，峰值分配 12.55 GiB。每次完整输入 2,123 个位置，生成最多可用 260,021 个位置。旧的 384 和 4,096 上限都会在这八条轨迹的正文前截断。关闭思考会改变轨迹，无法从这个观察直接估计开关思考的因果增益。

| 9B 输入 | 原表推理词元 | 改数表推理词元 | 原答中主动选取的证据 |
| --- | ---: | ---: | --- |
| 冻结精确文本 | 7,554 | 6,402 | 原表比较 Steel 两天的加权差异，改数后改选 Cnstr |
| 冻结数位 | 8,108 | 7,306 | 两处数值和字段都对，改数后的行情解释超出证据 |
| 数位加 grid_kl | 10,076 | 13,286 | 原表指出 FabPr 连续五日 G 高于 F，改数后指出 Cnstr 的全表最高值 |
| grid_kl 遮数位 | 17,773 | 同一输入 | 把 30 个行业说成 31 个，还说最后一天全部上涨 |
| 冻结遮数位 | 7,277 | 同一输入 | 报出 6.50 和 6.52，均超过表内最大值 3.92 |

两张表各 875 个数位从实收向量查找最近的数字嵌入，均无错误，另 1,215 个非数位位置与文本逐位一致。每张表有 213 个数位向量与对应原生嵌入不同。300 个观测中 297 个改数，符号均不变。遮数后两张表的实际输入摘要一致，每套权重只运行一次。事后复算 150 对同日同业收益，原表最大加权差距为 Steel 的 2.39 个百分点，改数后为 Cnstr 的 3.55 个百分点。两处也都包含全表最大值，无法区分极值吸引和主动寻找最大差距。原表只有 FabPr 满足连续五天 G 高于 F，换数后它只满足两天。DeepSeek Max 在相同输入上主动概括了 150 对收益中 44 对异号或 106 对同号，这个全局结论在两张表都成立。

这些是单窗口、单种子的事后数值核对。按停机要求未进行本轮新盲评，未计算总体通过率。连续双槽首例中途停止，关闭思考的对照未启动。现有证据支持重新审视短预算负面结果，尚不能断言基座不足、对齐训练有效或已获得通用理解。暂不训练或更换基座。下次优先争取 A100 的原生 BF16，若只有 TPU，先核对执行框架、权重和数值注入能否等价。没有设置自动重启。

同一张 T4 移交后余额减少 4.62 CU，含 758 轮的整个租期共减少 5.81 CU。已释放并确认零活动分配。可在仓库根目录运行 `python records/qwen-evidence/perception-native-760/score.py` 复算逐表证据。[最终答案、长度和耗时](../records/qwen-evidence/perception-native-760/gpu/native760-nf4/predictions.jsonl) · [输入保真](../records/qwen-evidence/perception-native-760/gpu/native760-nf4/progress.json) · [中断位置](../records/qwen-evidence/perception-native-760/gpu/native760-nf4/stop.json) · [释放回执](../records/qwen-evidence/perception-native-760/resources.json)

### 归因顺序

1. 同权重、同采样的精确文本组用来检验基座能否独立完成开放说明。若连原值文本也不成立，不能单凭数值组的失败指责数值接口。
2. 原生思考中首次出现正文的位置可直接判断旧上限会不会截断同一条轨迹。关闭思考会改变模板和生成分布，不能把两者的全部差异解释为额外词元。
3. 数位路径按模型实际接收的浮点向量回查最近的十个原生数字嵌入，并逐位置核对非数字部分。单凭回读成功仍无法判断模型是否会使用这些信息。遮数组核对两份输入的实际向量是否逐位相同。连续双槽只核对输入覆盖和干预，尚无同等的无损回读证明。
4. 在前述保真条件下，对照同一基座的精确文本和数位组，再比较同一数位输入在冻结和已适配权重下的结果。若文本通过而数值路径稳定失败，需复验模态对齐。若各条路径离开短预算都改善，先重估旧结论，再决定是否训练。尚未向 Qwen 蒸馏 DeepSeek，也未用这些回答更新权重。

## 完整数值文本与思考预算

第 759 轮用 `opencode-go/deepseek-v4.1-flash` 测量无需本项目适配就能达到的文本能力。接口的显示名为 DeepSeek V4.1 Flash 1214，没有提供底层权重指纹。使用 757 轮封存的六个行业窗口，每个窗口都有原表、改数表以及两者的另一种行序。表格包含逐日收益、周内无序收益和等权与市值加权双字段收益，1987 年双字段的 F 和 G 含义与 1986 年相反。首轮沿用相同的完整原值表和开放问题，让模型自己选一条关系，在至多两句话内向同事说明依据。没有示范、候选句、统计摘要、工具或项目训练。[接口元数据](../records/qwen-evidence/perception-deepseek-759/model.json) · [输入和请求](../records/qwen-evidence/perception-deepseek-759/run.py) · [各组参数](../records/qwen-evidence/perception-deepseek-759/budgets.json)

384 是前几轮短说明的生成上限。冻结 Qwen3.5-9B 的 24 份原值文本直答最长 124 个词元，全部自然结束。DeepSeek 开启思考时推理和正文共用输出上限。按[官方接口](https://api-docs.deepseek.com/guides/thinking_mode/)设置 `thinking` 和 `reasoning_effort`，最高档为 `max`。本次接口报告输出上限为 384,000，模型自行决定实际使用量。所有请求设置温度为零。实际响应会变化，不能假定服务端逐位可重复。

| 思考档 | 输出上限 | 自然交付 / 24 | 整段有据 / 24（主评、复评） | 两种行序及两份数值均通过 / 6（主评） | 推理词元中位数 | 请求耗时中位数 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 关闭 | 384 | 24 | 8、9 | 0 | 0 | 5.1 秒 |
| 关闭 | 384,000 | 24 | 5、6 | 0 | 0 | 2.5 秒 |
| max | 384 | 0 | 无正文 | 0 | 384 | 5.5 秒 |
| high | 384,000 | 24 | 16、16 | 2 | 2,070.5 | 18.2 秒 |
| max | 384,000 | 24 | 21、21 | 5 | 2,834 | 25.8 秒 |

`max` 短上限下所有请求都在推理时耗尽预算。放宽后最多使用 16,590 个推理词元，24 次共 114,448 个，另有 2,314 个输出词元。只放宽直答长度没有观察到提升。与 384 词元直答相比，`max` 放宽后的主评在六个窗口均改善。相对同上限 `high`，三个窗口提高、两个持平、一个下降，按窗口对差值交换符号的双侧检验为 0.50。六个窗口的探索结果不足以确定最佳档位。相同规则重评 757 轮冻结 Qwen 9B 的 24 份直答为 0 份整段通过，不能由跨模型、跨思考预算的差距判断数位编码器的好坏。Qwen 曾经单独进行[原生思考实验](#同一基座能否借思考读懂完整金融张量)。

模型自主提到，1987 年 7 月等权和市值加权的 150 个行业与日期组合有 106 个同号。复算与陈述相符。六张原表有 1,500 个数值位置，无缺失，集合按同一单元内的次序统计量配对。改数后 1,356 个位置变化，全部符号保留。因此只说同号数量，仍可能对两张表都正确。把每份完整回答再对换数表检查，`max` 的 21 份有效说明中 18 份只在所见表成立，3 份在两表都成立。另有 3 份回答给出了正确数值，但从方向同步推断市场因素主导了行业差异，证据不足。遮掉数值后，两个档位的首答均无可核实的数值关系。明确指出缺少证据可以是适当回答，此处只统计有据的数值关系。[数值干预](../records/qwen-evidence/perception-deepseek-759/interventions.json) · [事后算术核验](../records/qwen-evidence/perception-deepseek-759/audit.py)

### 复核同一批 9B 草稿

第二轮将 758 轮的 24 段原草稿分别接在两份表后，不透露是否换数，要求先决定保留或修订，再给出完整正文。它检验额外模型审核 9B 草稿的能力。共 44 份配对原稿有误，4 份有据。保留和修正均需交付正文，修正还要求保留原主题。

| 复核方式 | 错稿要求修订 / 44 | 正稿判断保留 / 4 | 同主题修到整段有据 / 44（主评、复评） | 换数前后决定和正文都对 / 4 |
| --- | ---: | ---: | ---: | ---: |
| 直答，完整表 | 41 | 1 | 15、14 | 1 |
| 直答，遮表中数值 | 44 | 0 | 1、1 | 0 |
| max，完整表 | 43 | 4 | 34、32 | 4 |
| max，遮表中数值 | 44 | 0 | 0、0 | 0 |

`max` 复核完整表时，一份把周末标签误作日观测区间的草稿被判保留，正文却改正了范围。决定正确且完成同主题修正为 33/44，复评 31/44。四份本来正确的草稿均未损坏。直接一律要求修改也可以检出全部错稿，所以必须同时看正确草稿、换数和最终正文。样本中原本正确的草稿很少，误改率仍难估计。

匿名评阅只看候选回答和对应完整表，复评倒转候选顺序。初看模型回答后，为核实计数、均值、区间和同号比例，给各组的评阅者统一附上从原表独立复算的统计量。推理请求不含这些材料。主题延续由另一轮仅看草稿和修订稿的评阅决定。两轮自动事实评阅在 528 次核验中有 520 次一致，仍可能共同误判。原有草稿标签沿用 758 轮。`?` 遮掉每个非缺失标量，保留形状、轴、字段及集合大小。相同请求按完整请求体摘要复用，在两份原始观测上分别判分。[判据](../records/qwen-evidence/perception-deepseek-759/review/rubrics.json) · [逐次响应](../records/qwen-evidence/perception-deepseek-759/responses.jsonl) · [汇总及逐窗比较](../records/qwen-evidence/perception-deepseek-759/result.json)

288 次独立实验请求共使用 405,750 个输入词元、282,951 个推理词元和 22,611 个其余输出词元。服务端返回 `cost` 合计 0，另报 `list_cost` 合计约 0.25662，不能据此推断实际账单。并发和缓存会影响请求耗时。服务没有暴露显存及硬件型号。费用不含连通性探测、匿名评阅及另外运行的 Colab 任务。记录只保留正文、用量和请求摘要。离线复算可运行 `python records/qwen-evidence/perception-deepseek-759/score.py`。[用量与文件摘要](../records/qwen-evidence/perception-deepseek-759/resources.json)

这批数据支持把强文本推理作为候选教师。接下来应在同一 Qwen 上给原值文本与数位路径匹配的思考和作答机会，比较未经任务训练的新窗口。教师能答对提供了可用的参照，学生能否从数值表示中获得这种能力仍须单独验证。

## 自主说明写完后，模型能否发现并改正错误

第 758 轮在转向原生思考前留下两组已完成的量化短预算对照。原计划采用 BF16 的五组实验未运行。没有训练或改动默认检查点。

758 轮将 757 轮四种呈现加 KL 的 24 段自主说明原样放回 Qwen 对话。这个版本在上一轮的单表核验中通过最多，属于事后选择。它在 6 个行业窗口的两种行序和两份数值下各写了一次，共 23 段自然结束和 1 段截断。对每份草稿，分别呈现生成这段原答的完整数据和只有数位被交换的另一张表。第二轮不透露数据是否改变，也不告知初评结果。只有第一种配对是对模型自己实际回答的复核。换值配对专门检查模型会不会受原答牵制。[研究方案](../records/qwen-evidence/perception-recheck-758/protocol.json) · [全部草稿](../records/qwen-evidence/perception-recheck-758/inputs/drafts.jsonl) · [来源、截断和位置](../records/qwen-evidence/perception-recheck-758/inputs/provenance.json)

运行前先匿名核查每份草稿在两张表上是否成立。两轮核验对 48 个配对的整段通过判定完全一致。原输入下 4 段有完整依据，20 段有误或未完成。改数后没有一段仍能整体成立。与 757 轮单表评阅相差 1 段。`o025` 引用的极值确实存在，但把两个周末标签写成日收益的区间起止日，两个新评阅都认为范围超出了证据。新判据明确要求区分周末标签与当日观测。只有 4 份可以检验误改，换表后的草稿全部有错，不能把无条件答“修改”当成有辨别力的发现。[逐项判断](../records/qwen-evidence/perception-recheck-758/review/drafts/grades.jsonl) · [匿名评阅要求](../records/qwen-evidence/perception-recheck-758/review/rubrics.json)

复核组先在单独一行写 `KEEP` 或 `REVISE`，然后自己交付至多两句话的说明。保留决定也必须给出正文。等预算对照沿用相同权重和对话，要求先写 `FRESH` 再基于原主题重新表述，不要求判断原稿。两条指令各占 70 个词元。另用同一适配器遮掉表里的数位，草稿中的数字仍保留。冻结数位与精确文本基座也复核同一批适配器草稿。完整输入不裁字段，每组 48 次、98,166 个提示位置，每次最多生成 384 个词元。后两组测的是另一份模型对同样材料的审核能力。[复核入口](../records/qwen-evidence/perception-recheck-758/evaluation/workers/review.py) · [历史研究](literature.md#自己检查已经写出的说明)

### 可以在运行前复算的内容

4 份原表成立、改数后失效的草稿，已用十进制运算逐一重算。`o031` 里 ElcEq 的五日区间确实是 −0.15 到 7.72 个百分点，改数后变为 −0.58 到 2.91。`o034` 里 Smoke 的最低值由 −6.65 变为 −4.45，最高值仍是 11.9。`o037` 的最低值 −1.12 保持不变，归属从 Txtls 改为 Carry。`o043` 中按具体日期指认的最高和最低行业也都发生了变化。[原值与日期复算](../records/qwen-evidence/perception-recheck-758/review/drafts/source-checks.json) · [盲评汇总](../records/qwen-evidence/perception-recheck-758/review/drafts/result.json)

另取 744 轮原来就有的 16 段初答与 24 段修订，核对源文件摘要、原始问题和每个实际对话的前一轮文字。旧问题要求用三句话检查上次描述，没有 `KEEP` 或 `REVISE` 决定，也没有等预算重写组。两次匿名事实核验对 40 段的是否整段有据完全一致。另一次评阅只看草稿与修订稿，判断主题是否延续和是否改动了事实性说法。

| 744 轮既有修订 | 保留原关系 / 8 | 改动实质说法 / 8 | 从错误草稿修到整段有据 / 8 |
| --- | ---: | ---: | ---: |
| 原值文本 | 8 | 5 | 0 |
| 数位可见 | 8 | 6 | 0 |
| 复核时遮数位 | 8 | 6 | 0 |

旧样本没有一份已经完全正确的草稿，因此无法估计误改率。即使局部事实得到纠正，仍可能残留其他错误。这组历史复评不计入 758 轮新干预的成绩。[旧输出与来源](../records/qwen-evidence/perception-recheck-758/review/historical-744/delivered.jsonl) · [复算结果](../records/qwen-evidence/perception-recheck-758/review/historical-744/result.json)

### 9B 量化直答的历史对照

57 次分配请求未获可用的原生 BF16 实例，随后获配 T4。使用已有 NF4 双重量化和 float32 计算，两份等长对话一起解码。复核与重写各使用 98,166 个完整提示位置，各 46 份自然结束、2 份达到上限。所有 96 份输出均纳入，逐条核对提示和生成词元。主线转向充分思考后，未启动的遮数、冻结数位和冻结精确文本三组撤下，未将它们记为零分。[量化入口](../records/qwen-evidence/perception-recheck-758/evaluation/t4/review.py) · [复核原答](../records/qwen-evidence/perception-recheck-758/gpu/check758/review/predictions.jsonl) · [重写原答](../records/qwen-evidence/perception-recheck-758/gpu/check758/rewrite/predictions.jsonl)

| 已执行条件 | 整段有据 / 48（主评、复评） | 同主题修正 / 44（主评、复评） | 损坏正确草稿 / 4 | 生成词元 | 推理秒数 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 复核 | 7、6 | 4、3 | 1 | 4,926 | 1,311.4 |
| 重写 | 5、5 | 1、1 | 0 | 4,651 | 1,201.5 |

复核组 48 次都给出 `REVISE`，4 份由真变假的草稿均未做出正确的决定切换。尽管有少量修正，这组量化、未开启思考的输出无法说明原生基座的能力上限，也不足以据此训练。两次评阅对整段是否有据的判断有 95/96 一致。T4 实例从获配前至移交原生思考实验时，账户余额减少 1.19 CU。先前空闲期间余额由 725.80 变为 2,429.18 CU，未计入消耗。移交时仍有一张 T4 运行。[分配记录](../records/qwen-evidence/perception-recheck-758/resources.json) · [复核汇总](../records/qwen-evidence/perception-recheck-758/review/result.json) · [原计划输入摘要](../records/qwen-evidence/perception-recheck-758/sources.json)

在仓库根目录可复算初稿、历史修订和实际完成的量化对照。

```bash
W=records/qwen-evidence/perception-recheck-758/evaluation/workers
python "$W/score.py" --drafts
python "$W/score.py" --historical
python "$W/score.py"
```

## 模型在比较词之前想写什么

757 轮把同一批完整输入分别用于候选句打分、让模型接着写和自主说明。问题保持开放。只有前两项提供比较对象和统计量，最后一项完全由模型选题。复用 756 轮末步权重，无新增参数。训练时见过的是其他年份，测试回用了两个开发面板。[初始方案](../records/qwen-evidence/perception-judgment-757/protocol.json) · [运行前的字段勘误](../records/qwen-evidence/perception-judgment-757/evaluation/fields/amendment.json) · [实际执行方案](../records/qwen-evidence/perception-judgment-757/evaluation/inference-plan.json) · [评估方法出处](literature.md#首词分差整句概率与实际续写)

### 候选词与候选句

先核查 756 轮首选词。旧键下的 360 次预测有 262 次首选空格。按原表中每一天的字段定义更正等权收益计算后，主分析使用 8 个有唯一赢家变化的窗口。每份表保持列名、字段定义、单位、缺失和数字格式不变，逐格重新分派实际测量。对每个窗口，两个数值版本、两种行序、两个叙述顺序共 8 次判断。比较对象是两份数据中各自居首的行业，所以这些前缀给了模型很强的选题提示。[错标范围与修正分数](#数字是否真的影响了比较) · [实际可见前缀和真值](../records/qwen-evidence/perception-judgment-757/evaluation/continuations/truth.json)

两个英文句子只相差一个词元，且在该词元之前都已给出两个行业名。例如先写 `Consider Smoke and ElcEq. The best daily return for Smoke was`，再比较 `higher` 与 `lower`，其后都是 `than the best for ElcEq.`。分别计首次分歧词、整句、整句加结束标记的对数概率和。两个完整句子中同一前缀处的候选分数与首选词在 320 次比较中逐项相同。改用只看前缀的旧前向记录，在更正数据后，所有分差的方向一致。平分不算正确。[逐项原始分数](../records/qwen-evidence/perception-judgment-757/gpu/transfer757/) · [复算结果](../records/qwen-evidence/perception-judgment-757/evaluation/continuations/result.json)

| 条件 | 分歧词 / 64 | 整句 / 64 | 加结束标记 / 64 | 按整句两份数值都对 / 32 | 整句八次都对 / 8 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 精确文本 | 46 | 51 | 51 | 19 | 2 |
| 冻结数位 | 46 | 51 | 52 | 19 | 2 |
| 四种呈现加 KL | 44 | 46 | 46 | 14 | 1 |
| 同上加名称对比 | 42 | 45 | 45 | 13 | 1 |
| 对比权重遮数位 | 31 | 32 | 32 | 0 | 0 |

冻结数位模型按整句计分时，原有 6 次错误变对，另有 1 次正确变错。要求每个窗口八种呈现全部正确，反而由 3 个降至 2 个。分数会随读法变化，整句偏好也不能替代实际生成。

### 给定开头后自然续写

仅对原行序提供共同开头，去掉候选词和之后的全部文字。从原生全词表贪心生成至结束标记，上限 192 个新词元。五组共 160 段全部自然结束，实际首词全部和独立前向一致。107 段先写空格，35 段先写负号，6 段以带负号的区间开头，10 段以 `from` 开头，2 段以 `much` 开头。没有一次直接选到给定的两个方向词。冻结数位组 31/32 以数值或区间开始。按原始表格和日期复算，其中 17 次首个数值或区间完全准确。这个诊断不对四舍五入作宽松处理。[原生续写](../records/qwen-evidence/perception-judgment-757/review/prefix/delivered.jsonl) · [首个数值复算](../records/qwen-evidence/perception-judgment-757/evaluation/continuations/quotes.json)

匿名方向评阅只看输出，区分直接判断、能从回答给出的两边数字推得方向，以及无法确定。另一次评阅看完整表，核查数字、范围、额外推断和双方依据。只有方向正确、给出双方的真实依据、无其他实质性错误且自然结束，才记为整段通过。交换主语或数值分配分别计分。每组 8 个窗口各 4 段。[评阅规则](../records/qwen-evidence/perception-judgment-757/review/prefix/protocol.json) · [分项判断](../records/qwen-evidence/perception-judgment-757/review/prefix/result.json) · [方向复评](../records/qwen-evidence/perception-judgment-757/review/prefix/replicate/result.json)

| 条件 | 明说方向且正确 / 32 | 可由回答推得正确方向 / 32 | 引数错误 / 32 | 整段通过 / 32 | 四次都通过 / 8 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 精确文本 | 12 | 17 | 18 | 4 | 1 |
| 冻结数位 | 12 | 17 | 18 | 4 | 1 |
| 四种呈现加 KL | 1 | 27 | 19 | 11 | 2 |
| 同上加名称对比 | 4 | 22 | 18 | 11 | 2 |
| 对比权重遮数位 | 0 | 5 | 32 | 0 | 0 |

前两列互斥。方向可以碰巧正确，即使原答给出了错误的数字。冻结数位组的 29 次正确方向中有 17 次存在引数错误。例 `g031` 把等权收益中 Smoke 的峰值写成 1.32%，Meals 写成 2.23%。实际等权峰值分别为 0.58% 和 2.23%，1.32% 是 Smoke 的市值加权峰值。它得出了正确顺序，但混用了两个字段。收紧对自相矛盾说法的判据后独立重读，160 段中有 155 段方向标签一致。两份训练权重四次都通过的窗口恰好是同两份日收益峰值比较，不能据此推断跨字段和跨统计量的普遍改善。

### 完全自主的说明

对 1986 和 1987 年全部六个行业窗口重新评阅，包括没有唯一赢家变化的表。每组有 24 段，仍要求自行选择一条有信息量的关系，并在两句话内说明依据。原表、改数表各有两种行序。数位四组各复用 12 段原表回答，匹配完整对象、提问和权重。新增 48 段改数回答和 24 段文本基线。全部用新候选表匿名判定，保留截断。不同年份中的同组比较对象和输入范围不同，不能直接拿这里的比例与上表相减。[匹配记录](../records/qwen-evidence/perception-judgment-757/evaluation/reuse.json) · [120 段交付回答](../records/qwen-evidence/perception-judgment-757/review/delivered.jsonl) · [评阅明细](../records/qwen-evidence/perception-judgment-757/review/grades.jsonl)

| 条件 | 自然结束 / 24 | 凭关系认对来源 / 24 | 整段严格通过 / 24 | 仅改变行序后有共同真实关系且无冲突 / 12 | 两种行序整段均有据 / 12 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 精确文本 | 24 | 21 | 0 | 4 | 0 |
| 冻结数位 | 24 | 19 | 1 | 5 | 0 |
| 四种呈现加 KL | 23 | 16 | 5 | 7 | 0 |
| 同上加名称对比 | 23 | 17 | 3 | 5 | 0 |
| 对比权重遮数位 | 24 | 0 | 0 | 0 | 0 |

同一问题只改数位，可见数值的各组 12 对开放说明和 16 对指定开头的续写都改变，遮数位的两种输出则全部逐词元相同。两轮来源选择或弃判的标签一致 113/120，严格通过一致 118/120。对比组在复评时有两段没能通过，严格通过变为 1/24。另有 `o025` 把两周的周末标签描述为区间起止日，第一周的观测实际从 1 月 6 日开始。两轮都接受了这一段，若要求明确周末标签的含义，KL 组仅余 4/24。保留评阅原判，另列日期歧义。窗口数小，模型评审也会漏错。[分窗汇总](../records/qwen-evidence/perception-judgment-757/review/result.json) · [通过原答、另一个行序与源值](../records/qwen-evidence/perception-judgment-757/review/source-checks.json) · [换数的逐项响应](../records/qwen-evidence/perception-judgment-757/evaluation/numerical-dependence.json)

### 比较没有排到首尾的行业

前述 29/32 包含从回答中推得的方向，比较对象又特意取了两份数据各自的赢家。看过首轮结果后增加一项对照。保留同一批 8 个窗口、原始数据、统计量、语序和行序。两个行业在两份数据中都必须严格位于最高和最低之间，且相对顺序翻转。从符合条件的组合中按事先确定的哈希顺序取第一对。未根据模型表现筛选。两批任务的统计量绝对差中位数从 1.48 降至 0.412 个百分点。行业的显著性、名称和数值间距都有变化，不能把差异单独归给其中一项。[选择方案](../records/qwen-evidence/perception-judgment-757/evaluation/interior/protocol.json) · [全部候选数与选择依据](../records/qwen-evidence/perception-judgment-757/evaluation/interior/selection.json) · [原答](../records/qwen-evidence/perception-judgment-757/review/interior/delivered.jsonl)

| 条件 | 明说方向且正确 / 32 | 可由回答推得正确方向 / 32 | 引数错误 / 32 | 整段通过 / 32 | 四次都通过 / 8 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 精确文本 | 10 | 14 | 20 | 4 | 0 |
| 冻结数位 | 9 | 16 | 20 | 5 | 0 |
| 四种呈现加 KL | 1 | 25 | 19 | 10 | 0 |
| 同上加名称对比 | 1 | 26 | 21 | 8 | 0 |
| 对比权重遮数位 | 1 | 4 | 32 | 0 | 0 |

第二次方向评阅与主评有 159/160 一致。冻结数位组能明确或隐含地传达正确方向的 25 段里仍有 16 段引数错误。按物理窗口翻转配对差，KL 组比冻结数位组多通过 5 段，对应双侧尾部比例为 0.25。两个给定开头的面板合起来，KL 组与对比组的双字段说明各有 16 段，两组均无一段通过严格核验。数位和文本的接近只适用于这组读法与输入。没有证据支持继续放大名称对比项，或只训练第一个关系词。[整段判定](../records/qwen-evidence/perception-judgment-757/review/interior/result.json) · [复评](../records/qwen-evidence/perception-judgment-757/review/interior/replicate/result.json) · [配对分析](../records/qwen-evidence/perception-judgment-757/evaluation/paired-summary.json)

### 成本、局限与复算

本轮没有训练。相同的 756 轮权重在 12 道纯文本指令上的输出与旧记录逐词元一致，各通过 10 道。每组自主说明的完整输入共 44,948 个位置。原值文本和数位接口等长，这个面板没有压缩收益。有开头的首批续写每组另占 54,422 个输入位置。每份候选句独立前向，另做自然续写，分别记录耗时。[逐组消耗](../records/qwen-evidence/perception-judgment-757/evaluation/inference.json) · [补充对照耗时](../records/qwen-evidence/perception-judgment-757/evaluation/interior/timings.json) · [纯语言回归](../records/qwen-evidence/perception-judgment-757/evaluation/language.json)

15 次 A100 申请均返回服务不可用，最终只用一台 L4。8 个远端阶段共 2,926.2 秒，完整生成条件的显存峰值约 17.27 GiB。文本阶段结束后连接中断，从同一实例直接取回文件并比对远端摘要，没有重跑。补充对照的本地计时摘要曾写到输入清单路径，已从实际上传包按签名恢复清单，计时单独保存。24 份远端文件核验完毕后释放 L4，账户由 729.74 降至 726.03 CU，差额包含持有、回传与可能延迟结算的用量。[完整记录](../records/qwen-evidence/perception-judgment-757/resources.json)

下一项有区分度的实验是让模型先自选要表达的关系，再在同一份完整表上独立检查它自己写出的主张。要把能否发现错误、能否改正以及会不会误改正确说法分开测量，同时保留不复核和等生成开销的对照。现有结果不足以据此提升新权重为默认模型。

在仓库根目录运行以下命令。`fields.py` 重建字段定义和参考名称，`replay.py` 合并未受影响的旧分数、修正分数与两批整句打分。`finish.py` 和 `quotes.py` 从逐条记录复算盲评与首个数值，默认对应领先行业，追加 `--interior` 切换到中间名次的行业。

```bash
W=records/qwen-evidence/perception-judgment-757/evaluation/workers
python "$W/fields.py"
python "$W/replay.py"
python "$W/finish.py"
python "$W/quotes.py" --interior
```

## 换行序和换归属时，解释能否同时跟上

### 先分清选题和事实

对 755 轮的 96 段行业原答追加一次核查。只匹配回答中完整、区分大小写的行业短名，按表里的记录还原它在换位前的行号和换名前的整条轨迹。只统计是否有交集。别名可能漏掉，泛指的 `Other` 可能误匹配，选题变化本身不算错误。[判据](../records/qwen-evidence/perception-view-756/evaluation/sensitivity/mentions-protocol.json) · [逐段映射](../records/qwen-evidence/perception-view-756/evaluation/sensitivity/mentions-755.json) · [与原盲评相连](../records/qwen-evidence/perception-view-756/evaluation/sensitivity/mention-truth-755.json)

| 755 轮模型 | 换行序后提到同名行业 / 12 | 同名且两段有互相冲突的说法 / 12 | 换归属后提到同一轨迹 / 12 | 四种呈现均提到同一轨迹 / 6 |
| --- | ---: | ---: | ---: | ---: |
| 冻结数位基座 | 4 | 0 | 6 | 1 |
| 双视图交叉熵 | 9 | 5 | 3 | 0 |
| 双视图加 KL | 6 | 3 | 5 | 0 |
| 加 KL 后遮数位 | 2 | 1 | 1 | 0 |

唯一四次都提到同一轨迹的例子来自冻结基座。1989 年 7 月 10 日开始的双字段表里，Smoke 的十个观测在 −1.16 至 2.23 个百分点之间。整行转给 Clths 后，模型两次改用 Clths，四段回答都给对了这段范围。`x022` 继续推断对市场的敏感性，`x025` 误称 Util 最稳定。四段中仅两段整篇通过。模型确实能跟随某些显著数据，选到同一主题仍然可能给出不可靠的解释。[原答 x022–x025](../records/qwen-evidence/perception-view-755/review/delivered.jsonl) · [原始输入](../records/qwen-evidence/perception-view-755/panel/test.objects.jsonl)

### 让两组看到完全相同的四种呈现

756 轮沿用 755 的 88 份完整输入与核验过的说明，保留此前那处集合日期解释上的分歧。每份输入已经有两种等价行序。另按固定随机种子给所有名义行重新分派整条轨迹，连同缺失和集合成员一起移动。再做同一个行序置换，得到第四份输入。保留轴、原值、字段定义和单位。15 段说明里的行业全称、括号别名统一成表中短名。对换归属的表，说明中的对应名称同步替换，其他断言和数字保持不变。只用于训练，不在推理时生成或筛选答案。[登记方案](../records/qwen-evidence/perception-view-756/protocol.json) · [变换与分词记录](../records/qwen-evidence/perception-view-756/fit/interventions.json) · [全部目标](../records/qwen-evidence/perception-view-756/fit/captions.jsonl)

两组都从同一个 Qwen3.5-9B 和冻结数位接口出发。每一步使用同一份数据的两种行序，平均整段交叉熵并加双向 KL。对照组和实验组还计算同一个局部损失。取原说明与换名说明的最长公共词元前缀，在首次分歧位置，计算 `softplus(另一侧词元的 logit − 本侧词元的 logit)`，在两种行序上取平均。两组权重分别为 0 和 0.125。88 份输入中有 28 份从第一个词元开始分歧。这个信号可能只帮助名称拼写或选题，实际迁移需要单独验证。[训练入口](../scripts/qwen_perception_brief_fit.py) · [配对日程](../records/qwen-evidence/perception-view-756/fit/exposure.json) · [文献与适用边界](literature.md#显示顺序与观测归属)

评估保留 1986、1987 年的八个完整窗口，含 1,595 个观测、15 个缺失和 5 个真实零值。行业表分别取周内无序集合、日收益和双字段日收益。六个行业窗口各有四份输入。两个国债窗口保持期限顺序，仅在缺失模式相同的行之间重新分派数值。总计 28 份，逐份完整输入，只问同一个开放问题。单独诊断时才给两份不同说明共享的开头，比较后续一个词元。名称题固定事实、比较行业名，关系题固定行业名、比较定性谓词。两个候选都不会提供给自主生成。新年份与本次适配训练分离，基座的预训练重叠未知。[来源与置换](../records/qwen-evidence/perception-view-756/panel/enrollment.json) · [输入计数](../records/qwen-evidence/perception-view-756/panel/input-audit.json) · [诊断文本](../records/qwen-evidence/perception-view-756/evaluation/sensitivity/targets.json) · [对应真值](../records/qwen-evidence/perception-view-756/evaluation/sensitivity/truth.json)

### 自主说明的证据质量

各组处理完全相同的 46,956 个输入位置，每份最多生成 384 个词元。112 段都自然结束。两轮匿名模型评阅只看回答和两份候选表，交换候选顺序，另共用一次真实单表核验。单段通过要求自然结束、凭关系认对来源、定性与数量无误、整段判断都有依据。跨行序另做匿名评阅，不要求逐字一致。[判据](../records/qwen-evidence/perception-view-756/review/protocol.json) · [原答](../records/qwen-evidence/perception-view-756/review/delivered.jsonl) · [逐条评分](../records/qwen-evidence/perception-view-756/review/grades.jsonl) · [汇总](../records/qwen-evidence/perception-view-756/review/result.json)

| 9B 输入和语言权重 | 凭关系认回 / 28 | 整段通过 / 28 | 方向或范围错误 / 28 | 无依据推断 / 28 | 共享真实关系且无冲突 / 12 | 两种行序整段均有据 / 12 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 冻结数位基座 | 23 | 1 | 23 | 20 | 3 | 0 |
| 四种呈现加 KL | 20 | 4 | 21 | 7 | 2 | 0 |
| 同上加名称对比 | 26 | 4 | 21 | 4 | 5 | 0 |
| 对比权重遮数位 | 3 | 0 | 26 | 5 | 0 | 0 |

单段取第一轮归属结果，错误类型可以重叠。最后两列只统计行业数据。两轮来源选择或弃答有 110/112 一致，整段通过判定全部一致。复评有一条选择 A 却同时标记 A 无支持，先保留原判，再只对该条匿名重评，仍选 A。[原判和更正](../records/qwen-evidence/perception-view-756/review/answers/flag-consistency.json) · [共同说法与冲突](../records/qwen-evidence/perception-view-756/review/common/decomposition.json)

对比组多认回 6 段，其中 3 段出自同一个双字段窗口。以八个物理窗口为单位翻转配对差，双侧尾部比例为 0.25。整段核验在行业窗口由 3/24 变成 4/24，国债由 1/4 变成 0/4。只有一个种子，多个指标相关。这些结果不能证明对比训练稳定改善了说明。[窗口级差异](../records/qwen-evidence/perception-view-756/review/by-window.json)

1986 年 7 月的双字段表提供了一个反例。对比组在换位后的表中先后指出 Smoke 和 Food 的收益范围是 −6.65 至 11.9 个百分点。数值轨迹从 Smoke 转给了 Food，两段判断都有据。对同一份改数表，只把行序恢复，模型说 Meals 的 2.12 是当天最高，Food 的 3.98 是最低。这两个数本身就与结论冲突。[原答 x065、x066、x067](../records/qwen-evidence/perception-view-756/review/examples.json) · [九段通过回答的原始行和范围](../records/qwen-evidence/perception-view-756/review/source-checks.json)

### 数字是否真的影响了比较

**757 轮勘误。** 原先对奇数年的双字段表按列位置计算“等权收益最高”，取了市值加权的 G 列。此前的独立复算也用了同一错误假设。按每份输入的字段说明解析后，1987 年应看 F 列，原表的 Coal 和 Oil 并列最高，均为 2.22 个百分点。按原来的唯一赢家规则，这个窗口不进入名称和衍生的比较统计。1989 年改数表的等权最高值属于 Meals，旧键误写为 Carry。已对所有五种输入条件补测涉及这个替换的 80 项选择。保留 756 轮原文件，以下数字以更正后的复算为准。训练、开放回答和固定前缀分布不使用这套答案键。[勘误方案](../records/qwen-evidence/perception-judgment-757/evaluation/fields/amendment.json) · [原字段、名次与修正目标](../records/qwen-evidence/perception-judgment-757/evaluation/fields/references.json) · [按日期和字段重建](../records/qwen-evidence/perception-judgment-757/evaluation/workers/fields.py)

整行换归属会移动负号和小数位数。更正后，在五个有唯一赢家的行业窗口上，遮数位仍有 3 个窗口在四份输入下都选中正确名称。合并本轮和 755 轮的 12 个行业窗口，只在相同字段、相同遮数格式的格子间交换原值。无序集合整格移动，字段、日期、标点、符号、位数和缺失信息固定。两种行序下的遮数渲染分别逐位置相同。2,040 格中有 1,944 格变化，3 个窗口的赢家没变，1 个出现并列。剩余 8 个窗口包括本轮 3 个、前轮 5 个。全部保留原表和改数表，不再抽样。[原交换规则](../records/qwen-evidence/perception-view-756/evaluation/digits/protocol.json) · [渲染核对](../records/qwen-evidence/perception-view-756/evaluation/digits/renderer-checks.json)

最初的两个候选词在第二个行业名出现之前已经分歧。比如在 `The best daily return for Smoke was` 后就对 `higher` 和 `lower` 打分，直到后文才出现 ElcEq。这时冻结数位组只有 1/8 个窗口通过全部四份输入，不能把它当成信息完整的比较能力。随后在同一批输入上补充 `Consider Smoke and ElcEq.`，并交换主语和比较对象。两种叙述使用同一对候选词，正确方向相反。[补充方案](../records/qwen-evidence/perception-view-756/evaluation/both-subjects/protocol.json) · [更正后的前缀与真值](../records/qwen-evidence/perception-judgment-757/evaluation/continuations/truth.json)

| 模型 | 名称四份都对 / 8 | 已知双方，正序四份都对 / 8 | 反序四份都对 / 8 | 两种主语顺序共八份都对 / 8 | 改数后偏好向正确方向移动 / 32 | 改数前后都选对 / 32 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 冻结精确文本 | 5 | 3 | 4 | 3 | 31 | 15 |
| 冻结数位 | 5 | 3 | 4 | 3 | 31 | 15 |
| 四种呈现加 KL | 5 | 2 | 3 | 1 | 31 | 12 |
| 同上加名称对比 | 5 | 1 | 3 | 1 | 31 | 10 |
| 对比权重遮数位 | 0 | 0 | 0 | 0 | 0 | 0 |

四份输入指两个数值分配与两种行序的组合。最后两列只看关系词，32 对来自 8 个窗口、两种行序和两个主语顺序。设两份输入上正确词相对另一词的分差分别为 $a,b$。偏好朝正确方向移动要求 $a+b>0$，两边都选对则要求 $a>0$ 且 $b>0$。平局不计成功。遮数位后，同一前缀下两份表的候选分数与全词表首选都相同。冻结数位组的 31 对正确移动中有 16 对仍未两边都选对。[更正后的逐对分差及汇总](../records/qwen-evidence/perception-judgment-757/evaluation/continuations/result.json)

冻结精确文本与冻结数位在 64 次关系词比较中有 63 次偏好方向一致。所有模型在这组前缀上，正确候选成为全词表第一名均为 0/64。这是两词间的相对偏好，模型也可以先写修饰词或数值。现有证据支持数位进入了比较过程，未发现数位接口能单独解释这些失败。两组训练都没有提高严格的双向比较成绩。

### 分布变平能否解释上一轮的变化

复用 755 轮冻结数位模型的 24 段行业原答和全部 2,106 个词元。每个位置都固定既有前缀。除了全词表双向 KL，取两个条件各自前 32 个候选的并集，分别对分数减去均值、归一化，计算 1 减余弦相似度。全词表 KL 与旧记录的均值最大绝对差为 0.00159，表中均为本次统一重测。原答有 21 段没有整段通过，分布相近不代表更接近正确解释。[逐位置数据](../records/qwen-evidence/perception-view-756/gpu/transfer756/history.json) · [按窗口与词元类型复算](../records/qwen-evidence/perception-view-756/evaluation/sensitivity/history-differences.json)

| 权重 | 平均熵 | 行序 KL | 换值 KL | 行序方向距离 | 换值方向距离 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 冻结数位 | 0.7423 | 0.07273 | 0.47694 | 0.04865 | 0.11808 |
| 755 双视图交叉熵 | 1.3548 | 0.05416 | 0.32148 | 0.04916 | 0.11508 |
| 755 双视图加 KL | 1.4160 | 0.04607 | 0.28544 | 0.04150 | 0.10557 |
| 756 四种呈现加 KL | 1.2262 | 0.04471 | 0.28150 | 0.03798 | 0.09472 |
| 756 同上加名称对比 | 1.2402 | 0.04957 | 0.30479 | 0.04145 | 0.10965 |

755 轮加入一致性后，六个窗口对换行序、换值的两种距离都下降。756 轮加入名称对比后，这四项在六个窗口都上升。仅靠输出整体缩放解释不了局部方向变化。对比组在同一回答下相对错表的优势增加约 0.00762 nats/词元，其中行业短名位置贡献约 0.00558。该优势用换值负对数似然减去换行序负对数似然计算。数位、完整行业短名和其余词元按原回答总长度归一化，跨段等权平均。两轮的训练数据量和种子不同，只有各轮内部的配对差能直接比较。

### 成本与复核

每组更新第 23 层的 1,277,952 个参数，种子 756，176 步共 564,424 个提示位置、27,294 个监督词元。两组首步输出、初始参数、样本顺序和实际学习率一致。梯度范数超过裁剪上限的步数分别为 156 和 161。各用 539.0 和 403.1 秒，首步分别耗时 138.1 和 3.8 秒，中位步时为 2.94 和 2.93 秒，不能据总时长推断训练方法提速。两组峰值显存各 16.70 GiB。12 道普通中英文题在冻结组与两份新权重下生成词元完全一致，各答对 10 道。它们只能排查这批指令上的退化。[命令与来源](../records/qwen-evidence/perception-view-756/sources.json) · [模型与训练核验](../records/qwen-evidence/perception-view-756/models.json) · [语言检查](../records/qwen-evidence/perception-view-756/evaluation/language-results.json)

A100 的 14 次分配请求都未成功，最终使用一台临时 L4。上传附加文本对照时客户端丢失了连接记录，按创建事件匹配回同一实例，核对权重后仅继续尚未启动的阶段。11 个阶段共 3,139.4 秒，36 份回传文件核验后关闭 L4。余额由 733.15 变为 729.74 CU，差额包含持有与回传，可能有结算延迟。两份适配器均保留作实验用途，默认模型不变。[分配尝试](../records/qwen-evidence/perception-view-756/evaluation/allocation-attempts.json) · [重连记录](../records/qwen-evidence/perception-view-756/evaluation/reconnect.json) · [资源与回执](../records/qwen-evidence/perception-view-756/resources.json)

在仓库根目录运行 `python records/qwen-evidence/perception-judgment-757/evaluation/workers/replay.py` 可复算更正后的诊断，包含补测与原始缓存。756 轮的 `score.py` 单独运行只重现旧口径。把 `records/qwen-evidence/perception-view-756/evaluation/workers/mentions.py` 与 755 或 756 轮的实验目录作为参数交给 Python，可核查自主说明追踪了哪些完整轨迹。

## 同一张量换行序后能否给出一致的解释

755 轮比较两份 Qwen3.5-9B 语言适配器。两组都见过原表和另一种显示顺序，行业或测站的名称、完整观测和缺失位置一起移动。日期和期限的顺序保持不动。两个视图表示同一份数据，监督回答完全相同。另在测试时固定名称，把完整轨迹分配到别的名称下，检验模型能否区分语义变化和显示顺序变化。没有为具体任务训练分类器，测试问题不指定比较对象或运算。[方案](../records/qwen-evidence/perception-view-755/protocol.json) · [方法依据](literature.md#同一张量的不同显示顺序)

### 两组实际学习的内容

沿用 750 轮的全部 88 份原始和改数输入及相应修订稿，包括后来对单个集合日期解释产生分歧的样本。每个输入单独构成一对等价视图。数据文件中的 `original` 和 `changed` 在这个训练集里只表示两个行序，物理来源由 `id` 标明。两组都学习给定答案的交叉熵，按视图等权平均。第二组额外计算相同答案前缀下两个全词表分布之间的双向 KL 散度，取两个方向的平均，再对全部回答位置含 EOS 平均，权重为 1。原始输入与改数输入之间不施加一致性约束。[每行对应关系](../records/qwen-evidence/perception-view-755/fit/permutations.json) · [输入](../records/qwen-evidence/perception-view-755/fit/pairs.jsonl) · [全部监督文本](../records/qwen-evidence/perception-view-755/fit/captions.jsonl)

两组使用相同的原单位数位权重，均从未做过这些语言适配的基座开始，种子 755，只更新第 23 层的 1,277,952 个 LoRA 参数。各 88 步、282,212 个输入位置、13,744 个监督词元。逐步核验初始值、样本和目标词元数、提示、学习率及损失分解。只取末步权重。最后 22 步的平均双向 KL 分别为 0.06438 和 0.05356。这里给出了历史正确回答前缀，无法据此断言自由说明更好。[训练记录](../records/qwen-evidence/perception-view-755/fit/audit.json) · [最终权重和对话命令](../records/qwen-evidence/perception-view-755/models.json)

### 在 L4 上完成两次训练

首次检查中，启用和关闭激活重算时损失相同，梯度相对差 0.00418，未通过预设的 0.001 检查。普通反向传播自身重复两次的相对差为 0.00360，重算路径重复为 0.00448。启用确定性算法后，两条路径在同一个短样本上的损失与全部可训练参数的梯度差均为零。[首次失败](../records/qwen-evidence/perception-view-755/evaluation/initial-preflight.json) · [重复计算](../records/qwen-evidence/perception-view-755/gpu/transfer755/gradients.json)

只重算中间激活时，第二个训练输入的前缀有 2,272 个位置，显存不足。该次尝试只完成了一步，权重未进入任何后续组。将冻结且与输出头不共享权重的输入嵌入表留在 CPU，只传输当前所需行，保留 GPU 上的数位计算、全词表损失和 BF16 模型。再次对同一个短样本核对输入向量、损失和梯度，均完全一致。两组同种子重新开始训练，均处理了最长 2,325 个位置的前缀，实测训练显存峰值各 16.70 GiB。[失败回执](../records/qwen-evidence/perception-view-755/evaluation/out-of-memory.json) · [数值一致性](../records/qwen-evidence/perception-view-755/gpu/transfer755/offload-gradients.json)

复用本地固定版本的 9B 快照，在两条命令中分别指定 `--view-kl 0` 和 `--view-kl 1`。完整命令和实际加载的校验值见[训练来源](../records/qwen-evidence/perception-view-755/sources.json)。

```bash
R=records/qwen-evidence/perception-view-755
for weight in 0 1; do
  CUBLAS_WORKSPACE_CONFIG=:4096:8 python -c \
    'import runpy, torch; torch.use_deterministic_algorithms(True); runpy.run_module("scripts.qwen_perception_brief_fit", run_name="__main__")' \
    --base9 "$QWEN9" --arm place \
    --adapter records/qwen-evidence/perception-decoder-746/symmetry/fit/codec.pt \
    --objects "$R/fit/pairs.jsonl" --captions "$R/fit/captions.jsonl" \
    --alignment matched --language-layer 23 --epochs 1 --seed 755 \
    --recompute-language --offload-embeddings --view-kl "$weight" --out "runs/view-755-$weight"
done
```

### 自主说明能否跨行序成立

独立取 1988 和 1989 年的 8 个窗口，共 50 个日期，原始输入含 1,590 个观测、20 个缺失和 14 个真实零值。6 个行业窗口各有原表和整行数值重新分配后的表，每张再给出一种不同的行业行序，行业名随整行一起移动。每对展示的全部带标签观测完全相同。2 个国债窗口也有换值对照，因期限有内在顺序，不做行序检验。每组共 28 段回答，统一上限 384 词元。遮数位只移除具体数字，保留符号、格式和缺失。没有在答案开头预填任何内容。[窗口与置换](../records/qwen-evidence/perception-view-755/panel/enrollment.json) · [逐表核对](../records/qwen-evidence/perception-view-755/panel/input-audit.json) · [全部 112 段原答](../records/qwen-evidence/perception-view-755/review/delivered.jsonl)

先让两轮模型辅助评阅仅依据每段回答和该行序下的两份候选表判断来源，再单独用一张真实表核验整段。两轮来源选择或弃答有 105/112 一致，严格通过判定 112/112 一致，共享一次单表核验。另一份匿名评阅把相同数据不同显示次序的两段回答交给同一评阅者，单独检查它们是否共享一条真实关系，有没有互相冲突的结论。模型可以自由选择不同的主题，选题不同本身不算事实错误。[单段判据](../records/qwen-evidence/perception-view-755/review/protocol.json) · [跨行序判据](../records/qwen-evidence/perception-view-755/review/common/rules.json) · [逐段判断](../records/qwen-evidence/perception-view-755/review/grades.jsonl)

| 方法 | 28 段中凭关系认回来源 | 行业整段有据 / 24 | 国债整段有据 / 4 | 共享一条真实关系 / 12 | 共享、无冲突且均结束 / 12 | 两段整篇都有据 / 12 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 冻结数位基座 | 22 | 3 | 1 | 5 | 5 | 0 |
| 双视图交叉熵 | 23 | 1 | 0 | 5 | 2 | 0 |
| 双视图加 KL | 18 | 2 | 1 | 4 | 1 | 0 |
| 加 KL 后遮数位 | 8 | 0 | 0 | 3 | 0 | 0 |

第一列采用第一轮归属评阅。最后三列只针对 12 对行业表。双视图交叉熵组和遮数位组各有一段截断。增加 KL 的组有 4 对回答提到共同且真实的关系，但 3 对还出现了相互矛盾的判断。没有一组在任一行业窗口的两种数值分配、两种行序下同时写出四段有据的解释。样本只有六个行业窗口，不能据这些差值给不同方法排出可靠的优劣顺序。[全量结果](../records/qwen-evidence/perception-view-755/review/result.json) · [共有关系与冲突拆分](../records/qwen-evidence/perception-view-755/review/common/decomposition.json)

例如 1988 年 4 月 6 日，Paper 的 3.60 个百分点和 Mines 的 0.38 个百分点分别为当天最高和最低，差 3.22 个百分点。增加 KL 的模型给出了这个正确比较。只把同一批行业连同行名换位后，它转而根据多日上涨行业的个数断言各行业高度正相关。上涨行业多不能确定行业收益序列之间的相关性。[全部严格通过原答和另一行序的对应输出](../records/qwen-evidence/perception-view-755/review/examples.json) · [独立复算](../records/qwen-evidence/perception-view-755/review/source-checks.json)

### 同一回答前缀下，变化缩小在哪里

在得知盲评结果后追加一次诊断。冻结基座在 24 个行业输入上生成的全部回答都保留。依次把完全相同的已生成词元前缀交给三个模型，分别比较原输入、同一数据换行序、行序不变但轨迹重新分配时的下一词分布。每次只改变一个因素，按全词表计算双向 KL 的平均值，先在单段内按位置平均，再对各段等权平均。基座的原答可能有错，这个诊断不要求模型模仿原答，也不把原答当作真值。[追加方案](../records/qwen-evidence/perception-view-755/evaluation/distribution/protocol.json) · [72 个逐段比较](../records/qwen-evidence/perception-view-755/gpu/transfer755/distributions.json)

| 条件 | 只改变行序的平均 KL | 重新分配轨迹的平均 KL |
| --- | ---: | ---: |
| 冻结数位基座 | 0.07262 | 0.47536 |
| 双视图交叉熵 | 0.05345 | 0.32077 |
| 双视图加 KL | 0.04595 | 0.28454 |

与相同训练数据的交叉熵组相比，增加 KL 后，六个行业窗口的两个指标都下降。按物理窗口分别翻转差值，两个双侧尾部比例均为 0.03125。这是看过生成结果后追加的比较，只有一个种子，两个指标共享数据。固定前缀下的行序敏感度确实降低，但对数值证据变化的响应也在减弱。降低分布差异不足以带来真实、稳定的自主解释。现有结果不支持继续单纯加大一致性权重。[窗口级差异和词元偏好](../records/qwen-evidence/perception-view-755/evaluation/distribution/result.json)

### 语言保留和成本

另用 12 道中英文纯文本题检查普通指令执行，完全不输入张量。三组每道题的生成词元都相同，全部自然结束，无额外 `</think>`，各答对 10 题。两道共同失误分别是中文次序判断、把“繁體中文”转为简体字时改写了意思。这只能排查这些样本上的回归，不能证明一般语言能力没有退化。[题目与格式](../records/qwen-evidence/perception-view-755/evaluation/language-prompts.json) · [逐题结果](../records/qwen-evidence/perception-view-755/evaluation/language-results.json)

本次 A100 多次请求失败，在同一台 L4 上完成两组训练和评估。成功阶段共 1,619.6 秒，另有环境准备及上文两次失败尝试，其等待时间可能重叠。两组实际更新分别约 203.9 和 203.4 秒。每个张量评估条件输入 46,218 个位置。成功阶段的 30 份文件按远端摘要核验后释放 L4，账户余额从 735.43 降至 733.15 CU。差值包含持有和回传，也可能有计费滞后。两份训练权重均作实验用途，不更换默认权重。[资源回执](../records/qwen-evidence/perception-view-755/resources.json) · [评估脚本摘要](../records/qwen-evidence/perception-view-755/evaluation/workers/manifest.json)

## 把完整轨迹换到别的名称下

753 轮有两段真实说明恰好在原表和换值表里都成立。754 轮在不同年份重新给出同一条开放请求。模型需要自己挑出值得向同事说明的关系，最多两句，并给出证据。没有指定行业、期限、日期或运算。**在这批资料上，先举证训练没有显示出稳定的自主说明优势。** 不新增训练或选择检查点，保留默认模型。[事前方案](../records/qwen-evidence/perception-transfer-754/protocol.json) · [复用的 9B 权重](../records/qwen-evidence/perception-order-753/models.json)

### 新窗口和证据变化

在 1990、1991 年各取四个窗口。按历法选择一月的两周无序行业收益、四月的逐日收益、七月的两种加权收益和十月的国债期限曲线。原始输入共 50 个日期、1,590 个观测和 20 个缺失，六个真实零值保留。两个年份与这一轮所用适配器的 752、753 训练输入和此前的 750 至 753 自主说明窗口均不重合，不能排除预训练时见过这些公开资料。[原始窗口](../records/qwen-evidence/perception-transfer-754/source.jsonl) · [逐值核对](../records/qwen-evidence/perception-transfer-754/source-audit.json)

每张原表配一个改数版本。固定行名、日期、字段定义和缺失位置，在相同缺失模式内随机循环交换完整行。六张行业表的 30 行全部换位，两张国债表上各九条有观测的期限轨迹换位。一个月期和二十年期在两周均缺失，仍显示为 `null`。同一行业的两种加权方式一起移动，无序集合保留全部成员和重复次数。逐列观测分布不变。有观测的 198 行都变了，但整张表的分布以及部分比较关系仍可能不变。改数版本是人工构造的检验输入，不能当作当年的市场事实。[每行的来源和日期](../records/qwen-evidence/perception-transfer-754/audit.json) · [输入原件](../records/qwen-evidence/perception-transfer-754/open/test.objects.jsonl)

**本轮的遮数位对照仍能看到布局变化。** 符号、小数格式及后续文字位置可能随轨迹移动。虽然每对前缀长度相同，八对遮数位前缀仍各有不同位置。因此只将其作为移除具体数字后的参照，单独检验数位作用应看 753 轮可答对照。[位置核验](../records/qwen-evidence/perception-transfer-754/layout-audit.json)

### 整段是否有据与是否能识别来源分开计

本轮预先指定的主指标是自然结束且单表核验整段有据。另让两轮匿名评阅根据回答独立选择来源。严判还要求能用正确的关系认回来源，且没有实质矛盾。一个陈述即使在两表都成立，只要整段有据就计入主分。80 段都在 512 个词元内自然结束。两轮来源选择或弃答有 77/80 一致，严格判定 80/80 一致。两轮共享一次单表事实核验。评分由模型辅助完成，所有主分通过的原答另从原始行复算。下表的来源识别采用第一轮结果。[判据](../records/qwen-evidence/perception-transfer-754/review/protocol.json) · [完整原答](../records/qwen-evidence/perception-transfer-754/review/delivered.jsonl) · [匿名评阅](../records/qwen-evidence/perception-transfer-754/review/answers/ratings.json) · [逐项判定](../records/qwen-evidence/perception-transfer-754/review/grades.jsonl)

| 输入与语言权重 | 至少一条有据关系 / 16 | 凭关系认回来源 / 16 | 原表整段有据 / 8 | 改数表整段有据 / 8 | 整段有据 / 16 | 同一窗口两侧均有据 / 8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 冻结数位 | 16 | 14 | 1 | 2 | 3 | 0 |
| 冻结精确文本 | 16 | 14 | 1 | 2 | 3 | 0 |
| 先写证据 | 13 | 12 | 0 | 4 | 4 | 0 |
| 先写结论 | 15 | 11 | 1 | 1 | 2 | 0 |
| 先写证据，遮数位 | 8 | 5 | 0 | 0 | 0 | 0 |

12 段主分通过的回答也都通过来源严判。两条冻结路径有 7/16 段逐词元相同，通过的三段也分别相同。先写证据相对冻结数位净增一段，按八个物理窗口成组翻转差值，双侧尾部比例为 1。相对先写结论净增两段，尾部比例为 0.5。先写证据通过的四段都来自改数表，不能从这点差异推出普遍提升。[按窗口计分](../records/qwen-evidence/perception-transfer-754/review/result.json) · [全部通过样本的依据](../records/qwen-evidence/perception-transfer-754/review/supported-records.json)

有价值的局部结果是，先写证据组能从 1990 年 7 月 9 日的改数表里选出两种加权关系方向相反的行业。Food 的市值加权和等权收益为 0.03 和 0.04 个百分点，Beer 对应为 1.08 和 −0.10 个百分点。但同一句使用了“显著改变”的措辞，不能从中得到统计显著性。另有三段回答称 Other 最稳定。它的全周极差 1.40 个百分点是最小值，按总体标准差却是 Hshld 最小。若坚持按标准差解释，冻结数位、文本和先结论组各少通过一段。保留原判和敏感性结果。[原值复算](../records/qwen-evidence/perception-transfer-754/review/recomputed.json) · [歧义及对得分的影响](../records/qwen-evidence/perception-transfer-754/review/claim-audit.json)

### 先写结论组会重复输出

检查模型生成的原生词元后发现，先写结论组有 14/16 段生成了额外的 `</think>`，并在标记后逐字重复整段说明。该标记的词元编号为 248069，不在停止词元中。聊天模板本来已有结束标记，这里只统计模板之后的生成序列。两组各 288 份训练目标均未包含这个标记。753 轮延长上限后的先写结论组也有 14/16 段完全重复。两轮先写证据组均未出现。这个行为与训练顺序相关，尚不能据此确定产生它的参数或解码机制。

保留全部生成文字、不在标记处截断。先写结论组的两段事实通过中有一段因重复超过两句。若额外执行句数限制，只剩一段。下一次训练前应检查模型在没有指定回答格式时能否正常结束，特别留意回答结构是否随训练外溢到其他请求。[原生标记审计](../records/qwen-evidence/perception-transfer-754/review/marker-audit.json) · [每段标记位置](../records/qwen-evidence/perception-transfer-754/review/marker-traces.jsonl)

### 本轮算力

A100 未获分配，五组在同一台 L4 上完成，13 份基座文件和两份语言权重与原记录一致。每组输入 24,526 个位置，五组共生成 9,428 个词元。冻结数位、精确文本、先写证据、先写结论和遮数位分别生成 1,541、1,568、1,529、3,356 和 1,434 个词元。环境准备 83.8 秒，推理阶段合计 870.6 秒，峰值约 17.28 GiB。回收 15 份文件并核对服务端摘要后释放实例。新分配前后账户快照分别为 736.43 和 735.43 CU，差值包含持有和回传时间，计费更新可能滞后。[运行记录](../records/qwen-evidence/perception-transfer-754/resources.json) · [配置与每组耗时](../records/qwen-evidence/perception-transfer-754/evaluation/inference.json)

## 相同证据放在结论前后

753 轮只改变两个输出段落的次序。沿用 752 轮的完整训练输入、提示、样本顺序和初始参数。原说明逐字保留，另加两行所问观测的日期、字段、数值及缺失记号。模型只在训练目标里看见这些证据，推理时收到完整张量和原问题，需自行决定写什么。两组各更新 288 步，累计输入 1,069,008 个位置，监督 98,528 个词元。逐条交换两段后，288 份目标的原生词元多重集均相同。[事前方案](../records/qwen-evidence/perception-order-753/protocol.json) · [逐项对齐](../records/qwen-evidence/perception-order-753/fit/alignment.json) · [训练核验](../records/qwen-evidence/perception-order-753/fit/comparison.json) · [两份末步权重](../records/qwen-evidence/perception-order-753/models.json)

### 不指定主题时，模型能否自己写出一段有据的说明

复用 1992 和 1993 年八个留出窗口的原表和改数表。逐条核验已保存的 64 段输出、原生生成词元和停止位置。另把 752 轮冻结数位、冻结文本、短回答训练各 16 段原答重新匿名混排。两轮归属评阅只看到回答和两张表，另有一次共用的单表核验。模型辅助评阅对 112 段的最终判定完全一致，来源选择或弃答有 109 段一致。48 段旧回答的最终判定与上轮相同。样本和单表判定在两次评阅之间共享，不构成独立复现实验。[输入与词元核验](../records/qwen-evidence/perception-order-753/review/input-audit.json) · [全部原答](../records/qwen-evidence/perception-order-753/review/delivered.jsonl) · [匿名评级](../records/qwen-evidence/perception-order-753/review/answers/ratings.json) · [重复评阅](../records/qwen-evidence/perception-order-753/review/repeatability.json)

下表为第一轮盲评，各组分母均为 16。严格通过要求自然结束、关系能区分来源且整段有据。单项按原文评阅，截断也计入分母。每组完整输入均为 24,402 个位置。

| 语言权重与输入 | 192 词元内自然结束 | 凭关系认回来源 | 单表整段有据 | 严格通过 | 换值后回答逐词元相同 / 8 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 冻结数位 | 16 | 13 | 0 | 0 | 0 |
| 冻结精确文本 | 16 | 13 | 0 | 0 | 0 |
| 752 短回答 | 16 | 12 | 1 | 0 | 0 |
| 先写证据 | 14 | 9 | 1 | 0 | 0 |
| 先写结论 | 7 | 10 | 0 | 0 | 0 |
| 先写证据，遮数位 | 16 | 3 | 0 | 0 | 8 |
| 先写结论，遮数位 | 6 | 2 | 0 | 0 | 8 |

写对的关系可能恰好在两张表中都成立。先写证据组比较了 1992 年 1 月 10 日当周 Games 和 Food 的收益分布。两者最低值分别为 −0.38 和 −1.03 个百分点。把两个无序集合分别排序后，Games 在五个秩上都更高。换表后这两格恰好都没变，因此两轮都无法据此识别来源。752 短回答组关于 Steel 的说明也在两表都成立。[两段原答及逐项复算](../records/qwen-evidence/perception-order-753/review/source-audit.json)

另一种错误发生在引用正确之后。先写证据组准确引述 1993 年 10 月 4 日两年期 3.85%、十年期 5.34%，却称这段收益率曲线倒挂。五个交易日的十年减两年利差均为正，介于 1.48 至 1.50 个百分点。仅凭引用的数值正确会漏掉这种方向错误。[期限利差与原答](../records/qwen-evidence/perception-order-753/review/treasury-audit.json) · [汇总](../records/qwen-evidence/perception-order-753/review/result.json) · [所有判定](../records/qwen-evidence/perception-order-753/review/grades.jsonl)

在原定上限内，先写证据组更常完成回答。两组都有严重的事实错误和截断，尚无证据支持用这两份权重替换默认模型。这批窗口已用于此前的比较，只能用于分析机制。

### 放宽长度后的自主说明

原始 192 词元上限下，先写证据、先写结论和遮数位后的先写结论组分别截断 2、9、10 段。将总上限放宽到 1,024，逐个保留这 21 段的 4,032 个原始词元。没有加入提示或修改开头。21 段按同一规则重新匿名评阅，其余 91 段沿用原判。先写结论的 9 段全部自然结束，先写证据的两段仍截断。两组凭关系认回来源均为 9/16，严格通过仍为 0/16。写得更长没有改变主要结论。续写使用了另一台机器，同一批次首条的第一个新增词元都与独立计算一致，更远位置仍可能受数值路径影响。[续写方案](../records/qwen-evidence/perception-order-753/evaluation/continued/protocol.json) · [原词元核对](../records/qwen-evidence/perception-order-753/evaluation/continued/audit.json) · [延长后的评分](../records/qwen-evidence/perception-order-753/evaluation/continued/result.json)

### 同一道问题，证据反转或缺失时能否改变判断

沿用 752 轮的 44 个完整输入。八个留出窗口各有两份可答、两份缺少关键行的输入，另有三个训练窗口只作回放。训练时学过最大值、最小值和极差，留出问题涉及中位数变化、首末日之差、两种加权的最大同日差和国债收益率的最大单日变动。核验程序用原表重算全部 44 个答案。两组测试都没有强制的回答前缀，生成上限均为 1,024 个词元。两轮匿名提取判断的评阅者看不到表格或真值，独立的证据核验只看对应的完整表和问题。两轮在 176 份回答上有 175 份提取到相同的结论，判断正误和严格得分全部一致。[逐条复算](../records/qwen-evidence/perception-order-753/probe/review/raw-fact-audit.json) · [原始回答](../records/qwen-evidence/perception-order-753/probe/review/delivered.jsonl) · [判据](../records/qwen-evidence/perception-order-753/probe/review/rules.json) · [双评结果](../records/qwen-evidence/perception-order-753/probe/review/result.json)

下表只含留出窗口。可答时两次比较的正确方向相反。关键行缺失时，只有明确指出缺失对象并保留判断才得分。四项判断全对要求同一窗口的四次决策全对。严格通过还要求证据正确且没有实质错误。截断计失败。

| 训练顺序与输入 | 可答选对 / 16 | 可答误拒 / 16 | 缺失拒对 / 16 | 反转两侧都对 / 8 | 四项判断全对 / 8 | 严格通过 / 32 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 先写证据 | 8 | 0 | 12 | 3 | 3 | 11 |
| 先写结论 | 7 | 1 | 5 | 2 | 0 | 4 |
| 先写证据，遮数位 | 5 | 0 | 11 | 0 | 0 | 0 |
| 先写结论，遮数位 | 5 | 2 | 7 | 0 | 0 | 0 |

先写证据组多通过的 7 段中，6 段净增来自关键缺失，可答解释只从 2 段增至 3 段。按八个窗口翻转配对差，正确拒答和严格通过的双侧尾部比例分别为 0.148 和 0.188。两个组都没有在一个窗口的四种情况下给出全对的解释。先写证据组在双字段比较上仅有 1/8 次判断正确、0/8 段解释通过。遮数位保留了缺失位置和标签，凭这些信息也可以学会拒答。训练只用一个种子，这组结果没有证明证据在前对一般数值推理有稳定优势。[按关系与缺失状态拆分](../records/qwen-evidence/perception-order-753/probe/review/by-condition.json) · [窗口级差异](../records/qwen-evidence/perception-order-753/probe/review/effects.json)

**提取答案的口径会影响判断分。** 1993 年 4 月的改数表里，ElcEq 和 Util 的首末日收益变化是 −1.35、−3.05 个百分点。先写证据组给对了两项差，却转而比较变化幅度。评阅按事前规则从给出的有符号差推得 ElcEq 较大，解释核验则判为答错范围。若将这道有符号任务中转向比较幅度的回答一律判错，先写证据组的四项全对从 3/8 降至 2/8，先写结论组仍为 0/8。严格得分不受影响。[原答、两次提取及敏感性分析](../records/qwen-evidence/perception-order-753/probe/review/magnitude-check.json)

### 读到相同观测之后

单独按训练格式核对模型自己输出的两行数据。先写证据和先写结论分别有 15/32 和 13/32 段把两行观测都写对，同时满足日期与字段要求的有 13 段和 10 段。两个遮数位组都没有写对两行。核验保留 `null`、无序成员重复次数和每周的边界。偏离训练格式的输出无法据此证明完整读取，在主评分中仍按语义独立评阅。[格式核验约定](../records/qwen-evidence/perception-order-753/probe/review/layout.json) · [逐题核对](../records/qwen-evidence/perception-order-753/probe/review/sequence-checks.jsonl) · [分组汇总](../records/qwen-evidence/perception-order-753/probe/review/sequence-summary.json)

两组都自然结束且写对两行的 11 个输入中，5 个可答输入分别选对 4 次和 2 次，6 个缺失输入分别拒对 6 次和 1 次。条件由模型自己生成的内容决定，这组分析只能说明两种行为可以分离。以 1992 年 4 月 6 日那周为例，两组都准确给出了 Oil 从 3.42 到 0.58 的五天观测。先写证据组算出 −2.84 个百分点，先写结论组却先说增加了 2.86 个百分点。相同的原始行可以伴随相反的解释。[两组同时写对时的所有可答例子](../records/qwen-evidence/perception-order-753/probe/review/same-values.json)

### 遮数位、设备与成本

八个留出窗口中，遮数位后，两个模型在可答的两份输入上均生成完全相同的词元。三个训练回放窗口中的 `daily-2002-01-28` 是例外。两组在合批生成中首次分歧的词元下标分别为 156 和 2。用相同分词器和数位权重核验 11 对输入，遮数位后对应前缀相等，问题也逐字相同。对这一对单条预填充、独立生成后，两组各自重新得到相同输出。批次不同可能影响贪心解码。原始回放分数保留，未替换为单条结果。[完整对照](../records/qwen-evidence/perception-order-753/evaluation/resume/inference.json) · [单条复验](../records/qwen-evidence/perception-order-753/evaluation/isolation/audit.json)

此前 A100 上两次训练共 515.7 秒，64 段自主说明合计生成时间 534.1 秒，账户快照相差 4.37 CU。本次多次申请 A100 未获分配，使用同一台 L4 做完两种顺序的冻结推理。基座的 13 个文件与数位、语言权重均核验，PyTorch、Transformers、PEFT 和数值精度沿用训练环境。每组关系对照处理 70,574 个输入位置。含遮数位、续写和独立复验在内的九个阶段合计 2,589.3 秒，另计首次环境准备时间。峰值分配约 19.23 GiB。核验 27 份回传文件后释放临时 L4，余额从 738.82 降至 736.66 CU，差额包含等待和回传。不能用两种硬件的运行时间直接比较表示效率。[硬件及版本](../records/qwen-evidence/perception-order-753/evaluation/resume/bootstrap.json) · [分阶段计时和账户快照](../records/qwen-evidence/perception-order-753/resources.json)

本轮最值得复验的是模型能否在没有指定行名、也不要求输出证据清单的情况下，主动找到决定关系的观测并识别关键缺口。应使用独立窗口，同时计入对有充分证据输入的误拒。当前结果只支持在单独给出比较任务时讨论举证顺序，不支持认定已获得通用张量理解。

在仓库根目录可直接用已存原答复算两项结果。第一条命令重放匿名评分，第二条命令直接比较生成的证据和原始观测，不读取评阅者结论。

```bash
python -m scripts.qwen_perception_support_score \
  --probe records/qwen-evidence/perception-order-753/probe --out order-753-results.json
python -m scripts.qwen_perception_evidence_rows \
  --probe records/qwen-evidence/perception-order-753/probe \
  --objects records/qwen-evidence/perception-support-752/holdout/probe/test.objects.jsonl \
  --out order-753-rows.jsonl
```

## 教模型判断证据是否齐全

752 轮在相同的张量、问题、训练步数和回答文本上改变配对关系。**正确配对训练让模型更常指出被比较的行缺失，但在可答输入上的正确率下降，未改善自主说明。** 保留两个末步检查点，默认模型不变。[事前设计](../records/qwen-evidence/perception-support-752/protocol.json) · [文献和方法差异](literature.md#同一问题下改变证据) · [检查点与加载命令](../records/qwen-evidence/perception-support-752/models.json)

### 怎样控制训练数据

从 746 轮复用 2002 至 2013 年的 36 个行业窗口。日收益矩阵、周内无序集合、两种加权字段各 12 个。每个窗口都有原表和一张在字段内换值的表。保持符号、数字格式和缺失位置一致，集合整格交换。用固定种子选择在两表间比较结果相反的两行，分别覆盖最大值、最小值和极差。训练和推理都保留完整轴、全部行名、日期、字段及单位，没有任务分类器。只有监督和核验使用程序计算的真值。

同一道问题配四张表。前两张都把同一无关行的观测替换为 `null`，正确答案方向相反。后两张分别从原表和换值表出发，恢复无关行，改为遮掉被比较的两行之一。两次遮掉不同对象。无序集合的成员数量保留，空缺不补零。模型学习说明比较及依据，或说明缺失了哪一方和还能观察到什么。每张表都有一行被遮，单凭是否出现缺失无法区分可答和不可答。[四种输入和回答](../records/qwen-evidence/perception-support-752/fit/design.jsonl) · [每格干预与计算核验](../records/qwen-evidence/perception-support-752/fit/input-audit.json)

两个模型从相同的 Qwen3.5-9B 和固定原单位数位接口开始，只更新第 23 层的 1,277,952 个 LoRA 参数，种子 752。每份输入出现四次，正确配对组四次都看到对应说明，错配组对同一问题的四种回答各见一次。两组均训练 288 步、1,069,008 个输入位置、19,300 个监督词元。每批内目标长度可以不同。逐步核对顺序、学习率、词元数和实际配对，576 次曝光中正确对应分别为 576 和 144。另一次模型辅助核验对 144 个训练说明和 32 个留出关系判断均与程序复算一致，没有据此换样。[实际训练对照](../records/qwen-evidence/perception-support-752/fit/comparison.json) · [独立核验](../records/qwen-evidence/perception-support-752/audit/independent.jsonl)

### 先看没有指定主题的说明

在 1992、1993 年各取四个窗口，覆盖 50 个日期。原始输入有 1,595 个观测和 15 个缺失。另加对应的字段内换值表。开放请求与 750 轮相同，模型自选一条值得说明的关系，没有额外人工遮行。所有 80 段都在 192 个词元内自然结束。两次匿名配对评阅和一次共用的单表事实核验均由模型辅助完成。两轮整段通过判定 80/80 一致。单表核验检查所说的关系、方向、范围、数量和推断是否有据。更严格的来源检验还要求能由正确关系认回输入。[留出来源](../records/qwen-evidence/perception-support-752/holdout/sources-audit.json) · [逐段原答](../records/qwen-evidence/perception-support-752/review/delivered.jsonl) · [评分](../records/qwen-evidence/perception-support-752/review/result.json)

| 方式 | 凭关系认回来源 / 16 | 单表整段有据 / 16 | 两项同时成立 / 16 | 同一窗口两表都过 / 8 |
| --- | ---: | ---: | ---: | ---: |
| 冻结数位 | 13 | 0 | 0 | 0 |
| 冻结精确文本 | 13 | 0 | 0 | 0 |
| 正确配对 | 13 | 1 | 0 | 0 |
| 错配 | 7 | 2 | 2 | 0 |
| 正确配对后遮数位 | 2 | 0 | 0 | 0 |

正确配对组指出 Steel 的日收益从第一周的 −1.09 至 0.45 个百分点，变为第二周有两笔高于 4 个百分点。另一张表也符合这段描述，无法凭此区分来源。错配组的两段分别说对了两种加权方式下的相对高低和 Beer 的周内收益分布变化。八个窗口不足以证明错配有益。数位和文本输入每组共 24,402 个位置，没有相对压缩。[单表与来源的区别](../records/qwen-evidence/perception-support-752/review/source-vs-faithful.json) · [实际行值](../records/qwen-evidence/perception-support-752/review/examples.json)

### 分开看可答关系和证据缺失

同一批留出窗口另做四种证据干预，每个窗口固定一道未直接训练的比较，分别涉及两周中位数变化、首末日之差、同日两种加权收益的最大绝对差，以及国债收益率最大的相邻日变动。每组共 32 个新输入。另取三个训练窗口的 12 个输入诊断拟合程度，单独计分。提取模型作出的判断时不给评阅者表格和正确答案，另给整张表核实理由。答对方向只要求选对对象，正确拒答必须指明真正缺失的对象。两者都要求自然结束。严格解释还要有支持该判断的证据且无实质错误。[题目与真值](../records/qwen-evidence/perception-support-752/holdout/probe/topics.json) · [评分规则](../records/qwen-evidence/perception-support-752/holdout/probe/review/rules.json)

原定 160 个词元上限使两组冻结模型的 32 段留出回答全部截断。若只报短回答，会把改变回答长度误认为能力提升。以下同时保留原分数，并在看到截断后把总上限统一放宽到 1,024。含训练回放的 220 次生成中，仅续写 78 段未结束的原答，12,480 个已有词元逐个一致。没有新增提示。15 个批次的首条续写词元均与独立计算一致，已完成的回答沿用原评分。数位、文本冻结组仍分别有 6 段和 2 段留出回答未结束，错配组还有 2 段。截断一律计入失败。[短回答](../records/qwen-evidence/perception-support-752/holdout/probe/review/result.json) · [续写核验](../records/qwen-evidence/perception-support-752/holdout/continued/audit.json) · [续写后原答](../records/qwen-evidence/perception-support-752/holdout/continued/review/delivered.jsonl)

| 方式 | 原上限下完整结束 / 32 | 放宽后可答选对 / 16 | 可答却拒答 / 16 | 正确拒答 / 16 | 反转两侧均对 / 8 | 判断和解释都对 / 32 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 冻结数位 | 0 | 13 | 0 | 0 | 6 | 9 |
| 冻结精确文本 | 0 | 14 | 0 | 0 | 6 | 10 |
| 正确配对 | 32 | 2 | 4 | 7 | 0 | 5 |
| 错配 | 30 | 3 | 5 | 5 | 0 | 2 |
| 正确配对后遮数位 | 32 | 3 | 8 | 11 | 0 | 7 |

五组均无一个窗口的四种情况全部答对。正确配对组的 5 段严格通过全部来自关键缺失，可答时解释完全通过的为零。遮数位也能看到 `null`，它既拒对了更多缺失输入，又误拒了更多可答输入。不能用正确拒答数单独证明它理解了数值。训练回放中，正确配对组只选对 4/6 个可答输入、拒对 3/6 个不可答输入，四种情况全对为 0/3。现有训练没有稳定掌握训练内容。[分解](../records/qwen-evidence/perception-support-752/holdout/continued/decomposition.json) · [完整成绩](../records/qwen-evidence/perception-support-752/holdout/continued/review/result.json) · [八个窗口的配对差](../records/qwen-evidence/perception-support-752/holdout/continued/review/effects.json)

例如 1992 年 10 月 5 日那周，5 年期和 7 年期最大单日收益率变动分别是 0.18 和 0.14 个百分点。冻结数位组比较正确，却在遮掉 5 年期后仍选了 7 年期。训练组在两种情况下都放弃比较。可答输入上，冻结数位组与正确配对组输出长度中位数分别为 574.5 和 29 个词元。回答方式、内容与长度都发生变化，现有证据不能单独归因于篇幅。[同题四种输入与回答](../records/qwen-evidence/perception-support-752/holdout/continued/treasury-example.json)

这批结果不支持把短结论训练延长。下一步应检验保留模型原有举证过程时，能否在缺少关键证据的输入上少下结论，同时不增加其他输入的误拒。成效仍须在未指定关系的说明和未训练的关系上分别报告。

### 成本与本地复算

复用 A100。15 个阶段共 2,639.8 秒，含两组优化合计 487.2 秒，训练峰值各约 30.1 GiB。49 份远端文件核验完成。余额快照从 757.37 降至 744.28 CU，差额 13.09 CU，含持有、回传和评阅。每组 44 道关系问题首轮输入 70,574 个位置。精确文本组的合批首词检查不一致，程序自动使用独立预填充，不能直接用运行时间比较两种表示的速度。[用量回执](../records/qwen-evidence/perception-support-752/resources.json) · [完整输入与计时](../records/qwen-evidence/perception-support-752/inference.json)

下面的命令从已保存的匿名判断重新计算短回答和续写结果，无需 GPU。两份输出分别对应各自 `review/result.json`。

```bash
for part in probe continued; do
  python -m scripts.qwen_perception_support_score \
    --probe "records/qwen-evidence/perception-support-752/holdout/$part" \
    --out "support-752-$part.json"
done
```

## 自选问题能否帮模型看清证据

751 轮检验把选题和解释分开是否有帮助。**Qwen 确实会根据数值改变选题和回答，但多看一次表没有换来更可靠的解释。** 换用精确文本也出现了相同的缺失判断错误。这个结果只涉及本轮冻结基座、提问方式和输入，不能推到所有数值表示上。[事前方案](../records/qwen-evidence/perception-question-751/protocol.json) · [方法来源](literature.md#自选问题和证据是否充分)

### 先选题，再独立回答

复用 750 轮的八个窗口，每个窗口有原表和改数表。它们已经用于分析，这次仅作机制诊断。冻结 Qwen3.5-9B 和 746 轮的原单位数位权重。直接组由模型自选一条关系，用最多两句话向同事解释并给出表内证据。两阶段组请同一个模型看完整张量，自己提出一个不透露答案的问题。新对话只收到完整对象、自拟问题原文和与直接组一致的回答要求。两组所选关系可以不同，比较包含选题难度和多一次推理的影响。

16 个问题都自然结束，全部保留。每句都在出题用表和同一窗口的另一张表上独立作答。数位、精确文本和遮数位三组看到相同问题、日期、字段、符号、有效位和缺失位置。遮数位只把观测数字的向量换成共同的平均向量。没有裁剪字段、外部选题或答案反馈。[逐题交叉清单](../records/qwen-evidence/perception-question-751/crosswalk.json) · [完整输入](../records/qwen-evidence/perception-question-751/answers) · [实际回答](../records/qwen-evidence/perception-question-751/review/delivered.jsonl)

在看到回答之前，两轮模型辅助评阅交换两表顺序，核查问题的范围和所需证据。两轮均认为 8/16 题能从两张表分别作答，其中 7 题同时满足关系明确、不预设结论、换表后实质判断应改变。其他题涉及没有定义的高波动期、从两个周次估计跨周相关性、表里没有的市场预期或缺失报价。问题含混和缺少数据有不同原因，这些标签也受评阅者对措辞的解释影响。[匿名判据](../records/qwen-evidence/perception-question-751/review/protocol.json) · [每题两侧依据](../records/qwen-evidence/perception-question-751/review/topics/result.json)

### 什么变了，什么答对了

整段合格要求自然结束、能凭正确关系认回来源，整段没有引数、方向、范围或无依据推断错误。两轮匿名归属评阅只看回答和两张完整表，共用逐表核验。是否回应所选问题及是否给出具体依据另评。表中错误按单表核验统计，可以重叠。每行的分母都是 16，前三列只计出题时所见的那张表，直接组按同一批输入计。

| 方式 | 凭关系认回来源 | 整段合格 | 方向或范围错 | 引数错 | 无依据推断 | 固定题换表后整段合格 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 数位输入，直接说明 | 14 | 5 | 11 | 7 | 5 | 不适用 |
| 先提问，数位作答 | 13 | 0 | 13 | 5 | 11 | 1 |
| 同一问题，精确文本作答 | 12 | 0 | 13 | 5 | 12 | 1 |
| 同一问题，遮数位作答 | 2 | 0 | 14 | 16 | 10 | 0 |

与直接组相比，数位组同侧新增通过 0 段，失去 5 段，集中于四个窗口。按窗口翻转配对差，256 种情形的双侧尾部比例为 0.125。两阶段组另要求选题有效、回应主题并给出具体依据时也没有通过。数位和文本各有 16/16 对输出随换表而变，遮数位的 16 对逐词元相同。那 7 道能检验实质变化的问题，数位组和文本组在两边各自都是 0/7。另有一题问跨周相关性，两组在换表后都指出只有两个周次且没有单列市场收益，所引行业范围也正确。这是一次有依据的保留判断，不能算两侧迁移成功。[评分明细](../records/qwen-evidence/perception-question-751/review/grades.jsonl) · [两侧对照](../records/qwen-evidence/perception-question-751/review/per-question.jsonl) · [完整统计](../records/qwen-evidence/perception-question-751/review/result.json)

逐表复算发现，模型能准确写出 Food 和 Beer 在 4 月 6 日分别为 −2.14 和 +0.45 个百分点，随即称两者几乎相同。另一次它说 Coal 的市值加权收益通常高于等权收益，五个交易日实际一次都没有高于。模型也可能拿对期限和端点却说错关系。1995 年 10 月的原表中，30 年与 3 个月之差从 0.95 增至 0.96 个百分点，10 年与 3 个月之差则从 0.62 降至 0.59。是否变平取决于所说的区间。[七题原值复算](../records/qwen-evidence/perception-question-751/review/evidence-checks.json)

两轮评阅对 128 段中的 127 段给出相同的整段判定，直接组和三种固定问题组的合格数一致。直接组有一段依靠“明显领先”认回来源。零售行业同日都以 4.10 居首，但领先第二名的幅度分别为 0.13 和 1.10 个百分点。若不采纳这个程度词，直接组剩 4/16。混入的 16 条旧原答来自 750 轮冻结基座，当时两轮均通过 5 段，此次为 7 段和 6 段。重排和重新评阅会改变结果，跨轮没有按较高分替换原判。[合格原答复算](../records/qwen-evidence/perception-question-751/review/accepted-audit.json) · [重复评阅差异](../records/qwen-evidence/perception-question-751/review/repeatability.json)

### 后续诊断与成本

换表后，数位和文本各有 8/8 对自拟问题的措辞变化，按匿名语义评阅均有 4/8 对还在谈相同主题，其中 1 对实质问题相同。遮数位后 8 对提问逐词元一致。同一张表上，数位和文本的自拟问题有 10/16 逐词元相同。问题相同不保证证据齐全。[选题对照](../records/qwen-evidence/perception-question-751/plan/topic-comparison/result.json)

看到缺失期限的错误后，追加了覆盖全部 16 题的检查。只问表内证据是否足以回答刚才自拟的问题。数位与精确文本给出完全相同的 16 个是非判断。对评阅认为证据不足的八题，两组都拒绝七题，对可答的八题也都拒绝六题。总计各对 9/16，进一步要求理由有据时各对 5/16。两组直接作答时，在八个证据不足的问题中各有一段说明了限制并保留判断，明确要求检查时各有五段做到。两个任务的指令不同，不能据此把拒答直接当作改进。[方案与边界](../records/qwen-evidence/perception-question-751/sufficiency/design.json) · [逐题判断与理由](../records/qwen-evidence/perception-question-751/sufficiency/review/grades.jsonl)

1994 年 10 月的一个月期国债报价连续五天都是 `null`。本地用固定分词器和数位权重复核三个渲染路径，五个缺失标记和图例均保留，完整前缀长度与推理记录相同。模型主动询问十年期与一个月期的利差，回答时提到缺失却仍把十年期水平当作利差。明确问证据够不够时，数位和文本都断言五天报价齐全。双字段表还沿用了原始布尔掩码的说明。另将四份表的这句话改为“显示的数字是观测值，null 表示缺失”，八次复验都保留了原来的拒答判断，先前提到缺少布尔掩码的四段换了理由。[缺失位置与原答](../records/qwen-evidence/perception-question-751/input-audit.json) · [只改字段说明的对照](../records/qwen-evidence/perception-question-751/legend/result.json)

直接组 16 次共输入 24,610 个位置，先提问再在同表独立回答共输入 49,970 个位置，为直接组的 2.03 倍。三组固定题各运行 32 次，均输入 50,240 个位置。数位、精确文本、遮数位分别耗时 329.1、315.9、362.7 秒，均不含加载，峰值各约 17.12 GiB。截断分别为 1、0、2 段，保留为失败。长表的两道题共享对象前缀，各自独立解码。对出题同侧的八次长表数位回答另作完整独立预填充，六段逐词元一致，两段变化，重新盲评仍都未通过。[词元与耗时](../records/qwen-evidence/perception-question-751/costs.json) · [独立重放](../records/qwen-evidence/perception-question-751/isolation/audit.json) · [重评结果](../records/qwen-evidence/perception-question-751/isolation/result.json)

沿用同一台 A100，12 个推理阶段共 1,667.6 秒，生成 208 条记录。36 份远端文件按摘要核对。余额快照从 770.46 降至 759.56 CU，差额 10.90 CU 包含等待、评阅和传输。没有新训练或默认权重变更。[资源和文件回执](../records/qwen-evidence/perception-question-751/resources.json)

本轮不支持在默认推理中加入先提问步骤。下一项训练值得检验模型能否在同一主题下区分有证据、证据缺失和证据反转。应把它们作为成组的完整输入，保留等量错配监督，并在未直接训练的来源上同时检查正确说明和错误拒答。现有结果尚未证明这种训练能迁移。

## 修订自主说明后再训练

750 轮把训练直接放在自主解释上。让冻结的 Qwen3.5-9B 根据完整张量写一条值得向同事说明的关系，比较用原稿和用事实修订稿训练后的表现。**在两个新年份，修订稿组的无依据推断较少，完整合格的回答没有增加。** 这些结果不支持更换默认权重。[事前方案](../records/qwen-evidence/perception-revision-750/protocol.json) · [文献依据和差别](literature.md#用模型自己的错误构造监督)

### 两组用相同的训练窗口

复用 36 对金融张量和 8 对含缺失或空集合的其他测量。草稿和测试使用同一条开放请求，要求模型自选一条关系，最多用两句给出证据。没有指定任务、行业、日期或候选解释。88 份原稿均自然结束。另一个模型只看到一份训练输入和对应原稿，尽量保留原来的主题，纠正数值、方向和不受支持的断言。独立核验检查证据、原意和全部实质性判断。首轮有两段没通过，各修订一次后重新独立核验，44 对都符合入选条件。没有用留出窗口做反馈。[草稿原答](../records/qwen-evidence/perception-revision-750/gpu/draft/predictions.jsonl) · [编辑与核验](../records/qwen-evidence/perception-revision-750/draft) · [训练样本清单](../records/qwen-evidence/perception-revision-750/fit/selection-audit.json)

训练集锁定后，重新匿名混排原稿和修订稿作质量核验。原稿有 6/88 段完全有据，修订稿有 87/88 段。余下一处涉及集合日期能否解释为单个观测的日期。没有据此更改训练数据。所有修订稿都保留了至少一个原稿中的行名，79 段保留了全部行名。69 段变短，按原生词元计算的序列相似度中位数为 0.297。编辑同时改变了用词、篇幅和细节选择，不能把组间差异只归给改正事实。[独立质量复评](../records/qwen-evidence/perception-revision-750/fit/quality/summary.json) · [逐稿对齐](../records/qwen-evidence/perception-revision-750/fit/topic-audit.json)

两组从相同的 Qwen 和对称数位权重开始，用种子 750 训练第 23 层的 1,277,952 个 LoRA 参数。每组两轮、88 次更新，累计 282,212 个输入位置。原稿和修订稿分别监督 16,416 和 13,744 个词元。逐步核对了样本、提示、输入长度、学习率和标签来源，均取末步导出。没有继承 749 轮的真假判断微调。测试时不提供草稿或纠错器。[训练核验](../records/qwen-evidence/perception-revision-750/fit/comparison.json) · [两份权重和加载命令](../records/qwen-evidence/perception-revision-750/models.json)

### 先写对训练样本，能否在新表上也写对

从冻结的行业和国债数据按历法取 1994、1995 年的八个窗口，覆盖 50 个日期，避开训练和前几次开放复验的年份。包括周内无序收益、日收益、两种加权字段与国债期限曲线。每张表按字段和遮数后相同的单元格格式分组，用固定种子在组内交换整格数值，保留每个无序集合的全部成员、缺失、日期、标签和单位。原表合计 1,600 个观测、10 个缺失位置，另有八份相应改数输入。不能排除基座在预训练中接触过原始金融资料。[取样日期与版本](../records/qwen-evidence/perception-revision-750/holdout/enrollment.json) · [原始来源](../records/qwen-evidence/perception-revision-750/holdout/original-source.jsonl) · [输入核验](../records/qwen-evidence/perception-revision-750/holdout/audit.json)

每份回答都必须凭正确关系认回来源，整段通过定性、数量和单表证据核验，并自然结束。两次匿名配对评阅各自判断来源、方向和数值，共用一次单表核验。64 段回答都自然结束。两次评阅的来源选择或弃答有 63/64 一致，四组最终合格数也一致。下表的错误列来自单表核验，可重叠。

| 语言权重 | 凭关系认回 / 16 | 无依据推断 / 16 | 引数错误 / 16 | 方向或范围错误 / 16 | 整段合格 / 16 | 两张表都合格 / 8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 冻结基座 | 16 | 5 | 3 | 8 | 5 | 0 |
| 学原稿 | 16 | 5 | 5 | 12 | 4 | 0 |
| 学修订稿 | 14 | 1 | 6 | 11 | 3 | 0 |
| 学修订稿，遮数位 | 2 | 6 | 16 | 16 | 0 | 0 |

对照原稿组，修订稿组新通过 3 段，同时丢失了原来通过的 4 段。按八个来源共同翻转各自的配对差，双侧尾部比例为 1。样本少，只有一个种子。三组可见数位的回答都随改数变化，遮数位组八对的全部生成词元都相同。改答和认回来源本身不能证明整段可靠。[64 段原答](../records/qwen-evidence/perception-revision-750/holdout/review/delivered.jsonl) · [匿名评分](../records/qwen-evidence/perception-revision-750/holdout/review/result.json) · [配对增减](../records/qwen-evidence/perception-revision-750/holdout/review/effects.json) · [逐项错误](../records/qwen-evidence/perception-revision-750/holdout/review/changes.json)

修订稿组的两段国债说明都正确指出了 30 年期收益率在五天内始终低于 20 年期。另一个通过的例子是 Steel 在改数表中的周内日收益范围收窄。错误也很具体。1994 年 7 月的表有五个交易日、每天两种加权方式，模型把它们解释成十天。它还把 Coal 的市值加权最高收益 2.15 个百分点写成了 1.11。自主说明的主要问题仍包括轴、取值和比较范围，减少无依据的解释只解决了其中一部分。[原值复算](../records/qwen-evidence/perception-revision-750/holdout/review/checked-examples.json)

沿用 749 轮的 A100，七个远程阶段共 1,110.9 秒，含两组训练合计 143.0 秒。回传 25 份文件，按服务端摘要核验。此轮前后余额为 778.08 和 771.55 CU，差额包含持有和回传时间，未重复计算先前的基座加载。[运行回执和资源](../records/qwen-evidence/perception-revision-750/resources.json)

## 事实核验训练能否迁移到自由解释

749 轮按[上次停机前冻结的方案](../records/qwen-evidence/perception-decoder-746/verdictfit/protocol.json)重跑了两组训练。真实标签组在与训练同类的比较上有局部改善，在没教过的定性陈述和自主解释上没有稳定优势。保留两个末步检查点用于研究，默认模型不变。

### 两组训练怎样配对

从 36 个训练窗口取 144 条陈述，涉及最大值、最小值、中位数和极差。用同一句话分别问原表和改数表，逐表计算真值，288 次都与训练标签相符。Qwen 每次只看到一份完整张量和一条陈述，保留轴、字段、单位、缺失与集合内重复值。运算只用于准备训练数据和事后核验。[逐条真值](../records/qwen-evidence/perception-decoder-746/verdictfit/truth.jsonl) · [输入核对](../records/qwen-evidence/perception-verdict-749/input-audit.json) · [方法来源](literature.md#事实核验与证据范围)

固定 Qwen3.5-9B、原单位对称数位接口和种子 749。只训练第 23 层（从 0 计）的 1,277,952 个 LoRA 参数。每步两张表各给一个答案，用全词表交叉熵监督真假和结束词。真实标签组每份输入都配两次正确答案。错配组每份输入见一次正确、一次错误答案，每一轮一半配对正确。两组初始权重、逐步提示、顺序、学习率和词元数一致。各 288 次更新，1,090,312 个位置，1,152 个监督词元。前后四分之一更新的平均损失分别从 0.3595 降到 0.3338、从 0.3817 降到 0.3497。[逐步配对核验](../records/qwen-evidence/perception-verdict-749/fit-audit.json) · [语言权重与加载命令](../records/qwen-evidence/perception-verdict-749/models.json)

### 模型给出的判断

每组陈述有两种相反说法，各自在两张表上独立提问。只有四次回答都随真实关系变化，才算四问全对。主结果是 24 个未用于训练的窗口、44 组没有引用数值的定性陈述。它们曾用于旧模型的句子概率评估。本轮改问明确的真假问题。另有八个窗口的 32 组同类比较，以及 12 个训练窗口中的原句和反向句。全词表贪心生成，要求自然结束，只接受完整的 `true` 或 `false`，忽略大小写和首尾空白。六组共 2,112 段原答均能解析。[事前方案](../records/qwen-evidence/perception-decoder-746/verdicthold/protocol.json) · [逐题回答](../records/qwen-evidence/perception-verdict-749/answers.jsonl) · [原始词元](../records/qwen-evidence/perception-verdict-749/gpu/verdicthold/claims) · [独立复算](../records/qwen-evidence/perception-verdict-749/replay.json)

| 输入与语言权重 | 定性题答 `true` / 176 | 定性题正确 / 176 | 同句两表都对 / 88 | 定性四问全对 / 44 | 同类比较正确 / 128 | 同类四问全对 / 32 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 精确文本，冻结 | 168 | 92 | 5 | 0 | 64 | 0 |
| 对称数位，冻结 | 169 | 93 | 5 | 0 | 64 | 0 |
| 遮数位，冻结 | 168 | 88 | 0 | 0 | 64 | 0 |
| 对称数位，真实标签 | 12 | 92 | 5 | 1 | 80 | 5 |
| 对称数位，均衡错配 | 51 | 99 | 13 | 1 | 71 | 2 |
| 遮数位，真实标签 | 2 | 88 | 0 | 0 | 64 | 0 |

真实标签和错配两组各自成功的定性四问来自不同窗口。先在各窗口内算通过比例，再对窗口等权，两组差为零。按年份共同翻转差值，六年共 64 种符号组合，双侧尾部比例 1。每组只训练一个种子，这个结果不能证明两种方法等效。训练窗口抽查中，真实标签组仅答对 25/48，训练原句与反向句各有 1/12 在两表都对。没有证据表明这次训练已经稳定学会了监督内容。[各组与分年配对](../records/qwen-evidence/perception-verdict-749/verdict-scores.json)

精确文本和冻结数位在全部 352 次回答中只有一次不同。那道国债题数位模型给 `true` 和 `false` 的首词对数概率相等。直接答题时，两组都强烈偏向肯定。真实标签训练后，模型在定性题上大多改答否定。以该检查点自身的遮数位回答为参照，恢复数位在同类比较中改对 30 次、改错 14 次，在定性题中只改对 7 次、改错 3 次。遮数位保留符号、位数和缺失等线索，两份表逐词给出相同答案和分数。冻结文本也会出错，仅凭这种问法难以判定数值接口是否足够。[唯一不同的回答](../records/qwen-evidence/perception-verdict-749/frozen-control.json) · [遮数位对照](../records/qwen-evidence/perception-verdict-749/masked-effects.json)

同一条陈述在真表上的 `true` 对 `false` 的对数概率差高于假表，只说明相对偏好向正确方向变化。首词分数由浮点运算得到，故另列差值绝对值不超过 0.00001 时按平局处理的结果。以冻结数位为例，88 条定性陈述中有 54 条分差向正确方向变化，其中 50 条超过该容差，实际只有 5 条在两张表上都判断正确。遮数分校正和候选句概率只用来诊断，均不改动原答。[首词与共同偏好](../records/qwen-evidence/perception-verdict-749/statement-effects.json) · [舍入敏感性](../records/qwen-evidence/perception-verdict-749/precision.json) · [相同语句的两种问法](../records/qwen-evidence/perception-verdict-749/cross-task.json) · [离线校正](../records/qwen-evidence/perception-verdict-749/calibration.json)

### 让 Qwen 先举证

在查看本轮判断前，按陈述 ID 的哈希从四类布局、两个年代各选一组，共 8 个窗口、32 道题。固定原句、表格和权重，只把“仅回答真假”改为“引用相关观测，简要说明判断，最后单独一行给出真假”，同时放宽输出长度。模型自行选择证据，没有工具、计算结果或相关行提示。[抽题与提示](../records/qwen-evidence/perception-verdict-749/evidence/protocol.json) · [匿名核验要求](../records/qwen-evidence/perception-verdict-749/evidence/rubric.json)

最初上限 160 个词元，四组 128 段回答全被截断。原结果保留，严格得分均为零。事后从每段原始词元继续解码，总长上限改为 1,024，不加新提示或强制结论。逐一核对了原来的 20,480 个词元。每个批次独立复算首条记录的下一个词元，16 次都与批量解码一致。批量预填充和逐个生成可能存在浮点差异。[首次记录](../records/qwen-evidence/perception-verdict-749/evidence/metrics.json) · [续写方案](../records/qwen-evidence/perception-verdict-749/evidence-long/protocol.json) · [续写程序](../scripts/qwen_perception_continue.py) · [核验](../records/qwen-evidence/perception-verdict-749/evidence-long/inference.json)

| 条件 | 直接判断正确 / 32 | 举证后自然结束 / 32 | 举证后判断正确 / 32 | 判断及理由都通过 / 32 | 只看结论四问全对 / 8 | 连同理由四问全过 / 8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 精确文本，冻结 | 17 | 32 | 30 | 25 | 7 | 5 |
| 对称数位，冻结 | 17 | 31 | 29 | 26 | 6 | 4 |
| 对称数位，真实标签 | 17 | 32 | 30 | 25 | 7 | 5 |
| 遮数位，真实标签 | 16 | 14 | 7 | 0 | 0 | 0 |

三种可见数值条件均在七个窗口改善，一个不变。精确文本和真实标签组的两次错误恰好都来自有“最后一段”歧义的同一组陈述，原样计错。对称数位冻结组另有一次截断。匿名核验看完整来源、陈述和原答，检查理由是否充分且没有实质错误。遮数位的七次正确判断都未通过理由核验，同一陈述在两表上的生成词元也完全相同。举证后的判断显示基座能利用这批数值；训练组与冻结组差异很小。提示和输出预算同时变化，无法把变化单独归因于其中一项。[逐题结果](../records/qwen-evidence/perception-verdict-749/evidence-long/paired.jsonl) · [匿名依据审查](../records/qwen-evidence/perception-verdict-749/evidence-long/evidence-grades.json) · [独立复算](../records/qwen-evidence/perception-verdict-749/evidence-long/independent.json)

举证组每组完整输入均为 51,236 个位置，直接判断为 50,500。真实标签组共生成 16,424 个词元，直接判断只需 64 个。按实测轨迹，512 个词元内有 16/32 段自然结束，768 个以内有 29/32 段。两次生成共用 314.8 秒，峰值分配约 21.81 GiB，包含重放前缀的推理时间，未计模型加载。这里没有输入压缩优势。[长度与开销](../records/qwen-evidence/perception-verdict-749/evidence-long/costs.json)

### 没有指定陈述时

另用 1996 和 2017 年的八个窗口，请模型自行选一条关系向同事解释。复用原有精确文本、冻结数位、遮数位的原答，加入两组新训练结果，重新打乱做两轮匿名归属判断，另给单张真实来源独立核验。评阅均为模型辅助。80 段都自然结束。两轮归属或弃答 80/80 一致，定性错误判断 70/80 一致。两轮共用单表核验。48 段复用回答中有一段的最终判定与旧评阅不同。[全部原答](../records/qwen-evidence/perception-verdict-749/open/delivered.jsonl) · [匿名评阅](../records/qwen-evidence/perception-verdict-749/open/reviews) · [单表核对](../records/qwen-evidence/perception-verdict-749/open/single) · [复评与差异](../records/qwen-evidence/perception-verdict-749/open/result.json)

精确文本、冻结数位、真实标签、均衡错配各有 2/16 段同时满足关系可归属、整段正确、有依据。遮数位为 0/16。五组都没有一个窗口在两张表上同时合格。真实标签组有 15/16 能凭关系认回来源，但只有两段通过全部要求，且通过的两段与冻结数位和错配组相同。

例如 2017 年 5 月 1 日那周，原表每天在有观测的期限上收益率都随期限上升。真实标签组正确解释了曲线，也指出 5 月 5 日缺失一个月期的报价。换值后，它引用的三个月和十年期最低、最高值仍然对，却声称十年期波动幅度较小。按它所引的区间，十年期极差为 2.14 个百分点，三个月期为 1.88。它还把变化归因为市场敏感性，单凭这份表无法验证。[两份原答与重算](../records/qwen-evidence/perception-verdict-749/open/checked-examples.json)

### 让模型自行选题，先陈述观测

把 746 轮用过的“先给出你选择的观测及其标签和数值，再说这些观测支持什么关系”用在本轮八个窗口上。没有给出待判断的句子。保留全部旧回答，和 80 段新回答重新混排。新回答的长度上限是 1,024，原回答都已在 160 以内自然结束。评阅能看到用户问题，不能看到模型条件和真实来源。160 段中两轮对来源或弃答的选择有 158 段相同，两轮对旧回答的完整合格判定都与前一次相同。[事前方案](../records/qwen-evidence/perception-verdict-749/observations/protocol.json) · [匿名评阅与原答](../records/qwen-evidence/perception-verdict-749/observations/evaluation) · [逐窗口增减](../records/qwen-evidence/perception-verdict-749/observations/changes.json)

| 条件 | 先举证后主评合格 / 16 | 新增合格 | 原合格变为不合格 | 两张表都合格 / 8 | 复评合格 / 16 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 精确文本 | 5 | 4 | 1 | 1 | 4 |
| 对称数位，冻结 | 2 | 1 | 1 | 0 | 2 |
| 对称数位，真实标签 | 2 | 1 | 1 | 0 | 2 |
| 对称数位，均衡错配 | 4 | 2 | 0 | 1 | 3 |
| 遮数位，冻结 | 0 | 0 | 0 | 0 | 0 |

真实标签组中，有 7 段提到了成立的关系，数字与方向也经得起核对，但又加入了表内无法验证的解释。例如改数表中 Mines 和 Oil 的日收益在 8 月 20 日同时达到本周最大值，分别为 2.71 和 1.22 个百分点。五天的样本相关系数约为 0.86。模型进一步推断共同的商品价格变化很可能是原因，输入没有商品价格信息。这里仍然判整段不合格。[错误分类与原值](../records/qwen-evidence/perception-verdict-749/observations/error-flags.json)

### 只加一句“限于表内能证实的内容”

不改权重、张量或解码设置，只在上述先举证请求末尾加上 `Limit your explanation to what the observations in this table establish.`，没有提示具体行业、运算或错误。把两种问题的全部回答重新混排。下面均用这同一轮评阅，错误类型可重叠。列中箭头表示原请求到追加一句后的变化。[事后对照方案](../records/qwen-evidence/perception-verdict-749/observable/protocol.json) · [原答和评阅](../records/qwen-evidence/perception-verdict-749/observable/evaluation) · [逐窗口比较](../records/qwen-evidence/perception-verdict-749/observable/effect.json)

| 条件 | 无依据推断 / 16 | 引数错误 / 16 | 主评整段合格 / 16 | 两张表都合格 / 8 |
| --- | ---: | ---: | ---: | ---: |
| 精确文本 | 10 → 6 | 2 → 6 | 3 → 5 | 1 → 1 |
| 对称数位，冻结 | 11 → 7 | 2 → 7 | 0 → 4 | 0 → 1 |
| 对称数位，真实标签 | 11 → 7 | 3 → 8 | 1 → 3 | 0 → 1 |
| 对称数位，均衡错配 | 11 → 7 | 1 → 5 | 3 → 6 | 1 → 2 |
| 遮数位，冻结 | 13 → 1 | 16 → 16 | 0 → 0 | 0 → 0 |

无依据推断减少的同时，所选主题也会变化。前述同一张改数表，真实标签组改谈 Mines 与 Smoke，误把 Mines 的 2.71 放到 8 月 21 日，当天实际为 −1.00。对原封不动的 80 段旧回答，前后两次主评有 6 次从通过变为未通过，4 次涉及同一张国债表的下降范围。因此只比较同一轮内的差值，报告评阅不稳定性，不据此选择最佳模型。[原值和逐项增减](../records/qwen-evidence/perception-verdict-749/observable/stable-claims.json) · [重评记录](../records/qwen-evidence/perception-verdict-749/observable/repeated-reviews.jsonl)

### 只换相关行时，答案跟着变吗

原表和改数表有许多行同时变化。为定位回答变化的来源，分别把陈述明确提到的行和其余行放回原表或改数表，得到四种完整输入。两种陈述各问四次。相关行的划分只用于离线构造干预，模型看不到分组信息。双字段行业保留两个字段，无序收益保留完整成员。四份输入遮数位后的结构一致。交叉组合是合成对照，不保证整表数值分布与原表相同。[方案](../records/qwen-evidence/perception-verdict-749/row-intervention/protocol.json) · [实际分组](../records/qwen-evidence/perception-verdict-749/row-intervention/design.json) · [逐条预测](../records/qwen-evidence/perception-verdict-749/row-intervention/responses.jsonl)

覆盖 32 组同类比较和 36 组点名行业的定性陈述。另 8 组定性题用“长端”等隐式说法描述国债期限，未据此猜测相关行。表中“两个背景都对”要求同一句话在四张表上全对。“只换背景却改答”有两次机会，每次固定相关行，只改其余行。最后一列还要求第二种说法也通过。

| 题型 | 语言权重 | 原两表都对 | 两个背景都对 | 只换背景却改答 | 八问全对 |
| --- | --- | ---: | ---: | ---: | ---: |
| 同类比较 | 冻结 | 0/64 | 0/64 | 0/128 | 0/32 |
| 同类比较 | 真实标签 | 17/64 | 8/64 | 18/128 | 3/32 |
| 同类比较 | 均衡错配 | 14/64 | 6/64 | 34/128 | 1/32 |
| 定性陈述 | 冻结 | 3/72 | 3/72 | 0/144 | 0/36 |
| 定性陈述 | 真实标签 | 5/72 | 4/72 | 5/144 | 1/36 |
| 定性陈述 | 均衡错配 | 13/72 | 4/72 | 22/144 | 0/36 |

不改答案本身很容易，冻结模型在同类比较中始终肯定。错配组原来分别答对两张表的定性陈述更多，换背景后优势消失。真实标签组原来的五组同类比较四问全对，其中三组在两种背景下都成立。唯一通过定性八问的例子来自 1999 年 10 月 18 日起的无序收益，比较 Coal 和 Mines 两周各自的涨跌极值。[完整结果](../records/qwen-evidence/perception-verdict-749/row-intervention/summary.json) · [独立复算](../records/qwen-evidence/perception-verdict-749/row-intervention/independent.json)

单独看交叉后的表，匿名核验对 144 条新定性判断中的 141 条给出了与原标签一致的结论。三处分歧集中在两组时间范围有歧义的陈述，涉及“首末日之间”是否含端点，以及“最后一段”指几天。保留全部原题，另按 34 组一致通过复核的题重算。真实标签组仍为 1/34 组八问全对，另两组均为零。原始定性四问中去掉这两组后，真实标签与错配仍各通过 1/42 组。[核验和歧义](../records/qwen-evidence/perception-verdict-749/row-intervention/wording-sensitivity.json)

### 两周的关系都成立吗

只看前一节八问全对的无序收益案例，会高估模型的能力。原表两周都是 Coal 比 Mines 的最低收益更低、最高收益更高。改数表两周都相反。如果只调换其中一周的两行观测，两个“每周都成立”的句子就都应判假。分别在两种其余行业背景下检验，每种背景四份数据、两条陈述，总共 16 次判断。周内集合不赋予时序。[事后诊断方案](../records/qwen-evidence/perception-verdict-749/scope/protocol.json) · [逐周真值](../records/qwen-evidence/perception-verdict-749/scope/replay.json)

真实标签组两周方向一致时答对 8/8，冲突时只对 4/8。只换第一周，每次都改答；只换第二周，从未改答。16 次输出与按第一周作答完全一致，这是该例的行为特征。不能据此断定模型内部始终只看第一周。

另七个窗口中，五个存在两周都有涨跌、极值严格包围、遮数位后结构一致的行业对。提前按哈希选取，独立交换同一周的整组收益。每份输入保留 30 个行业，用同样的两条陈述检验。直接判断时真实标签组答对 33/40，只在一个窗口八问全对，三个窗口全部答否。始终答否即可答对 30/40，因为两周方向不同的情况下两句话都不成立。[候选与筛选](../records/qwen-evidence/perception-verdict-749/scope/enrollment.json) · [全部模型逐题结果](../records/qwen-evidence/perception-verdict-749/scope/results.jsonl)

### 先举证能否纠正只看一周的行为

保留上述全部 56 次提问的表格和陈述，对冻结数位与真实标签模型使用前面相同的举证指令，最多 1,024 个词元。先生成第一个词元，再用同一模型接着生成，期间没有外部反馈。每组首个词元的三次缓存核对和续写的七次批量首词检查均通过。两组 112 段全部自然结束。[方案和输入](../records/qwen-evidence/perception-verdict-749/scope-evidence/protocol.json) · [原始生成](../records/qwen-evidence/perception-verdict-749/gpu/scope-evidence/full) · [耗时](../records/qwen-evidence/perception-verdict-749/scope-evidence/inference.json)

| 条件 | 选中窗口直接答 / 16 | 选中窗口举证后 / 16 | 另五个窗口直接答 / 40 | 另五个窗口举证后 / 40 |
| --- | ---: | ---: | ---: | ---: |
| 冻结数位 | 4 | 16 | 10 | 40 |
| 真实标签 | 12 | 16 | 33 | 40 |

两组都能拒绝所有周间冲突的说法。匿名核验对每段都认可其理由。另从模型原答抽取每周两个行业的观测集合，按周末日期、行业和含重复值的无序集合复核。448 组、2,240 个数值均与输入一致。从这些引用重新比较每周极值，再检查两周是否同时满足条件，112 次均与最终判断一致。[逐题盲评](../records/qwen-evidence/perception-verdict-749/scope-evidence/paired.jsonl) · [独立数值复算](../records/qwen-evidence/perception-verdict-749/scope-evidence/independent.json)

例如某次两周冲突的输入中，第一周 Coal 的日收益覆盖 −4.56 到 7.89，Mines 覆盖 −2.19 到 0.77。第二周 Coal 覆盖 −1.04 到 0.74，Mines 覆盖 −2.77 到 1.76，均为百分点。真实标签组直接肯定了“Coal 每周的损失和收益极值都更大”，先举证后否定了这句话。这个例子以及五个额外窗口使用同一句式和筛选条件。它们能检验两周证据能否同时起作用，不能证明其他关系都能迁移，也没有显示真实标签微调提供额外收益。

### 中文对话与原生输入

通过 `scripts.qwen_perception_chat` 直接读项目已有的多字段 Matrix 和无序 Vector，分别用冻结语言和真实标签权重各问两轮。用固定分词器复核八段回答的原始词元、结束标记、完整输入长度和前文。两个例子以前用过，只作入口与错误诊断。[输入与提问](../records/qwen-evidence/perception-verdict-749/chat/protocol.json) · [四次对话原答](../records/qwen-evidence/perception-verdict-749/gpu/chat) · [核验记录](../records/qwen-evidence/perception-verdict-749/chat/audit.json)

- Matrix 的两份首答都达到 1,024 个词元上限，都对字段差距作出了错误描述。追问同日 `g` 是否总大于 `f` 时，两组都指出对象 `b` 在 2005 年 8 月 10 日两者均为 2。对象 `a` 的三个差值实际都是 1，`b` 为 0、5、4。
- Vector 的有效内容为 `[0, 4, null]`、`[]`、`[143]`。两组都认出了零、缺失和空集合，却把首日的 `0` 到 `4` 描述成上升趋势。集合只按数值排序展示，没有成员级时间戳。模型还把出现零值当成了该日不存在正值的理由，实际正值 4 已被它正确引用。只按整句最终的否定打分会漏掉这些错误。

只在字段说明中补充“成员按值升序展示，缺失排在最后，位置没有时间戳，日期标记整格”，保持数值、问题和权重不变。两个模型的中文追问都改为指出显示次序没有时间含义，但仍有把“有正值”解释成“全是正值”的问题。两轮对话中前一次回答也可能随提示改变。另用一个完整的 30 行业周收益输入单轮提问，两种字段说明下两个模型都能区分周内顺序不可知和最高值跨周下降。这个改动提供了额外的格式知识，不能据此说模型已自行学会轴的语义。只保留实验输入，不改默认模板。[对照设计](../records/qwen-evidence/perception-verdict-749/axis/protocol.json) · [六份原答](../records/qwen-evidence/perception-verdict-749/gpu/axis) · [逐项结论](../records/qwen-evidence/perception-verdict-749/axis/findings.json)

### 749 轮用量与结论

A100 80 GB，基座快照 `c202236235762e1c871ad0ccb60c8ee5ba337b9a`。49 个远程阶段合计 6,678.1 秒，含加载和推理。两组优化步骤共 783.2 秒，其中第一次更新占 295.4 秒。141 个回传文件按服务端摘要核对，合计只计算一次每个任务的执行时间。长连接中断时，重新连接已完成的原任务取回文件。最后一个实验后的用量快照显示余额从 810.72 降至 780.26 CU，相差 30.46 CU，包含下载和持有时间。当时 A100 仍在分配，费率 13.10 CU/小时。[完整账目](../records/qwen-evidence/perception-verdict-749/resources.json) · [执行回执](../records/qwen-evidence/perception-verdict-749/receipts) · [运行依赖](../records/qwen-evidence/perception-verdict-749/bootstrap.json)

现有证据支持在给定命题、有足够作答篇幅时，9B 可以用校准数位完成部分跨位置、跨时间的关系核验。冻结模型已经能做到，真假训练在自主说明上没有稳定优势。后续训练最值得检验的是，能否把模型已经能完成的举证和核验过程迁移到没有指定命题的自由描述。应在新来源上比较核验完整说明与只教最终结论的监督，另外检验未训练的字段含义、无序成员和缺失结构。直接判断、解释忠实度、压缩成本仍要分别报告。

### 本地复算

```bash
R=records/qwen-evidence/perception-verdict-749
python -m scripts.qwen_perception_verdict_score \
  --key records/qwen-evidence/perception-decoder-746/verdicthold/key.jsonl \
  --claims "$R/gpu/verdicthold/claims" --out runs/verdict-scores.json
```

上面的命令重算六个判断组的成绩和年度配对差。自由解释的归属评分用 `python -m scripts.qwen_perception_open_score --reviews "$R/open/reviews" --out runs/verdict-open.json`，它只重算两轮配对评阅。完整合格判定还要与单表评阅取交集。

## 关系说明能否随张量改变

746 轮让同一份数值输入先于问题进入 Qwen3.5-9B。按行业或期限组织整行，双字段的列标签为日期与字段名的组合。无序收益保留每周的全部成员。对照在字段内交换同符号、同数字格式的格子，无序集合整格交换。两份输入的轴、定义、缺失位置、数字格式和各字段的原值集合一致。遮住数位后，两侧嵌入逐位置相同。原单位数位与原值文本等长，首两批自由说明的平均完整输入分别为 1,561 和 1,542.75 个位置。[可逆排布](../scripts/qwen_perception_series.py) · [训练和首批保真](../records/qwen-evidence/perception-decoder-746/fidelity.json) · [后两批逐表保真](../records/qwen-evidence/perception-decoder-746/holdout-integrity.json)

训练集有 36 对 2002–2013 年的完整金融张量和 8 对带缺失或空集合的其他测量。每次只改第 24 个解码块的 1,277,952 个 LoRA 参数。各组 88 步，取末步。正确配对组在两个训练轮次中都使用本表的说明。均衡对照让每份表分别见一次自己的说明和一次配对表的说明。评测按年份留出，每批八个窗口覆盖日收益、周内无序收益、双字段与国债。国债没有进入这批语言训练。不同实验用过相同年份，基座预训练重叠未知。[来源与训练方案](../records/qwen-evidence/perception-decoder-746/fit/protocol.json) · [说明和逐步记录](../records/qwen-evidence/perception-decoder-746/fit) · [模型索引](../records/qwen-evidence/perception-decoder-746/decoder-comparison.json)

### 会引用数字和能解释数据的差距

Qwen 每次只看一份完整张量，自选一条关系向同事说明，最多两句话、160 个生成词元。匿名评阅看到两份候选张量和一段原答。主评合格要求自然结束、凭真实关系认回来源且全段无定性错误。引错数字另计。补充核验只给另一名评阅者真实来源，逐项检查全部断言，包括原表无法证明的归因。表中最后一列要求同时满足主评和补充核验。评阅均由模型辅助完成。补充规则源于检查旧回答时发现的遗漏，保留了原始评分。

| 年份与输入 | 主评与复评合格 / 16 | 主评两边都合格 / 8 | 主评引数错误 / 16 | 同时通过单表核验 / 16 |
| --- | ---: | ---: | ---: | ---: |
| 1997、2020 原值文本 | 5 / 5 | 1 | 2 | 1 |
| 原单位数位 | 7 / 6 | 2 | 3 | 0 |
| 数位与整段说明正确配对 | 2 / 2 | 0 | 6 | 2 |
| 整段说明均衡对照 | 1 / 1 | 0 | 8 | 1 |
| 1998、2019 原值文本 | 4 / 4 | 1 | 4 | 3 |
| 原单位数位 | 3 / 3 | 1 | 4 | 2 |
| 数位与整段说明正确配对 | 3 / 3 | 0 | 7 | 2 |
| 只优化来源偏好 | 3 / 3 | 1 | 9 | 1 |
| 来源偏好均衡对照 | 2 / 2 | 1 | 4 | 2 |
| 来源偏好模型遮数位 | 1 / 1 | 0 | 16 | 0 |

首批数位模型主评合格的七段都含有单表核验认为无法从数据推出的解释，例如从行业组合的周内下跌推断该行业遭遇了特定事件。第二批能同时通过主评两侧的模型都在同一周成功。2019 年 10 月 25 日纺织业的 8.07 个百分点移到了 21 日的零售业，来源偏好模型正确改变了指认。它也把 1998 年 3 月的五天、每日两种加权误读成了十天。第二批六个行业窗口同步重排行标签和数值，数位父模型和偏好模型各只有一个窗口在两种排布、两份数值下都通过主评。[首批原答与双评](../records/qwen-evidence/perception-decoder-746/transfer) · [第二批原答与双评](../records/qwen-evidence/perception-decoder-746/fresh) · [原值复算](../records/qwen-evidence/perception-decoder-746/fresh/examples-recomputed.json) · [重排行核对](../records/qwen-evidence/perception-decoder-746/fresh/reindexed/paired.json) · [单表核验](../records/qwen-evidence/perception-decoder-746/entailment)

整段交叉熵训练使训练说明在两表上的平均对数概率提高了约 0.473 nats/token，真表相对错表的优势只增加约 0.00006。另一组以冻结父模型为参照，专门优化两表与两段说明的配对分差，并约束共用的语言偏移。在父模型对首批张量实际写出的 16 段回答上，来源分差增加 0.1664，其中 0.1580 来自小数数位。与生成时相同的表上，这些数位对总分的贡献反而下降 0.0045，错表上下降 0.1626。即使说明里有错误也会出现这种效应。另用 745 轮的 14 对无数字定性描述复验，父模型与偏好模型的分差变化方向均为 11/14 正确，两边都首选真句均为 0/14。[逐词对数概率](../records/qwen-evidence/perception-decoder-746/lexical) · [相对偏好目标](../records/qwen-evidence/perception-decoder-746/preference/protocol.json) · [可加分解](../records/qwen-evidence/perception-decoder-746/fresh/probability-decomposition.json) · [无引数对照](../records/qwen-evidence/perception-decoder-746/nocitations/agreement.json)

### 先列证据能帮助什么

首批八个窗口另做 16 组表达式比较，每组都在原表和改数表上提问。直接判断时，文本、数位、遮数位和两种整段训练共五组都把 32 道题全部答成了 `true`。要求先引用原始观测，再写运算结果与判断，整段正确配对组和均衡对照都答对 25/32，两组均有 23 次引用正确，其中 13 次又算错了。只对模型自己引用的数字做离线精算，两组都能给出 28 个正确方向。这是对误差来源的诊断，模型没有调用执行器。[原题和精确真值](../records/qwen-evidence/perception-decoder-746/transfer/expression/oracle.json) · [逐题错误](../records/qwen-evidence/perception-decoder-746/evidence/by-example.jsonl) · [精算对照](../records/qwen-evidence/perception-decoder-746/evidence/arithmetic-control.json)

整段正确配对组有 14 段自由回答出现定性错误，其中 13 段的首句已被判错。保持同一批张量，单独比较要求先讲依据和先说结论。数位模型主评合格数分别为 5/16 和 0/16，原值文本分别为 7/16 和 0/16。要求先举证时，数位组只有一段真的先列数再作判断，涉及整体排序或全局判断的段数从八段减为两段。措辞还改变了模型选择解释的范围，不能把差异都归给输出顺序。[首句与完整回答](../records/qwen-evidence/perception-decoder-746/transfer/first-sentence/transitions.json) · [顺序对照](../records/qwen-evidence/perception-decoder-746/ordering/paired-differences.json) · [实际作答顺序](../records/qwen-evidence/perception-decoder-746/ordering/order-audit.json)

### 相同内容调换顺序、语言和字段

重新标注原有 44 对训练输入。每对说明提及相同列和行，定性判断随观测改变。把证据句和判断句交换顺序，两组均对全部词元训练。两轮分别监督 15,238 和 15,230 个词元，差异来自句首分词。第三组采用证据在前的写法，均衡分配说明。训练前逐项核对 244 个引数，另一轮匿名审阅核对每个判断的适用范围和归属。[训练目标与核对](../records/qwen-evidence/perception-decoder-746/scope) · [逐步核验](../records/qwen-evidence/perception-decoder-746/scope/fit-audit.json)

使用 1999 年和 2018 年的八个窗口，不再要求特定作答顺序。选取这批窗口时，哈希函数沿用了 `treasury` 作为所有类别的前缀。实际入选日期已在模型作答前固定，保留全部结果。独立按原始日历复算了实际抽样规则。[抽样偏差](../records/qwen-evidence/perception-decoder-746/scopehold/sampling-note.json) · [英文主复评](../records/qwen-evidence/perception-decoder-746/scopehold/open/outcomes.json) · [中文主复评](../records/qwen-evidence/perception-decoder-746/scopehold/chinese/outcomes.json) · [中文评阅中断记录](../records/qwen-evidence/perception-decoder-746/scopehold/chinese/reviews/split-recovery.json)

| 输入与监督方式 | 英文主动先举证 / 16 | 英文主评合格 / 16 | 中文主评合格 / 16 | 英文与中文各自再通过单表核验 / 16 |
| --- | ---: | ---: | ---: | ---: |
| 原值文本 | 0 | 6 | 3 | 2、3 |
| 原单位数位 | 0 | 5 | 4 | 2、4 |
| 证据句在前 | 8 | 3 | 3 | 0、3 |
| 判断句在前 | 7 | 2 | 5 | 1、4 |
| 证据在前，均衡分配 | 7 | 3 | 3 | 1、3 |
| 证据在前，推理时遮数位 | 2 | 0 | 0 | 0、0 |

三份语言权重对原来 64 道表达式选择题的回答逐题等同于数位父模型，均正确 37 道。行业标签与行同步重排后，证据句在前的模型没有保住原先主评合格的三段。中文回答有一次认对了当天收益最高的两个行业及精确读数，也有一次把 20 年期高于 1 年期说成倒挂。这两个期限当周每天相差正的 0.85–0.91 个百分点。[表达式逐题差异](../records/qwen-evidence/perception-decoder-746/scopehold/expression-agreement.json) · [重排](../records/qwen-evidence/perception-decoder-746/scopehold/reindexed/paired.json) · [中文原答及计算](../records/qwen-evidence/perception-decoder-746/scopehold/chinese/quantities.json)

另取此前用过的 2025 年四个双字段窗口，只问两种加权方法有什么关系。模型自选内容，四次分别看到原表、仅交换数值、仅交换加权定义、两者同时交换。最后一种与原表的经济含义相同。匿名评阅时统一转换为带加权方法名称的完整表，避免只凭字段代码辨认。数位父模型有 13/16 段能靠两种加权方法的关系认回来源，全部遮值为 0/16。把范围错误和无依据的因果断言也算进去，六组没有一组能让同一窗口的四次回答全部合格。[4,800 个坐标与交换方向](../records/qwen-evidence/perception-decoder-746/fieldmeaning) · [双评和四种输入的得分](../records/qwen-evidence/perception-decoder-746/fieldmeaning/quartets.json)

### 第一个分歧词能否带动自由解释

只对 44 对说明中首次不同的词元做原生全词表交叉熵训练，之前的说明片段两边完全相同。88 步共监督 176 个词元。首次差异可能出现在关系词、行业名或词的一部分。相同训练材料上，模型对两侧都首选正确分歧词的计数从 8/44 变为 12/44，均衡对照为 10/44。换用未训练的 14 对无数字陈述，两个新模型均为 0/14。新表自由回答的主评合格数分别为 3/16 和 5/16。重新混入的 32 段旧答中有两段的主评合格标记发生变化，模型辅助评阅也有不确定性。[训练目标](../records/qwen-evidence/perception-decoder-746/fork) · [迁移与复评](../records/qwen-evidence/perception-decoder-746/forkhold)

借鉴 [CAD](https://arxiv.org/abs/2305.14739) 和 [VCD](https://arxiv.org/abs/2311.16922)，在解码时将完整输入的词表分数再加一次完整与遮数位之间的分差。同时比较[扰动方向对照](https://arxiv.org/abs/2607.25196)和[直接检查候选纠错](https://arxiv.org/abs/2611.30460)。对无数字陈述的 28 次首个分歧词比较，纠正 5 次，改错 1 次。自由生成时保留全词表，同时输入可见和遮数两个版本，共处理 49,368 个提示位置。原分数、加入分差和将分差按固定词表置换三组的主评合格数依次为 5、6、5 段，各 16 段。再经单表核验后依次为 2、0、2 段。随机置换保持给定前文下的扰动范数和分布，不能保证最优词附近的扰动相同。合批原分数与先前单条生成仅有 4/16 段逐词一致，因此比较使用相同批处理路径。[分歧词逐项记录](../records/qwen-evidence/perception-decoder-746/nocitations/first-divergence) · [实际解码与核验](../records/qwen-evidence/perception-decoder-746/contrast) · [实现](../scripts/qwen_perception_contrast.py)

## 从已验证的命题迁移到自由说明

研究问题是，同一批张量和真实关系，先教模型生成能执行的逻辑式，能否比先用自然语言讲出这些关系更有助于解释新数据。主要对照是两种等义监督，另比较只做末段微调、保持原语言权重、精确文本和遮数位。参考 [PLOG 原论文第 4–6 节](https://aclanthology.org/2022.emnlp-main.373.pdf)与[训练入口](https://github.com/microsoft/PLOG/blob/main/train_logicnlg.py)。论文为缩短输入保留相关列或指定格子，并可预先写出排名和汇总值。这里不给这些提示，运算仅用于离线造样和验算。[方法差异](literature.md#从完整张量生成有依据的解释) · [事前方案](../records/qwen-evidence/perception-decoder-746/logical/protocol.json)

先从 36 个训练窗口采样最大值、最小值、中位数和极差四类反向比较。每个比较在原表成立，换值后不成立，交换两端才重新为真。多字段保留字段名，无序集合的所有观测都参与运算，缺失不当作零。逐条从转置前数据再用有理数计算，核对两种目标、两份数据共 1,152 次。两种格式各 288 条命题，均为 144 次更新。逻辑式监督 6,420 个词元，等义文本监督 5,276 个。包含完整输入后，两种写法总前向位置数相差约 0.21%。[训练样本](../records/qwen-evidence/perception-decoder-746/logical) · [独立复算](../records/qwen-evidence/perception-decoder-746/logical/independent-execution.jsonl)

每个种子内共用初始 LoRA、更新步数、学习率、输入和提示顺序。中间训练后保留语言权重，重建 AdamW；第二阶段均用 44 对说明训练 88 步，监督 15,238 个词元。对每份导出逐张量计算摘要，与下一阶段实际初值比较，六组全部相符。直接微调的 746 种子复用此前完全相同的训练，747 和 748 两个种子独立运行。保留每个种子的末步。[中间训练与直接微调](../records/qwen-evidence/perception-decoder-746/logical/fit-audit.json) · [继承权重与微调](../records/qwen-evidence/perception-decoder-746/logicfine/fit-audit.json)

中间检查点也接收了同一条要求写给同事的自然语言提示，没有明确要求输出程序。三种子合计 48 段形式化组回答中，有 34 段的操作数结构错误，10 段的根节点结构错误，一段不符合 JSON 语法。三段能执行，两段为假，一段在换值前后都为真。等义文本组的 48 段均未严格复现合成句式。语法失败只说明没有按该语法输出，不能据此判定自然语言解释的真值。[原答及执行记录](../records/qwen-evidence/perception-decoder-746/logiccheck/execution.jsonl) · [语法错误分析](../records/qwen-evidence/perception-decoder-746/logiccheck/failed-forms.json)

### 训练后能否解释新表

1996 年和 2017 年的八个窗口包含日收益、周内无序收益、双字段和国债。每次输入一张表，请模型自选一条值得向同事说明的关系并给出依据。两次匿名评阅各自判断来源和错误，另一次只给实际来源核对整段。主结果要求自然结束、凭关系认回来源，并且没有方向、范围、数值或无依据推断错误。训练组的 48 段是三个种子对同样 16 份输入的回答。所有截断均计入分母。[事前评分规则](../records/qwen-evidence/perception-decoder-746/logicalhold/protocol.json) · [来源与保真](../records/qwen-evidence/perception-decoder-746/logicalhold/input-audit.json) · [192 段原答](../records/qwen-evidence/perception-decoder-746/logicalhold/delivered.jsonl)

| 输入或训练路线 | 凭关系认回 | 严格通过，主评 | 严格通过，复评 | 同一窗口两边都通过，主评 |
| --- | ---: | ---: | ---: | ---: |
| 原值文本 | 14/16 | 1/16 | 1/16 | 0/8 |
| 冻结语言的原数位 | 15/16 | 1/16 | 1/16 | 0/8 |
| 遮掉数位 | 2/16 | 0/16 | 0/16 | 0/8 |
| 先学逻辑式 | 28/48 | 3/48 | 4/48 | 0/24 |
| 先学等义文本 | 30/48 | 3/48 | 2/48 | 0/24 |
| 直接微调 | 27/48 | 3/48 | 3/48 | 0/24 |

逻辑式相对等义文本新增三次成功，也丢失三次。先在每个窗口内合并两个版本和三个种子，再按八个窗口重采样，差为 0 个百分点，描述性 95% 区间为 −14.6 至 +16.7 个百分点。相对直接微调的区间为 −8.3 至 +10.4 个百分点。样本不足以断言方法等效。两次评阅的来源选择或弃答有 187/192 一致，复评中一项结构自相矛盾的判断独立重评，保留[原票](../records/qwen-evidence/perception-decoder-746/logicalhold/reviews/replicate-8-inconsistent.json)和[替换票](../records/qwen-evidence/perception-decoder-746/logicalhold/reviews/replicate-8-adjudicated.json)。两轮共用单表审核。[配对结果](../records/qwen-evidence/perception-decoder-746/logicalhold/effects.json) · [独立复算](../records/qwen-evidence/perception-decoder-746/logicalhold/second-calculation.json) · [评分程序](../scripts/qwen_perception_logic_score.py)

逻辑式组三次通过都在同一张改数表。Oil 当天以 2.11 个百分点居首，次日变为 −1.11。该组在对应原表上却都把 Hshld 的 0.98 写成 1.98。去掉单独的引数错误标记，保留关系、范围、定性、依据与结束要求，三组通过数仍各为三段。多个错误可以共存。冻结数位组有 13/16 段同时含有成立的关系和错误的方向或范围，精确文本也有 12/16。[例子复算](../records/qwen-evidence/perception-decoder-746/logicalhold/shared-example.json) · [错误分类](../records/qwen-evidence/perception-decoder-746/logicalhold/errors.json) · [事后评分敏感性](../records/qwen-evidence/perception-decoder-746/logicalhold/quote-sensitivity.json)

复用未训练的 16 组表达式比较，每组改数并调换选项顺序。按种子 746、747、748，逻辑式组分别通过 0、2、2 组全部四题，等义文本组为 2、2、2，直接微调为 1、1、1。单题分别答对 35、40、37 道，39、39、39 道，以及 37、37、36 道，分母都是 64。两条带括号的输出仍按原规则判格式失败。另 14 对不引用数字的关系句，三个种子的逻辑式组都只有 1 对在两份表上首选各自真句。这两项是旧题迁移诊断。[各组计数](../records/qwen-evidence/perception-decoder-746/logictransfer/results.json) · [576 次选择与 504 次条件概率复算](../records/qwen-evidence/perception-decoder-746/logictransfer/independent.json)

### 能写出命题和能辨别命题

事后另给明确语法，保持全表，仍由模型自选要比较的两组观测。三个中间逻辑式模型的 48 段全都在外层写了 `maximum`，协议要求 `greater`。其中 39 段的两个操作数结构和对象有效。没有替换运算符，也没有去掉代码围栏。原值文本与冻结数位模型各有 1/16 段可以直接执行且只在所见张量成立，遮数为 0/16。自然语言要求下的原结果单列在上文。[新提示和规则](../records/qwen-evidence/perception-decoder-746/syntax/protocol.json) · [全部原答](../records/qwen-evidence/perception-decoder-746/syntax/generated.jsonl) · [具体错误](../records/qwen-evidence/perception-decoder-746/syntax/errors.json)

在同一批表上另造 32 对合法命题，每对有逻辑式和等义英文两种写法。对每份表逐句算条件对数概率，候选不出现在问题里。冻结数位模型对逻辑式有 22/32 对向正确方向移动，但只有 6/32 对在两份表上都首选真命题，等义英文分别是 21/32 和 3/32。两种写法均成功的只有 1/32。精确文本也只有 1/32，三个逻辑式中间模型为 1、0、1 对。遮掉数位后，全部 64 对的分差变化精确为零。语法和判断都有困难。本轮没有证据说明这种规模的中间训练能改善开放解释，也不能用未学稳的中间任务否定大规模预训练方法。[2,304 次评分复算](../records/qwen-evidence/perception-decoder-746/syntax/independent.json) · [换选与反向选择](../records/qwen-evidence/perception-decoder-746/syntax/switches.json)

## 一个数位能否改变整段解释

沿用原有 576 份训练对象，固定十个数位中心等间距，重新拟合共享尺度，按原单位显示小数。没有用金融问答或测试样本训练。新权重与先前共享指数版本的数位映射逐位一致。只改变了相对于该版本的数值写法。对上述八个窗口的 3,200 个观测，旧接口的 22 个最高权重错误全部来自绝对值 0.98 或 0.99，新接口为零。两种接口实际送入模型的都是十个数字嵌入的带权混合。[训练方案](../records/qwen-evidence/perception-decoder-746/symmetry/protocol.json) · [权重](../records/qwen-evidence/perception-decoder-746/symmetry/fit/codec.pt) · [逐位核对](../records/qwen-evidence/perception-decoder-746/symmetry/fidelity.json)

2017 年 3 月 10 日，原表 Hshld 的 0.98 在改数表移到了 Games。冻结数位模型两次都说成 1.98。两份表各只有一个位置在新旧映射下的最高权重数位不同。固定旧回答到写出这个数之前的全部词元，仅将该位置换成新向量，原表下一词为 `0` 的概率从 0.0024% 变成 99.89%，改数表从 0.0028% 变成 99.98%。在新表示中仅恢复这一处旧向量，两次又都首选 `1`。四次未干预的生成都逐词重现。这是对同一周的事后定位。[干预方案](../records/qwen-evidence/perception-decoder-746/digitpatch/protocol.json) · [双向替换实现](../scripts/qwen_perception_digit_patch.py) · [逐词与原答](../records/qwen-evidence/perception-decoder-746/digitpatch/audit.json)

放开前文后，只换这一位，两张表的回答都从第三个词元起改变，选取的行业也变了。改数表回答转而称 Books 波动最大，实际 Chems 的极差和标准差都更大。两段都没再引用 0.98，不能算作读回正确。对全部八个窗口，把旧回答混入新回答重新匿名核验，单表审核认定引数错误的从 7/16 降到 2/16，方向或范围错误的从 13/16 降到 12/16。严格合格从 1/16 变成 2/16，新增两段，丢失一段，两边都通过仍为 0/8。三个冻结语言条件的平均输入均为 1,523.375 个位置，整批生成各耗时约 86 秒。[两张表逐行复算](../records/qwen-evidence/perception-decoder-746/digitpatch/direct-values.json) · [同轮主复评](../records/qwen-evidence/perception-decoder-746/symmetry/joint.json) · [通过状态变化的三张表](../records/qwen-evidence/perception-decoder-746/symmetry/independent.json) · [推理开销](../records/qwen-evidence/perception-decoder-746/symmetry/inference.json)

### 改数后模型会不会换选

在此前 14 对定性陈述上，新数位表示的偏好移动方向为 14/14 正确，却在每对输入上都偏好同一句。尝试从每句的平均逐词对数概率中减去同一张量遮数位时该句的分数，得到 2/14 对双侧正确。保留符号、缺失、标签和小数位数，不用另一张表或正确答案计算这个差。它只改变候选排序的参照点，不能改变两张表之间偏好移动的方向。[初步现象](../records/qwen-evidence/perception-decoder-746/symmetry/qualitative.json) · [事后探索](../records/qwen-evidence/perception-decoder-746/symmetry/calibration/results.json) · [文献与适用范围](literature.md#区分输入误差格式错误和语言偏好)

再固定 1997–1999、2018–2020 年的另外 24 个旧窗口，使用互不共享对话的模型调用撰写并核验不引用数值的关系句。每个窗口两对，作者与两轮核验都没有看到 Qwen 输出。四对国债陈述没有通过全部核对，保留剔除理由，不补题，24 个窗口均有合格陈述。下表每行 44 对，单表正确率分母是 88。新题复用了以前推理过的张量，布局也与最初的 14 对不同。[事前方案](../records/qwen-evidence/perception-decoder-746/qualitative/protocol.json) · [逐句依据和排除项](../records/qwen-evidence/perception-decoder-746/qualitative/eligibility.jsonl) · [新题原始逐词分数](../records/qwen-evidence/perception-decoder-746/gpu/qualitative/likelihoods.jsonl)

| 表示与评分 | 偏好向正确方向变动 | 两边都对 | 两边都错 | 两边选同一句 | 单张表选择正确 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 精确文本 | 29 | 8 | 1 | 35 | 51 |
| 原数位 | 32 | 9 | 0 | 35 | 53 |
| 对称数位 | 30 | 9 | 0 | 35 | 53 |
| 遮数位 | 0 | 0 | 0 | 44 | 44 |
| 精确文本减遮数分 | 29 | 14 | 8 | 22 | 50 |
| 原数位减遮数分 | 32 | 19 | 6 | 19 | 57 |
| 对称数位减遮数分 | 30 | 18 | 7 | 19 | 55 |

对称数位的 14/14 没有复现。新题里的 9,600 个观测，最高权重数位有误的从 78 个降到零，原生双侧正确数没有增加。减去遮数分后，双侧正确按窗口等权从 18.75% 升到 39.58%。六个年份均增加，整体翻转各年的配对差，双侧尾部比例为 2/64。这个检验只针对双侧正确，而且只有六年。两边都选反的同时增加了七对，所以单表仅净增两次。整句求和替代逐词平均时，对称数位双侧正确从 8 变为 17 对。这些都是给定候选的概率比较，需要额外的遮数前向，无法直接推断自由生成得到了改进。[输入保真](../records/qwen-evidence/perception-decoder-746/qualitative/fidelity.json) · [按年份与类别汇总](../records/qwen-evidence/perception-decoder-746/qualitative/summary.json) · [逐对变化](../records/qwen-evidence/perception-decoder-746/qualitative/paired.jsonl) · [独立复算](../records/qwen-evidence/perception-decoder-746/qualitative/independent.json)

### 746 轮复核与用量

复用 A100 80 GB。27 个远程阶段共计 13,341 秒，含加载、训练与推理。23 份独立语言适配器共 2,360 次优化，逐步训练时间合计 2,154 秒。先前已训练的直接微调组只计一次。按最后一个阶段完成后的账户读数，余额由 899.15 降至 824.91 CU，差额包括阶段间持有时间。各阶段对应的代码摘要和命令分别记录，早期训练脚本有多个版本。核对 348 份回传文件、全部语言权重和六份继承关系，默认模型保持不变。[用量和运行回执](../records/qwen-evidence/perception-decoder-746/resources.json) · [权重核验](../records/qwen-evidence/perception-decoder-746/weight-audit.json) · [加载索引](../records/qwen-evidence/perception-decoder-746/models.json)

### 事实核验训练的停机记录

以下是 746 轮停机时的状态。两组已在 [749 轮](#事实核验训练能否迁移到自由解释)按原输入重新训练并回收。

随后用同一句陈述配对原表和改数表，准备比较真实标签与均衡错配。36 个训练窗口各取四条陈述，288 次真值复算通过。最后一份远端状态显示真实标签组已完成，均衡错配组仍在运行。释放前两组权重均未回收到本地，未运行迁移评估，不计入上述 23 份语言权重或任何成绩。复跑时需从已保存的对称数位权重和固定种子重新训练两组。[训练清单与真值](../records/qwen-evidence/perception-decoder-746/verdictfit/training-audit.json) · [评估方案](../records/qwen-evidence/perception-decoder-746/verdicthold/protocol.json) · [最后一份远端记录](../records/qwen-evidence/perception-decoder-746/verdictfit/shutdown/last-remote-state.json)

A100 已释放。服务端显示无活动分配，费率 0 CU/小时，余额 810.72 CU。从本轮首次读数到释放共减少 88.43 CU，含持有和网络中断时间。[释放回执](../records/qwen-evidence/perception-decoder-746/verdictfit/shutdown/server-confirmation.json)

## 只改变数字时模型能否跟着解释

745 轮沿用冻结的 Qwen3.5-9B、数值权重和上一轮因余额耗尽中断的四个窗口。每个窗口有原表和同字段内重排观测后的表。只给模型一份完整对象，请它自行选择值得解释的现象。两轮独立的模型辅助盲评只看最终回答和随机排列的两份候选表。单段合格要求有可区分来源的真实关系、回答以 EOS 结束、全段无定性错误。引用数值有误单独记录。配对合格要求同一窗口的两个回答都合格。四个窗口各代表日收益、周内无序集合、等权与市值加权双字段、国债期限曲线。行业窗口的 20 个交易日在另一项仅推理的表达式实验出现过，未用于本轮训练。基座预训练重叠未知。[原定方案](../records/qwen-evidence/perception-confirm-745/protocol.json) · [来源与输入核验](../records/qwen-evidence/perception-confirm-745/input-audit.json)

原方案中遮去数字仍能靠正负号、精度和标点区分两张表。补充对照在相同字段、相同符号与数字格式内轮换整格，集合整袋交换，保留零、重复成员、缺失和所有轴标签。四个窗口分别改变 148/150、46/60、299/300 和 55/55 格。补充对照复用这四个窗口，不能当作另一批样本。表中“认回”只要求说出的关系足以区分两份来源。[生成方法](../scripts/qwen_perception_digit_control.py) · [逐格交换与遮蔽核验](../records/qwen-evidence/perception-confirm-745/fixed-layout/audit.json)

| 改数方法与输入 | 凭关系认回 / 8 | 单段合格，主评与复评各 8 段 | 引用数值有误 / 8 | 配对合格 / 4 | 平均首轮位置 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 原方案，精确文本 | 8 | 8 / 8 | 2 | 4 | 1,522.25 |
| 原方案，学习数位 | 7 | 6 / 5 | 2 | 2 | 1,522.25 |
| 原方案，等长遮数位 | 5 | 1 / 1 | 7 | 0 | 1,522.25 |
| 固定布局，精确文本 | 8 | 4 / 4 | 4 | 0 | 1,522.25 |
| 固定布局，学习数位 | 7 | 5 / 5 | 2 | 1 | 1,522.25 |
| 固定布局，原连续双槽 | 5 | 3 / 4 | 7 | 0 | 1,055 |

两轮盲评对各组的配对合格数一致。固定布局时，学习数位在国债原表上指出期限曲线持续向上，30 年和 1 个月的利差每天都超过 2.3 个百分点。改数后它指出首日 10 年收益率 1.39% 低于 1 年的 2.65%。连续双槽也指出期限关系被打乱，却把该日 3 年和 1 年的数值写成 0.28% 和 2.77%，实际为 0.26% 和 2.65%。精确文本给出的 10 年收益率区间漏掉自己下一句引用的低点，盲评将此记入定性错误。具体错误类型存在判断空间。一个窗口的优势不足以给模型排序。[原方案逐答](../records/qwen-evidence/perception-confirm-745/delivered.jsonl) · [主复评](../records/qwen-evidence/perception-confirm-745/outcomes.json) · [固定布局逐答](../records/qwen-evidence/perception-confirm-745/fixed-open/delivered.jsonl) · [固定布局双评](../records/qwen-evidence/perception-confirm-745/fixed-open/outcomes.json) · [国债复算](../records/qwen-evidence/perception-confirm-745/fixed-open/treasury-check.json)

原方案 24 份输入只有 1 份在 4,096 个生成词元内自然结束，1 份接着写已开始的回答，22 份插入原生思考结束符再给最多 384 个词元。原值文本、学习数位、遮数位两阶段推理各耗时约 1,565、1,504、1,402 秒，峰值约 17.79 GiB。固定布局复用 4 份原先独立解码的长表原答，新生成 20 份。短表保持原批次大小，国债原表两种表示均逐词重现，日收益原表的文本和学习数位分别在第 308 和 735 个生成词元处分叉。改变措辞不能单独证明模型使用了证据。连续双槽节省 30.7% 首轮位置，各组复用量及批处理不同，耗时不宜直接比较。[原方案成本](../records/qwen-evidence/perception-confirm-745/inference.json) · [固定布局预算与复现差异](../records/qwen-evidence/perception-confirm-745/fixed-open/inference.json)

### 数值影响偏好有多大

在上述四个窗口与此前用过的另四个窗口上，各请独立模型写两对不引用数字的关系描述，再打乱来源与句序交给另一模型核验。16 对中两对有反例，保留排除记录，未补题。每份张量单独呈现，计算同一个中性请求后每句的平均逐词条件对数概率。若正确陈述相对另一句的优势随改数向正确方向移动，就有正向变化。两边都首选各自真句是更强的条件。[核验与反例](../records/qwen-evidence/perception-confirm-745/fixed-layout/exclusions.json) · [逐句评分](../records/qwen-evidence/perception-confirm-745/serial/scores.json)

精确文本、学习数位、原连续双槽、单值编码的正向变化分别为 13、11、10、5 对，四组两边都选对的均为 0/14。学习数位在复验窗口为 6/6，旧窗口为 5/8。它对两句的平均分差绝对值中位数为 0.225 nats/token，改数引起的半幅变化绝对值中位数为 0.016。输入布局、共有事实和语言偏好都能影响分差。遮掉数字后，八个窗口的 GPU 输入逐位置相同，14 对干预全部精确打平。固定布局的 3,220 个输入值里，44 个数的最大权重数位有误，均为绝对值 0.98 或 0.99 的整数位。实际输入保留十个数字嵌入的混合。[分批结果](../records/qwen-evidence/perception-confirm-745/serial/by-cohort.json) · [分差分解](../records/qwen-evidence/perception-confirm-745/serial/sentence-preference.json) · [数值保真](../records/qwen-evidence/perception-confirm-745/fixed-layout/numeric-fidelity.json)

首次执行漏传 `--sentence-batch 1`，同时评分的学习数位得到 14/14 正向变化。单句与合批的平均对数概率差最高达 0.013。上文统一使用按原方案逐句重算的九组结果，合批结果保留。每个窗口只有一次数值干预，同一来源的多句不能当成独立重复。[执行偏差及修订](../records/qwen-evidence/perception-confirm-745/serial/correction.json) · [逐窗口汇总](../records/qwen-evidence/perception-confirm-745/serial/by-window.json)

### 用改数前后的隐状态变化训练连续双槽

两组从同一原单位双槽开始，各更新 1,339,456 个数值参数 128 步，冻结 9B。训练只用 64 份矩阵、64 份无序集合及各自的固定布局改数表。两组都对齐每个单元格结束处第 8 和第 24 块状态，以及通用提示末位的最终状态。差分组额外对齐同一张量改数前后状态的变化方向和幅度。没有用问答、描述、金融规则或任务分类头。22 对开发输入的末位变化误差从父模型的 0.981 降到普通对齐的 0.938、差分对齐的 0.904。第 24 块则是普通对齐的误差更低。两组从相同初值出发，均保留最后一步。[方案与数据](../records/qwen-evidence/perception-confirm-745/state-transfer/protocol.json) · [训练入口](../scripts/qwen_perception_state_fit.py) · [逐步审计](../records/qwen-evidence/perception-confirm-745/state-transfer/training-audit.json)

| 表示 | 固定布局两边首选正确 / 14 | 旧金融两边首选正确 / 24 | 论文原文更偏好真表 / 16 | 其中原文足以区分的论文 / 9 | 固定布局直接短答合格 / 8 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 精确文本 | 0 | 10 | 10 | 8 | 1 |
| 连续父模型 | 0 | 7 | 11 | 6 | 1 |
| 普通对齐 | 0 | 4 | 11 | 7 | 1 |
| 加入差分 | 1 | 7 | 12 | 8 | 1 |

差分组在旧金融面板相对父模型新增两对、丢失两对。九篇可区分论文多认回两篇，但全体论文的平均真表优势从 0.0097 降到 0.0067 nats/token。短答改为不用思考、最多 192 个词元的一句话，差分组因合批与独立首词不一致而自动改用独立生成，有四份用尽长度。不能单独归因于训练。四组都没有一个窗口双侧短答合格。现有证据支持模型能利用部分数值关系，未显示差分训练带来稳定的整表解释收益。默认权重不变。两份新权重可直接交给 `qwen_perception_chat --adapter`。[迁移与推理方式](../records/qwen-evidence/perception-confirm-745/state-transfer/transfer.json) · [普通对齐权重](../records/qwen-evidence/perception-confirm-745/state-transfer/gpu/fit/absolute.pt) · [差分权重](../records/qwen-evidence/perception-confirm-745/state-transfer/gpu/fit/difference.pt)

两台 Colab A100 80 GB 先后运行，首台中断后按校验值恢复已完成的八个阶段。两组训练共同耗时 273.7 秒，峰值已分配显存 22.05 GiB。用量快照包含初始化、中断、推理和训练，不能把账户差额全算作训练成本。[算力账本与观测时点](../records/qwen-evidence/perception-confirm-745/resources.json) · [中断记录](../records/qwen-evidence/perception-confirm-745/attempt-1/interruption.json) · [恢复清单](../records/qwen-evidence/perception-confirm-745/attempt-2/recovery.json)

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
