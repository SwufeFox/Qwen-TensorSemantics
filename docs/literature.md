# 原始研究核对

七个链接均获得全文。综述与证据审计使用链接所指的 arXiv 预印本版本。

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
