# 从历史方法找到可运行的实验

下表的“运行入口”对应随仓配置，“延伸阅读”用于追溯方法的来源。许多方法可以组合，例如用 Skip-gram 初始化 TextRNN，再在同一数据上比较平均池化和注意力池化。每个实验先固定样本划分、词表拟合范围、随机种子和指标。

| 问题 | 历史线索与方法差异 | 运行入口 |
|---|---|---|
| 一段文本有哪些显著词汇？ | 词袋统计频数；TF-IDF 对常见词降权；哈希将新词投影到固定维数。把词和字符 n-gram 作为特征能保留部分局部顺序。 | representation 下的 bow、tfidf、hashing |
| 如何得到低维文档特征？ | LSA 用低秩近似压缩文档矩阵；pLSA 的 EM 估计文档与主题、主题与词的条件分布；LDA 对主题混合引入先验。 | lsa、plsa、lda |
| 如何让词向量跨任务复用？ | CBOW 和 Skip-gram 预测窗口中的词；GloVe 拟合全局共现；fastText 子词向量保留词内信息；Doc2Vec 增加文档表示。 | cbow、skipgram、glove、fasttext_subword、doc2vec |
| 小样本上能做到什么程度？ | 朴素贝叶斯、质心、近邻、最大熵与线性 SVM 分别使用生成式、距离或判别式决策。NB-SVM 把类条件计数的信息用于线性分类器。 | classification 下的朴素贝叶斯、nearest-centroid、knn、logistic-regression、linear-svm、nb-svm |
| 局部模式还是上下文顺序更重要？ | 监督 fastText 平均词组向量，TextCNN 聚合局部特征，字符 CNN 从更细的单位学习；TextRNN、RCNN、DPCNN 以循环或深层卷积扩大上下文。 | fasttext、textcnn、char-cnn、rnn、lstm、gru、bilstm、rcnn、dpcnn |
| 哪些词、哪些句子参与决策？ | 循环网络加注意力可学习位置权重；结构化自注意力学习多组权重；HAN 先编码句子，再编码文档。Transformer 则在编码层做多头自注意力。 | attention、self-attention、han、transformer |
| 序列标签怎样结合上下文？ | HMM 建模状态转移与发射；MEMM 做局部归一化；线性链 CRF 计算整条标注序列的条件概率；BiLSTM 和 BERT 可提供上下文特征。 | ner 下的 hmm、memm、crf、bilstm_crf、bert_token、bert_crf |
| 如何保留重叠实体？ | 实体跨度头直接对类别、起点和终点评分，能同时保留内外层实体。词典匹配也能返回多个命中。 | dictionary、global_pointer、biaffine |
| 如何使用大语料的知识？ | 从静态向量到 ELMo 的上下文表示、ULMFiT 的语言模型微调，再到 BERT 的双向预训练。冻结编码器抽取向量与全参数微调分别观察表示与任务适配。 | representation/bert_frozen、classification/bert、ner 的 bert_pretrained |
| 文档是否与查询相关？ | BM25 以词项为基础；双编码器独立向量化文档与查询；同一文档库可验证微调效果。 | retrieval 下的 bm25、dual_encoder |

## 延伸阅读与收录边界

- 词向量从神经语言模型发展到独立的表示学习工具。负采样与层次 softmax 是不同的训练选项，本仓 CBOW 与 Skip-gram 采用负采样。[word2vec](https://arxiv.org/abs/1301.3781) · [负采样](https://proceedings.neurips.cc/paper_files/paper/2013/hash/9aa42b31882ec039965f3c4923ce901b-Abstract.html) · [GloVe](https://aclanthology.org/D14-1162/) · [fastText 子词](https://aclanthology.org/Q17-1010/)
- 分类方面还可研究 RNTN、Tree-LSTM 的句法树输入，以及 ULMFiT 的渐进解冻。上述方法列为阅读条目。[Tree-LSTM](https://aclanthology.org/P15-1150/) · [ULMFiT](https://aclanthology.org/P18-1031/) · [HAN](https://aclanthology.org/N16-1174/) · [结构化自注意力](https://arxiv.org/abs/1703.03130) · [DPCNN](https://aclanthology.org/P17-1052/)
- 中文 NER 的 Lattice LSTM、FLAT 将候选词边界引入字符编码。运行 `configs/ner/lattice_lstm_crf.yaml` 可以比较双向词格与普通 BiLSTM，也可以用词典特征增强作为更简单的对照。FLAT 提供延伸阅读。对不连续实体，例如在“左、右肺”中选择“左”和“肺”两个片段，可阅读 W2NER 的词间关系建模；首版标签格式支持单段连续实体。[神经 NER](https://aclanthology.org/N16-1030/) · [Lattice LSTM](https://aclanthology.org/P18-1144/) · [FLAT](https://aclanthology.org/2020.acl-main.611/) · [W2NER](https://arxiv.org/abs/2112.10070)
- 预训练目录可以沿 ELMo、GPT、BERT、RoBERTa、ALBERT、ELECTRA、DistilBERT、MacBERT 阅读上下文建模、参数共享、替换检测与蒸馏。使用外部权重时需确认架构与当前任务头兼容，并保留精确的权重版本。[ELMo](https://aclanthology.org/N18-1202/) · [BERT](https://aclanthology.org/N19-1423/) · [外部模型目录](../catalog/models.jsonl)
- 检索的相关历史工作包括查询似然、RM3、DSSM、DPR、交叉编码重排、ColBERT 与 SPLADE。首版可运行范围为 BM25、预训练双编码器、自有标注微调。[DPR](https://aclanthology.org/2020.emnlp-main.550/) · [ColBERT](https://arxiv.org/abs/2004.12832) · [BEIR](https://arxiv.org/abs/2104.08663)
