# 文本表示

给一份无标注语料，训练后既可以把新文本转换成特征，也可以把静态词向量交给分类器或 NER。演示语料含中文物流和英文退款句子，小语料用于检查方法和接口。

## 在自己的语料上训练

每行一个 JSON 对象，包含唯一字符串 `id` 与非空 `text`。词表示默认以中文单字、英文单词和标点为单位。英文会转成小写。要用分词后的中文多字词表，可扩展 tokenizer，并使下游词表使用同样规则。

```sh
nlp-toolbox representation validate --config configs/representation/skipgram.yaml
nlp-toolbox representation train --config configs/representation/skipgram.yaml
nlp-toolbox representation predict --config configs/representation/skipgram.yaml
```

复制示例配置并修改 `data.train`、`data.predict` 和 `output_dir`。每种方法有独立配置。把下表中的模型名代入上述配置文件名即可切换。路径从运行命令的目录解析。

| 配置名 | 学到什么 | 预测输出 |
|---|---|---|
| bow、tfidf、hashing | 计数、逆文档频率或固定宽度哈希；ngram_max 控制连续词组长度 | 非零索引、对应值、总维度 |
| lsa | 对 TF-IDF 做截断 SVD | 低维文档向量 |
| plsa、lda | 用 EM 或变分推断学习主题 | 新文档的主题分布 |
| cbow、skipgram | 根据上下文预测中心词，或反向预测上下文；PyTorch 负采样训练 | 已知词的均值及词表覆盖率 |
| glove | 对窗口内的距离加权共现次数拟合对数双线性模型 | 词向量均值与覆盖率 |
| fasttext_subword | Gensim 按字符子串学习词表示，可组合未登录词 | 合成词向量均值 |
| doc2vec | Gensim 学习带文档标签的分布式表示 | 为新文本迭代推断文档向量 |

后两种配置使用安装选项 `[vectors]`。配置的 `dimension` 是向量宽度或主题数。LSA 的维度应小于训练语料的特征数。小样本推荐从 2 至 4 个主题开始。哈希空间越小，碰撞越频繁。全是未登录词时，静态均值返回零向量并报告覆盖率 0。

冻结预训练模型时，可直接运行 `nlp-toolbox representation predict --config configs/representation/bert_frozen.yaml`。安装 `[bert]`，在 `checkpoint` 指定模型 ID 或本地目录。选择首位置向量（cls）或对有效 token 求均值（mean，包括特殊符号）。返回每条文本的上下文向量；首次加载远程模型需要下载权重。

## 把词向量接入任务

CBOW、Skip-gram、GloVe、fastText 和 Doc2Vec 都会写出 `vectors.txt`。第一行是词表大小与维度，其余行是词和浮点数。Doc2Vec 的这个文件导出词向量；预测入口输出文档向量。把文件路径填到分类配置的 `params.word2vec` 或 BiLSTM-CRF 的 `word2vec_path`，并将输入嵌入维度设为导出的宽度。检查命中词数，再比较相同划分下随机初始化与词向量初始化的结果。

训练配置支持 `device: cuda`（PyTorch 的 CBOW、Skip-gram、GloVe）。实现将语料窗口或共现表保存在内存中，适合学习与中小规模复现；先对候选数据子集测量内存与速度，再决定全量规模。
