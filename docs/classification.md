# 文本分类

给每篇文本分配一个类别。示例包括独立的中文和英文主题数据，两套数据各有 24 条训练样本、6 条验证样本、6 条测试样本和 3 条待预测样本。

## 第一个实验

安装项目后，从仓库根目录运行。命令也可以写成 `python -m nlp_toolbox classification ...`。

```sh
nlp-toolbox classification validate --config configs/classification/logistic-regression-zh.yaml
nlp-toolbox classification train --config configs/classification/logistic-regression-zh.yaml
nlp-toolbox classification evaluate --config configs/classification/logistic-regression-zh.yaml
nlp-toolbox classification predict --config configs/classification/logistic-regression-zh.yaml
```

英文实验使用 `configs/classification/logistic-regression.yaml`。训练后可在另一个进程中执行 `evaluate` 或 `predict`，两者都会从配置的 `output_dir` 加载模型。

| 文件 | 内容 |
| --- | --- |
| `model.json` | 模型名称、标签顺序及训练参数 |
| `model.joblib`、`model.pt` 或 `checkpoint/` | scikit-learn、PyTorch 或 Hugging Face 模型 |
| `training.json` | 验证指标，以及神经模型逐轮损失和选中的轮次 |
| `metrics.json` | 测试集准确率、宏平均和加权 F1、逐类指标、混淆矩阵 |
| `predictions.jsonl` | 按输入顺序输出的 `id` 和 `label` |

混淆矩阵的行是真实标签、列是预测标签，顺序由 `labels` 给出。宏平均 F1 对每个类别给予相同权重，加权 F1 按标签样本量加权。样例数据适合练习流程，估计实际任务效果需要独立且规模足够的测试集。

## 数据格式

每个文件使用 UTF-8 JSONL，每行一条记录。训练、验证、测试使用相同结构。

```jsonl
{"id":"news-001","text":"主队在决赛中赢得冠军。","label":"体育"}
{"id":"news-002","text":"服务器部署了新的安全补丁。","label":"科技"}
```

预测文件只需提供 `id` 与 `text`。

```jsonl
{"id":"news-003","text":"球员在加时赛中进球。"}
```

训练集至少包含两个类别，每个文件内 `id` 唯一。`valid` 可省略，神经模型在省略时保存最后一轮权重。有验证集时，训练保存验证损失最低的轮次。`evaluate` 优先读取 `test`，配置仅有 `valid` 时评估验证集。验证集和测试集的标签应在训练集中出现。

配置中的相对路径以当前目录为基准。复制配置后替换 `data.train`、`data.valid`、`data.test`、`data.predict`，并为每次实验设置独立的 `output_dir`。经典方法和非 BERT 神经模型按中文单字及英文小写单词切分，`char-cnn` 按字符切分，BERT 使用检查点自带的 tokenizer。

## 模型路线

下表中的配置名对应 `configs/classification/<配置名>.yaml`。可以把第一节命令中的配置路径替换为任一配置。

| 配置名 | 学习内容 |
| --- | --- |
| `naive-bayes`、`bernoulli-nb` | 多项式朴素贝叶斯使用词频，伯努利朴素贝叶斯使用词项是否出现 |
| `logistic-regression`、`linear-svm` | TF-IDF 上的线性分类器，分别使用对数损失和间隔损失 |
| `knn`、`nearest-centroid` | 用余弦距离找最近邻，或用欧氏距离找最近类别中心 |
| `nb-svm` | 每个类别用朴素贝叶斯对数计数比给词项加权，再训练线性 SVM |
| `fasttext` | 监督分类，学习词和词 n-gram 向量，平均后用线性层分类 |
| `textcnn`、`char-cnn` | 用不同宽度的一维卷积提取局部特征，再做最大池化 |
| `rnn`、`lstm`、`gru`、`bilstm` | 对比普通循环单元、门控单元和双向读取 |
| `attention`、`self-attention` | 对比沿时序的一次注意力池化与多组注意力池化 |
| `rcnn`、`dpcnn` | 对比双向循环上下文拼接与多级残差卷积 |
| `han` | 先在每句内部做词级注意力，再在文档内做句级注意力 |
| `transformer` | 从头训练 Transformer 编码器并对序列做池化 |
| `bert` | 加载预训练权重、训练分类头并微调整个编码器 |

训练参数放在 `params`。神经模型可设置 `epochs`、`batch_size`、`learning_rate`、`max_tokens` 和 `device`，其中 `device: auto` 会在 CUDA 可用时选择 GPU。HAN 使用 `max_sentences` 和 `max_words` 控制输入长度。TextRNN 的 `cell` 支持 `rnn`、`lstm`、`gru`，`bidirectional` 控制是否读取双向上下文。

### 使用 Word2Vec 初始化

运行英语 `textcnn-word2vec.yaml` 可直接使用仓库附带的 6 维词向量。使用自己的向量时，在配置中设置 `params.word2vec` 和同一维度的 `params.embedding_dim`。输入使用 UTF-8 文本，一行一个词及其空格分隔的浮点值，首行可写成 `词数 维度`。匹配词项会载入向量，其余训练词项随机初始化。`training.json` 中的 `word2vec_matches` 记录匹配词数。

也可以运行 `nlp-toolbox representation train --config configs/representation/skipgram.yaml` 生成 32 维词向量。把分类配置中的 `params.word2vec` 指向 `runs/representation/skipgram/vectors.txt`，并使用 `embedding_dim: 32`。做迁移实验时，可把 Skip-gram 的 `data.train` 改为分类训练集。比较随机初始化、向量初始化、`freeze_embeddings: true` 三种设置时，保持数据划分及其余训练参数一致。

### 微调 BERT

```sh
python -m pip install -e ".[bert]"
nlp-toolbox classification train --config configs/classification/bert.yaml
nlp-toolbox classification evaluate --config configs/classification/bert.yaml
```

默认中文配置首次训练会从 Hugging Face 下载检查点。已有完整检查点时，可把 `params.checkpoint` 改为本地目录。英语可使用 `google-bert/bert-base-uncased`，中英混合实验可使用 `google-bert/bert-base-multilingual-cased`。CPU 可以从较短的 `max_tokens` 和较小的 `batch_size` 开始。评估和预测使用 `output_dir/checkpoint/` 中保存的模型及 tokenizer，可离线执行。

## 练习

1. 在同一中文划分上训练 `naive-bayes`、`logistic-regression-zh`、`linear-svm` 和 `nb-svm`，比较验证集宏平均 F1 和混淆矩阵。为 `logistic-regression-zh` 复制一份配置，把 `word_ngrams` 从 `2` 改为 `1`，观察错误项的变化。
2. 用同一份训练数据比较 `textcnn`、`bilstm` 和 `attention`。记录损失最小的轮次、验证宏平均 F1，以及随机初始化和预训练向量初始化的表现。使用自己的多句文档运行 `han`，观察 `max_sentences` 的影响。
3. 用新文本组成一个预测文件，增加一类容易混淆的内容。先看 `predictions.jsonl`，再用验证集检查模型对这一类的系统性错误。固定模型和参数后在测试集上运行一次评估。
