# NLP 工具箱

用一份任务数据比较经典统计模型、PyTorch 神经网络和 BERT。工具箱支持中英文文本表示、单标签分类、平面与嵌套实体识别、关键词与向量检索。随仓提供演示数据和可修改的训练配置。

## 安装与第一次运行

需要 Python 3.10 或更高版本。建议在仓库根目录创建虚拟环境。在 Windows PowerShell 中运行：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[bert,vectors,test]"
nlp-toolbox classification validate --config configs/classification/logistic-regression-zh.yaml
nlp-toolbox classification train --config configs/classification/logistic-regression-zh.yaml
nlp-toolbox classification evaluate --config configs/classification/logistic-regression-zh.yaml
nlp-toolbox classification predict --config configs/classification/logistic-regression-zh.yaml
```

在 macOS/Linux 中用 `source .venv/bin/activate` 激活环境。基础安装 `python -m pip install -e .` 可运行传统方法、TextCNN 和 word2vec；BERT 相关功能使用 `[bert]`，Doc2Vec 与子词 fastText 使用 `[vectors]`。GPU 用户可先按本机驱动安装匹配的 [PyTorch](https://pytorch.org/get-started/locally/)。命令入口也支持 `python -m nlp_toolbox`。

分类训练读取 JSONL 的 `id/text/label`，评测写出指标和混淆矩阵，预测写出带原样本 ID 的 `predictions.jsonl`。所有产物放在配置指定的 `output_dir`。换自己的数据时，先复制 YAML，修改数据路径和输出目录；类别从训练集提取。

## 按用途选择入口

| 用途 | 可运行方法举例 | 使用指南 |
|---|---|---|
| 从自己的语料生成特征和词向量 | TF-IDF、pLSA、LDA、CBOW、Skip-gram、GloVe、Doc2Vec、fastText、冻结 BERT | [文本表示](docs/representation.md) |
| 训练单标签文本分类器 | NB、线性 SVM、TextCNN、TextRNN、Attention、HAN、Transformer、BERT | [文本分类](docs/classification.md) |
| 从原文抽取实体及其坐标 | 词典、HMM、MEMM、CRF、BiLSTM-CRF、BERT、GlobalPointer、biaffine | [实体识别](docs/ner.md) |
| 查找相关文档，或用相关性标注微调 | BM25、预训练双编码器、双编码器微调 | [检索](docs/retrieval.md) |

预训练模型首次运行需要获取权重，也可在配置中指定本地模型目录。每种模型的显存由序列长度、批量大小和权重规模决定。[验收记录](docs/acceptance.md)列出已验证环境与测量条件。

## 文档和资源

- [数据迁移、Python 接口与扩展方法](docs/extend.md)
- [历史方法、原始论文与运行配置](docs/history.md)
- [经典数据集、预训练模型与 LLM 联动说明](docs/resources.md)
- [数据集索引](catalog/datasets.jsonl) · [外部模型索引](catalog/models.jsonl)

使用 `python -m pytest -q` 运行测试。中英文演示放在 `examples/`，任务配置放在 `configs/`，包源码位于 `src/nlp_toolbox/`。
