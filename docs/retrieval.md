# 文本检索

检索输入一条查询，例如「怎样在手机上办理火车票退票？」，从文档库中找出相关文档，再按相关程度排序。

| 模型 | 如何打分 | 何时使用 |
| --- | --- | --- |
| `bm25` | 按词项匹配程度打分，英文按词切分，汉字按字符切分。 | 快速建立基线，或检索包含型号、人名等关键词的文档。 |
| `dual_encoder` | 用同一个预训练模型分别编码查询和文档，再计算向量的余弦相似度。 | 查询和文档措辞不一致，或者需要跨语言检索。 |

## 运行中英文示例

从仓库根目录运行以下命令。配置文件中的相对路径以当前工作目录为准。

```shell
pip install -e .
nlp-toolbox retrieval validate --config configs/retrieval/bm25.yaml
nlp-toolbox retrieval index --config configs/retrieval/bm25.yaml
nlp-toolbox retrieval predict --config configs/retrieval/bm25.yaml
nlp-toolbox retrieval evaluate --config configs/retrieval/bm25.yaml
```

`validate` 检查输入，`index` 生成索引，`predict` 生成排序结果，`evaluate` 根据人工标注计算指标。示例包含中文退票查询和英文图书续借查询。每条查询都有中英文相关文档。`runs/retrieval/bm25/predictions.jsonl` 中每行对应一条查询，并列出命中文档的 ID、分数和名次。

```json
{"query_id":"test-en-1","hits":[{"doc_id":"en-library","score":3.2,"rank":1}]}
```

### 使用预训练双塔模型

```shell
pip install -e ".[bert]"
nlp-toolbox retrieval validate --config configs/retrieval/dual_encoder.yaml
nlp-toolbox retrieval train --config configs/retrieval/dual_encoder.yaml
nlp-toolbox retrieval index --config configs/retrieval/dual_encoder.yaml
nlp-toolbox retrieval predict --config configs/retrieval/dual_encoder.yaml
nlp-toolbox retrieval evaluate --config configs/retrieval/dual_encoder.yaml
```

首次运行需要获取 `intfloat/multilingual-e5-small` 的指定版本。离线使用时，把 `model_params.pretrained` 改为预训练模型与分词器所在的本地 Hugging Face 目录，并删去 `revision`。更换模型时，按该模型的要求设置 `query_prefix` 和 `passage_prefix`。

可以先运行 `index`，直接体验预训练模型。执行 `train` 后，微调权重和分词器保存在 `output_dir/checkpoints`。同一输出目录下的 `index`、`predict` 和 `evaluate` 会读取 `checkpoint.json` 指向的最新权重。设置 `model_params.checkpoint` 可以指定要加载的权重目录。再次执行 `train` 会从 `model_params.pretrained` 或显式指定的 `model_params.checkpoint` 开始。

`model_params.device: auto` 在 CUDA 可用时使用显卡，其余情况使用 CPU。显存不足时，可调小 `training.batch_size`、`model_params.batch_size` 或 `model_params.max_length`。向量索引在内存中保存一份 float32 文档矩阵，每次查询扫描整个矩阵，适合可放入内存的中小型文档库。

## 换成自己的数据

输入文件使用 UTF-8 JSONL，每行一个 JSON 对象。ID 使用非空字符串，区分大小写。

| YAML 字段 | 示例记录 | 哪些命令需要 |
| --- | --- | --- |
| `data.corpus` | `{"id":"doc-1","text":"读者可以在线续借图书。"}` | 全部 |
| `data.queries` | `{"id":"q-1","text":"怎么续借图书？"}` | `predict`、`evaluate` |
| `data.qrels` | `{"query_id":"q-1","doc_id":"doc-1","relevance":3}` | `evaluate` |
| `data.train_queries` | `{"id":"train-1","text":"怎样查询借阅记录？"}` | `train` |
| `data.train_qrels` | `{"query_id":"train-1","doc_id":"doc-2","relevance":2}` | `train` |

Qrels 是查询与文档的相关性标注。`relevance` 是非负整数，`0` 表示不相关，正数越大表示越相关。每个查询与文档组合只标注一次。训练和评估使用不同的查询 ID 和文本，但可以共用文档库。`validate` 会检查所有配置的文件、标注引用及查询是否重复，且无需加载模型权重。

训练会让查询与正例文档的相似度高于同批次的负例。采样优先使用标注为 `0` 的文档，再从未标注文档中采样。计算每条训练样本的损失时，会屏蔽同一查询的其他已知正例，避免把它们当作负例。训练只使用 `train_qrels` 中的标注。

## 查看指标和重建索引

`predict` 默认返回前十条结果，可以用 `top_k` 修改。当分数相同时，按文档 ID 排序。`evaluate` 固定计算前十条结果的指标，并写入 `metrics.json`。

- **Recall@10** 衡量前十条结果找回了所有正例的多少。
- **nDCG@10** 衡量排序质量，高相关性的文档排在前面会得到更高的分数。

指标对输入查询取平均。没有正例标注的查询计为零，未标注文档的增益也为零。

`index.npz` 记录索引格式版本、文档 ID 和内容的指纹，以及建索引时使用的模型设置。双塔索引还核对模型权重、分词器、输入前缀和最大长度。修改文档或更换权重后，重新执行 `index`。只调整文档顺序或返回条数时可以继续使用原索引。
