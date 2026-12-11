# 命名实体识别（NER）

从仓库根目录运行示例。词典、HMM、CRF、MEMM、BiLSTM-CRF 和 Lattice LSTM-CRF 使用基础安装。运行 BERT 示例需要安装 `bert` 扩展。

```sh
python -m pip install -e ".[bert]"
nlp-toolbox ner validate --config configs/ner/dictionary_en.yaml
nlp-toolbox ner train --config configs/ner/dictionary_en.yaml
nlp-toolbox ner evaluate --config configs/ner/dictionary_en.yaml
nlp-toolbox ner predict --config configs/ner/dictionary_en.yaml
```

中文平面实体示例使用 `configs/ner/dictionary.yaml`。中英文嵌套实体示例分别使用 `configs/ner/global_pointer.yaml` 和 `configs/ner/global_pointer_en.yaml`。示例使用小语料，可以直接在 CPU 上验证流程。

## JSONL 数据格式

文件采用 UTF-8 编码，每行一个含 `id` 和 `text` 的对象。ID 可以是字符串或整数，在一个数据划分内必须唯一。训练、验证、评测数据还需要 `entities` 数组，没有实体时填空数组。预测输入可以省略该字段。

```json
{"id":"example-1","text":"📍北京大学","entities":[{"start":1,"end":3,"type":"LOC"},{"start":1,"end":5,"type":"ORG"}]}
```

位置采用从零开始的 Unicode 码点坐标，区间左闭右开。示例中的图钉占一个位置，`text[1:3]` 对应“北京”。导入数据时应保留原文的空格和组合字符。平面模式拒绝重叠区间。嵌套模式支持互有重叠的连续区间，也可以为同一区间标记多个不同类型。

## 模型

| 配置中的模型名 | 编码与解码 | 支持模式 |
| --- | --- | --- |
| `dictionary` | 用标注实体及可选的外部词表构建前缀树 | 平面、嵌套 |
| `hmm` | 字符发射概率和 BIO 转移概率，平滑估计后使用 Viterbi 解码 | 平面 |
| `memm` | 字符上下文特征，局部归一化转移与 Viterbi 解码 | 平面 |
| `crf` | 字符上下文特征与全局归一化的线性链 CRF | 平面 |
| `bilstm_crf` | 字符嵌入、双向 LSTM 与线性链 CRF | 平面 |
| `lattice_lstm_crf` | 双向字符与词格 LSTM，使用线性链 CRF 解码 | 平面 |
| `bert_token` | BERT 编码器与逐字符 BIO 分类头 | 平面 |
| `bert_crf` | BERT 编码器与线性链 CRF | 平面 |
| `global_pointer` | BERT 编码器与含旋转位置编码的分类别区间头 | 平面、嵌套 |
| `biaffine` | BERT 编码器与分类别的双仿射起止位置分类器 | 平面、嵌套 |

用 `mode: flat` 选择平面模式，或者用 `mode: nested` 选择嵌套模式。GlobalPointer 和双仿射模型默认使用嵌套模式。在平面模式下，词典匹配优先保留更长的区间，学习型区间模型优先保留得分更高的区间。学习型区间模型使用 `threshold` 筛选区间原始分数，默认值为 `0.0`。

### BERT 与 WordPiece 对齐

示例配置从零训练小型字符级 BERT，可以离线运行。指定 `bert_pretrained` 为兼容的 BERT 本地检查点目录或 Hugging Face 模型 ID，即可微调预训练权重。若快速 BERT 分词器单独存放，通过 `bert_tokenizer` 指定。

预训练路径使用原生 WordPiece 分词，并根据快速分词器返回的原文偏移恢复字符级表示。词片内的字符使用该词片的上下文表示，并叠加可训练的词片内位置嵌入。空格等未映射字符使用最近的已映射词片表示，距离相同则选择左侧。完全没有已映射字符的文本使用起始特殊符号的表示。两种 BERT 路径都返回原文码点坐标，预训练路径把分词器随检查点保存。

`max_length` 限制原文码点数。省略此项时，小型 BERT 的默认上限为 256，预训练 BERT 默认采用编码器的位置上限减去两个特殊符号。训练或预测前可以把较长文本切成窗口，合并结果时再恢复绝对坐标。超过原文长度或 WordPiece 长度上限时，工具会报错。

### 中文词表与词向量

通过 `lexicon_path` 指定 UTF-8 词表，每行一个词条。词典模型要求词条后加一个 Tab 和实体类型。大多数可训练模型对覆盖每个字符的匹配词条求平均，得到词典特征。设置 `use_lexicon: true` 可以加入训练集中的标注词条。`lexicon_dim` 控制词典向量的维度，`lexicon_word2vec_path` 可以加载初始词向量。

BiLSTM-CRF 和 Lattice LSTM-CRF 的 `embedding_dim` 设置字符嵌入维度，`word2vec_path` 可以加载初始字符向量。两种向量文件都采用空白分隔的 word2vec 文本格式，文件可以用 `词条数 维度` 作为首行。向量维度须与对应配置一致。未匹配的词条沿用初始嵌入，已加载的向量会参与微调。

Lattice LSTM-CRF 用 `configs/ner/lattice_lstm_crf.yaml` 运行。每个匹配的多字符词条在格中连接其首尾字符，重叠词条也会保留。结合词向量与词起点的字符状态生成词状态，各入边的门值在词终点逐维归一化，再与字符候选状态融合。无词入边的位置使用标准字符 LSTM 更新。双向编码结果接线性链 CRF。本实现采用论文的词格递推，使用工具箱的 BIO 标签、逐句计算与本地示例词表。论文使用 BIOES 和外部语料构建的词表，实验配置也有差异。[Zhang 和 Yang，2018](https://aclanthology.org/P18-1144/)

## 产物与评测

用 `data.train`、可选的 `data.valid`、`data.test` 和 `data.predict` 设置各操作使用的文件。相对路径以当前工作目录为基准。可训练模型通过 `epochs`、`batch_size`、`learning_rate`、`seed` 和 `device` 配置训练。提供 `data.valid` 时，训练会保存验证集精确区间 F1 最高的轮次。

训练将检查点写到 `output_dir`。评测默认读取 `data.test`，也可把 `split` 设为 `train` 或 `valid`。评测输出 `metrics.json`，计算 precision、recall 和 micro F1 时按 `(id, start, end, type)` 精确匹配。预测默认输出 `predictions.jsonl`，沿用输入数据的坐标格式，也可用 `predictions_path` 指定文件。

## 迁移已有 token 标签数据

对于每行一个 token 和 BIO 标签的语料，先按句子分组，每句生成一条记录。恢复原句文本和每个 token 在原文中的起止坐标。一个 `B-TYPE` 与紧随其后的同类型 `I-TYPE` 合成一个区间，起点取首个 token 的起点，终点取最后一个 token 的终点。保留标签为 `O` 的 token 文本，其坐标无需写入实体数组。若语料只保留了 token，则按语料的拼接约定重建文本，再以此计算坐标。嵌套标注的各层应合并到同一个实体数组中，并用嵌套配置验证。转换完成后，用新数据训练检查点。
