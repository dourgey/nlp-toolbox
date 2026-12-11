# 迁移数据与扩展模型

## 第一次迁移

1. 选择和业务输出相同的任务。单标签分类使用 `text/label`，NER 使用 `text/entities`，检索使用文档、查询和相关性标注。每一行有稳定 ID。
2. 复制同任务的示例 YAML，修改数据文件和实验输出目录。小数据先用 CPU 上的传统模型跑通。先按文档、来源或查询划分数据，再从训练集拟合特征。
3. 使用 validate 检查输入，然后 train 或 index。用 evaluate 评测留出集，再对缺少标注的新样本执行 predict。按照预测的 ID 回到原始文本，检查具体错误。
4. 换一个模型配置，保持数据、划分和评测协议一致。将每次实验的模型、运行配置、指标和预测一起留存。分类看 macro-F1 和混淆矩阵，NER 看实体级 F1，检索看 Recall@10 和 nDCG@10。
5. 如需验证训练确实生效，可以让可训练模型在几条明确、无冲突的标注上过拟合，检查训练损失或预测的变化。随后单独评测未参与拟合的样本。

## Python 与命令行

```python
from pathlib import Path
import yaml
from nlp_toolbox.cli import execute

cfg = yaml.safe_load(Path("configs/classification/textcnn.yaml").read_text(encoding="utf-8"))
cfg["output_dir"] = "runs/my-textcnn"
result = execute("classification", "train", cfg)
print(result)
```

CLI 与 Python 使用同一入口。路径按当前工作目录解析。每个模型使用独立目录，run-train.json 或 run-index.json 记录配置、主要依赖版本和数据文件 SHA-256；运行记录还包含耗时，使用 CUDA 时记录 PyTorch 已分配显存峰值。相同目录上的并发命令会报告文件锁冲突。只加载来源可信的本地 joblib 与模型权重文件。

## 增加自己的模型

任务的包入口导出 `run(action, config)`。先实现单个任务的训练、保存及重载预测，再复用该任务已有的数据校验、评测和预测文件格式。可训练 PyTorch 模型使用 `nlp_toolbox.training.step` 做梯度更新；不同任务分别组织批次、损失与解码。在 configs 中添加最小模型配置，补充覆盖正常预测和一项容易出错行为的测试，例如 padding 掩码或无效实体坐标。更新对应模型指南，标明输入、权重来源、默认设备以及自有数据迁移方式。

项目根目录的 model、common、utils 和 test 保留了较早的研究脚本。当前可安装的包、命令入口和验收测试分别位于 src、configs 和 tests。
