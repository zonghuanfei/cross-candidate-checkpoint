# Cross 跨候选循环状态存档

[English README](README.md) · [仓库英文稿](https://github.com/zonghuanfei/cross-candidate-checkpoint/blob/main/paper/Cross_English_Manuscript.docx) · [编解码接口](docs/codec.zh-CN.md) · [实验复现](docs/REPRODUCIBILITY.md)

同一提示下的候选共享分叉起点。Cross 沿候选维度为每个矩阵坐标估计量化网格，以秩二因子保存中心和步长。每个候选单独保存两位码，恢复时可以按指定顺序选择一路或多路。

## 主实验的 60 道题

[逐题结果 CSV](results/paired_60.csv) · [每题各方法的 32 个候选答案 JSON](results/paired_60.json) · [原始记录](benchmarks/main/observations.json) · [词元轨迹](benchmarks/main/trajectories)

仓库英文稿表 1 使用三个数据集各 20 题。每题在 Qwen3.8-27B-NVFP4 上生成 32 路候选，于第 81 个词元暂停。下面每组数字依次为**原生 PACE-4 / Cross**。暂停时间包含整批写出和读回至首个新词元。

| 数据集 | 题数 | 平均暂停（ms） | 候选准确率（%） | 投票答对题数 |
|---|---:|---:|---:|---:|
| OpenBookQA | 20 | 61.28 / 46.73 | 92.19 / 91.72 | 19 / 19 |
| CommonsenseQA | 20 | 61.55 / 46.84 | 85.47 / 86.41 | 18 / 18 |
| LogiQA | 20 | 61.29 / 46.68 | 75.78 / 74.38 | 16 / 16 |
| **合计** | **60** | **61.37 / 46.75** | **84.48 / 84.17** | **53 / 53** |

逐候选两位量化在这 60 题上的平均暂停为 50.68 ms，投票答对 51 题。24 题用于三个暂停位置的比较，12 题用于固定历史下的首选词元一致率，两者均从原 60 题中选取。

旧版 [paired_32.json](results/paired_32.json) 记录较早的六题重复计时，文件名中的 32 指候选数。论文表 2 的候选宽度实验也用六题，记录在 `benchmarks/width16`、`width32` 和 `width128`。三组实验分开统计，详见[数据说明](results/README.md)。

## 离线复算

在源码根目录运行以下命令。只需 Python 3.10 或以上版本，无需模型、网络或显卡。

```sh
python tools/main60.py
python tools/reproduce.py --out local_summary.json
python figures/draw.py
```

第一条命令打印主实验结果。第二条从逐题记录重算两版稿件的六张表，检查数据图的数值。第三条在 `figures/rebuilt/` 绘制中英文各六幅 SVG。仓库英文稿的 60 题是表 1，后续六图版是表 2。表号和图号可查[对应表](docs/REPRODUCIBILITY.md)。

## 获取题干和选项

源码包含数据集名称、原题 ID、正确选项、各路预测、计时及词元轨迹。需要原题文本时，可从固定版本下载并还原全部 60 题，程序会核对题号、顺序、正确答案及暂停位置。

```sh
python -m pip install requests pyarrow
python tools/questions.py --out breadth_questions.json
```

## 测试编解码

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python example.py
python example_pace.py --candidates 32
```

示例检查单独恢复与整批恢复是否一致。`candidate_checkpoint/` 提供 NumPy 参考实现、PACE 四位基底接口和 Triton 内核。`experiments/` 提供模型实验入口，`benchmarks/` 保存逐题记录和对应词元轨迹。原始权重和题目文本由各自提供方分发。

完整重测需要单独准备 Linux、模型权重和 GPU。参见[运行说明](docs/REPRODUCIBILITY.md#preparing-a-model-replay)和[软件及数据归属](NOTICE.md)。
