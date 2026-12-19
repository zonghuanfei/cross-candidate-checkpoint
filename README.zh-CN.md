# Cross-Candidate Recurrent State Storage

[English README](README.md) · [英文论文（Word）](paper/Cross_English_Manuscript.docx)

同一道题同时生成多条候选答案时，各路的循环状态都从同一个起点分叉。本项目在暂停时给它们做一份存档。对状态矩阵的每个位置，把不同候选的变化量放在一起确定四个档位，每条候选用两位记录自己的档位。恢复某一路时，只读取它自己的编号和一份共享刻度。

## 运行

在仓库根目录执行以下命令。CPU 示例只需 Python 3.10+ 和 NumPy。

```sh
python -m pip install .
python example_pace.py
```

示例用合成状态模拟 PACE 四位基底的存档与恢复，检验按指定顺序取回候选与整批恢复的结果是否一致。若在 Linux 上已经装好 CUDA 版 PyTorch 和 Triton，可执行 GPU 示例。

```sh
python example_pace.py --cuda --candidates 32
```

## 算法与实现

1. **计算各路的变化量。** 对每一层保留分叉时的公共状态 $P$；暂停时，用每条候选的最近一次归并基底减去 $P$。
2. **跨候选定档。** 在同一矩阵位置从所有候选中取最大和最小值，确定四个等距档位。每个头有一张中心表和一张间距表，每张表均用两对 FP16 向量近似。
3. **打包与恢复。** 按近似后的实际刻度选最近档位，每四个两位编号写入一个字节。恢复时，将编号对应的变化量加回同一份 $P$。PACE 接口直接从四位基底读入，恢复时直接输出四位基底及其刻度。

| 文件 | 用途 |
|---|---|
| [reference.py](candidate_checkpoint/reference.py) | 用 NumPy 阅读核心数学与两位打包格式 |
| [pace.py](candidate_checkpoint/pace.py) | 在 CPU 上验证从 PACE 四位基底到存档再恢复的过程 |
| [pace_cuda.py](candidate_checkpoint/pace_cuda.py) | GPU 版 `pack_base` 与 `restore_base`，支持 16、32、128 路 |
| [pace_kernels.py](candidate_checkpoint/pace_kernels.py) | 直接读写四位基底的 Triton 内核 |
| [cuda.py](candidate_checkpoint/cuda.py) | 输入为 FP32 循环状态时的 GPU 接口 |

在 128 × 128 矩阵、32 路候选的配置下，编号与共享因子合计每个基底元素 **2.03125 位**。调用方还需保留公共起点。实际接入服务时，要在同一词元位置保存 PACE 尚未归并的更新、有效计数、私有注意力 KV 后缀和卷积状态，并在恢复后第一次解码前装回。正常推理沿用 PACE。完整接口示例见[英文说明](README.md#pace-integration)。

## 实测范围

单卡 27B 模型、32 路整批恢复实验中，相对 PACE 原样存档，传到主机的档案从 795.75 降至 476.25 MiB。把额外保留的 72 MiB 公共起点计入后，存档占用减少 **31.1%**。整批存出并恢复到首词从 79.46 降至 61.94 ms，耗时缩短 **22.0%**。只恢复一路且档案已经存好时，本文为 25.61 ms，PACE 为 24.45 ms。这里的时延来自整模型服务实验，示例程序用于验证编解码。[逐题记录](results/paired_32.json)

沿用原项目的 [MIT 许可证](LICENSE)。
