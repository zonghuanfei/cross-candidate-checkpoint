# Cross-candidate checkpointing

同一提示并行生成 16 或 32 条候选时，可以在暂停点联合压缩它们的 Gated DeltaNet 循环状态，并在恢复时只读取指定候选。本仓库实现论文的**暂停时压缩**方法，提供 NumPy 参考实现和实验所用的 Triton 核心。示例使用合成状态，无需模型权重或数据集。

## 运行示例

在仓库根目录执行：

```sh
python -m pip install .
python example.py
```

在已安装 CUDA 版 PyTorch 和 Triton 的 Linux 环境中执行：

```sh
python example.py --cuda --candidates 32
```

示例将最后一条候选的单路恢复结果与整组恢复结果逐元素比较。GPU 示例还与 NumPy 参考实现交叉检查。GPU 代码已在 RTX PRO 6000 Blackwell、PyTorch 2.13.0+cu130、Triton 3.7.1 上验证。

## 在暂停点使用

每次处理一层。GPU 接口接收连续的 FP32 状态 `[候选数, 48, 128, 128]`，最后两维分别是 value 和 key。共享前缀结束时的 BF16 状态 `ancestor` 形状为 `[48, 128, 128]`，与输入位于同一张 GPU。编码和恢复使用同一份祖先状态。

```python
from candidate_checkpoint.cuda import pack

archive = pack(states, ancestor).to_host()
branch = archive.restore(ancestor, candidates=[7])  # [1, 48, 128, 128]，FP32
all_branches = archive.restore(ancestor)
```

`candidates` 按编码时的顺序从 0 编号。对主机存档恢复一路时，程序把该路的两位编号和共享因子传回显卡。每层分别保留自己的祖先状态和存档。完整服务还需保存该候选的私有 KV 缓存和卷积状态，并维护请求与候选编号的对应关系。这里的示例测量循环状态的存储与重建；论文中的整模型暂停延迟还包含数据传输、其他缓存恢复和下一词生成。

## 算法

1. 每条候选的状态减去共同祖先。在同一头的每个矩阵位置，沿候选维取最小值和最大值，得到中心 `(max + min) / 2` 和间距 `(max - min) / 3`。
2. 分别对中心和间距矩阵作秩二近似。每个秩一分量从残差矩阵中平方范数最大的行开始，作一次幂迭代，再从残差中减去该分量。左右因子以 FP16 保存。
3. 用存储后的因子重建刻度，将间距下限设为 `2^-24`。每个候选独立选择最近的四个档位之一，每字节打包四个编号。
4. 解码时按元素计算 `ancestor + center + (code - 1.5) * spacing`。

32 路时，每个状态元素的编号和共享因子合计 **2.03125 位**；16 路时为 **2.06250 位**。32 路、48 层的循环状态存档为 **292.5 MiB**，另需保留共享的 **72 MiB** BF16 祖先状态。

## 许可证

本项目采用 [MIT 许可证](LICENSE)。
