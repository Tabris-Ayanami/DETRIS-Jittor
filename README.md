# DETRIS-B · 用 Jittor 复现指代图像分割

给同一张照片换一句描述，模型能选中另一个目标吗？这个项目把 [DETRIS-B（AAAI 2025）](https://ojs.aaai.org/index.php/AAAI/article/view/32380) 移植到 Jittor，通过一轮训练和完整验证检查它与[作者的 PyTorch 实现](https://github.com/jiaqihuang01/DETRIS)是否一致。

**用作者发布的 RefCOCO 权重，两套实现的验证 mIoU 均为 76.04%。** 论文表 1 为 76.0%。两端再各自训练一轮，重新读回各自的参数，结果仍很接近。这里验证了已有权重的评测和继续训练，没有从预训练主干开始重跑论文的 50 轮。

[完整实验记录](results/scale/REPORT.md) · [论文与代码对应](docs/method.md) · [Colab 笔记本](https://colab.research.google.com/github/Tabris-Ayanami/DETRIS-Jittor/blob/main/colab_refcoco.ipynb) · [运行说明](docs/scale.md) · [只核对数据](verify_scale.py)

![左图输入 “zebra on left”，绿色覆盖左边的斑马。右图输入 “right zebra”，绿色移到右边的斑马。](results/zebras/pair.png)

**同一张照片，换一句描述。** 左图输入 “zebra on left”，右图输入 “right zebra”。绿色是 Jittor 选中的区域。这张 [CC0 照片](results/zebras/zebras.jpg)只用于[演示推理](#复现斑马演示)，不参与 RefCOCO 计分。

## 一轮训练，前后用同一套验证题

- **训练**覆盖 RefCOCO 全部 16,994 张训练图、42,404 个标注目标。每个目标固定选一句，共 42,404 个样本。两端按[同一顺序](results/scale/jittor_train_ids.csv)读取，每批 4 个样本，共 10,601 步。
- **更新**时，图像和文字主干保持固定。两个框架各自对适配器与分割头的 25,518,129 个参数求梯度并用 Adam 更新。输入 448 × 448，FP32，学习率 10⁻⁶，关闭随机失活，固定批归一化运行统计量。每端独立保存权重，验证时检查文件指纹。
- **验证**覆盖与训练不重叠的 1,500 张图、3,811 个目标、10,834 条描述。将预测恢复到原图尺寸，概率大于 0.35 的位置计为前景。每句的 IoU 是预测与标注的交集面积除以并集面积。全部句子等权平均得到 mIoU。

| 验证时读取的权重 | PyTorch mIoU | Jittor mIoU | 两端逐像素完全相同的预测 |
| --- | ---: | ---: | ---: |
| 作者权重 | 76.036267% | 76.036267% | 10,672 / 10,834 |
| 各自继续训练一轮 | 76.043068% | 76.043024% | 7,136 / 10,834 |

续训后两端相差 **0.000044 个百分点**。Jittor 自身变化为 +0.0068 个百分点，按照片配对重采样的 95% 区间为 −0.0616 至 +0.0737 个百分点。区间包含零，无法确认这一轮提升了精度。[逐句交并计数](results/scale/val.csv) · [分数及区间](results/scale/scores.json)

## 换一句话会换目标吗？

直接用上面**作者权重**的验证预测，按指代对象编号（ref_id）取每张图中第一对同类不同目标，每个目标用第一句。1,405 张符合条件的图片里，1,128 张的两句 IoU 都超过 50%，占 **80.28%**。同一批 2,810 句话按正确标注打分，mIoU 为 76.51%。把同图两份标注交换后重算，降至 3.50%。整个对照复用已有预测，没有另训模型。[配对规则](scale_pairs.py) · [逐句数据](results/scale/pairs.csv) · [汇总](results/scale/paired.json)

![同一次验证中的两组结果。上两行是左右斑马，下两行是容易误选的两个人。](results/scale/cases.png)

深蓝为人工标注。绿色表示预测正确的区域，黄色表示漏选，红色表示多选。斑马两句均命中。第一句人物描述要找远处穿白衣的人，两套代码都多选了近处的人。以上四句都能在 [val.csv](results/scale/val.csv) 中按图片编号与句子编号核对。

## 训练过程和性能

### 每一步的损失

两个进程各自执行反向传播和 Adam 更新。下表节选相同步数的日志，保留八位小数，完整记录见 [PyTorch](results/scale/torch_train_steps.csv) 与 [Jittor](results/scale/jittor_train_steps.csv)。

| 步数 | PyTorch BCE | Jittor BCE |
| ---: | ---: | ---: |
| 1 | 0.01711789 | 0.01711756 |
| 6,084 | 0.09874327 | 0.09878828 |
| 10,601 | 0.02146772 | 0.02146651 |

![10,601 步续训的双框架损失与逐步绝对差](results/scale/training.png)

整轮平均绝对差为 7.13 × 10⁻⁷。第 6,084 步是单步差的最大值，约 4.50 × 10⁻⁵。[对齐统计](results/scale/alignment.json)与[梯度记录](results/scale/first_gradients.json)用于比较训练过程。首步抽查 8 处梯度，方向余弦最小为 0.99999880。整轮结束时，Jittor 有 23,906,003 个参数值改变。比较两边全部参数的变化向量，[方向余弦](results/scale/updates.json)为 0.99998804。

### Colab L4 性能日志

训练阶段每批 4 个样本，共 10,601 步。表中的首批计时含首批计算、可能的即时编译与梯度抽查。单批中位数跳过前两批。

| 框架与训练记录 | 首批 | 单批中位数 | 整轮 | 进程显存采样最大值 |
| --- | ---: | ---: | ---: | ---: |
| [PyTorch 2.14.1](results/scale/torch_train_profile.json) | 3.71 秒 | 0.630 秒 | 7,355.11 秒 | 7,870 MiB |
| [Jittor 1.3.11.0](results/scale/jittor_train_profile.json) | 126.83 秒 | 0.601 秒 | 6,693.95 秒 | 11,590 MiB |

[显存记录](results/scale/gpu.csv)约每 5 秒采样，可能漏掉短时峰值。监测到的 3,720 MiB 差额可能包含中间张量、已预留空间及其他运行时开销。现有数据无法拆分其来源。两个进程曾共用一张卡，重载验证的批量也不同，PyTorch 每批 12 个样本、Jittor 每批 8 个，分别用时 [660.31 秒](results/scale/torch_tuned_profile.json)和 [1,285.57 秒](results/scale/jittor_tuned_profile.json)。这些计时用于估算运行成本，无法据此给两个框架排速度名次。

### 本机 CPU 顺序计时

在同一台电脑的 WSL2 Ubuntu 22.04 环境中，两套实现先后使用相同的 8 个逻辑处理器。输入为 224 × 224，每批 1 个样本。数据预先读入内存，推理和训练都跳过前 3 批，统计第 4–53 批。

| 框架 | 单批推理中位数 | 单步训练中位数 | 50 步训练合计 |
| --- | ---: | ---: | ---: |
| [PyTorch 2.8.0+cpu](results/reset/torch_profile.json) | [0.346 秒](results/reset/torch_before.csv) | [0.873 秒](results/reset/torch_train.csv) | 44.35 秒 |
| [Jittor 1.3.11.0](results/reset/jittor_profile.json) | [0.688 秒](results/reset/jittor_before.csv) | [3.388 秒](results/reset/jittor_train.csv) | 170.58 秒 |

这组[计时](results/reset/summary.json)取自重置全部任务模块的小样本实验。推理计至取回预测数组，训练包含反向传播、参数更新和同步。两端各测一次，未控制系统后台负载。结果只适用于这台 CPU 和上述设置，不能用来推断 L4 上的速度差异。

## 怎样复跑

如只需核对公开记录，安装 NumPy 后在仓库根目录运行 `python verify_scale.py`，可复核训练顺序、逐批日志、保存与重载指纹、自举区间和配对计数，不需要 GPU。

下面是完整训练和验证的 Linux 命令。[Colab 笔记本](colab_refcoco.ipynb)演示了完整环境配置。主解释器 `python` 使用 PyTorch 2.14.1 与 CUDA 13.0，Jittor 1.3.11.0 进程单独使用 Python 3.11、CUDA 12.2、cuDNN 8 和 g++ 12。按[云端环境和脚本](docs/scale.md)配置依赖，先把 `JT` 设为计图解释器的绝对路径，并为它配置工具链。完整流程需下载 18,494 张图，建议预留 60 GB 临时空间。Colab 会消耗计算单元。

```bash
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 NVIDIA_TF32_OVERRIDE=0
# 检查作者实现、获取共享权重和标注，转换固定位置表
python prepare.py
python reference.py
python scale_data.py --train 16994 --val 1500 --workers 12
python scale_pack.py --size 448 --train 16994 --val 1500

# 两边先跑作者原权重，再独立训练，重新读回各自的参数
python scale_run.py torch base --cuda --batch 12
"$JT" scale_run.py jittor base --cuda --batch 8
"$JT" scale_run.py jittor train --cuda --batch 4 --lr 1e-6
"$JT" scale_run.py jittor tuned --cuda --batch 8
python scale_run.py torch train --cuda --batch 4 --lr 1e-6
python scale_run.py torch tuned --cuda --batch 12

# 在原图尺寸统一计分，复核像素和配对结果
python scale_eval.py
python scale_alignment.py
python verify_scale.py --folder ../work/scale/full/evidence --predictions ../work/scale/full --write-pairs
python scale_figures.py --folder ../work/scale/full/evidence
```

上面按顺序执行以减少资源竞争。外部显存采样另行记录，运行命令本身不生成 `gpu.csv`。

## 复现斑马演示

[照片](results/zebras/zebras.jpg)和预测图随仓库提供。照片来自 safaritravelplus 的 [Zebras In The Wild](https://commons.wikimedia.org/wiki/File:Zebras_In_The_Wild.jpg)（[CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/)，960 × 540）。两次推理都使用作者发布的 RefCOCO 权重。准备好权重和 Jittor 环境后，运行下面的命令可以重建[左侧掩码](results/zebras/mask_01.png)、[右侧掩码](results/zebras/mask_02.png)和对照图。

```bash
"$JT" predict.py --image results/zebras/zebras.jpg --text "zebra on left" "right zebra" --size 448 --out ../work/zebra-demo
```

## 小样本训练记录

[早期本机调试](results/REPORT.md)和[两组重置实验](docs/reset.md)单独留档。重置实验的训练集和验证集各有 16 张不同的图、32 句描述，结果不计入完整验证成绩。

- **只重置最后的文字投影层**，其余参数固定为作者训练好的值。两端的平均训练损失 BCE 都从第 1 轮的 0.2991 降到第 4 轮的 0.0884，验证 mIoU 从训练前的 14.55% 升至 61.31%。这说明该层能利用已有特征重新学会选择目标。[逐轮记录](results/reset/projector/summary.json)
- **重置全部任务模块**，保留预训练主干。4 轮后，Jittor 在 32 句验证描述中给出了 32 份空预测，PyTorch 给出了 31 份。这个设置未学出有效分割。[逐句记录](results/reset/overlap.csv)

## 引用与许可

Jiaqi Huang, Zunnan Xu, Ting Liu, Yong Liu, Haonan Han, Kehong Yuan, Xiu Li. [Densely Connected Parameter-Efficient Tuning for Referring Image Segmentation](https://ojs.aaai.org/index.php/AAAI/article/view/32380). AAAI 2025, 39(4), 3653–3661.

本项目为独立的 Jittor 复现，代码按 [MIT 许可证](LICENSE)发布，保留[作者代码](https://github.com/jiaqihuang01/DETRIS/tree/c94b1e1e5253f51eb3a924fe944a455ffe1d75d6)的版权声明。上游模型、RefCOCO 标注和 [COCO 原始照片](https://cocodataset.org/#termsofuse)沿用各自的使用条件。仓库未附带模型权重、完整数据集或 COCO 原始照片。离线演示单独使用上文注明来源的 CC0 照片。
