# DETRIS-B · Jittor 指代图像分割

一张图里有两只猫。把描述从 “cat on top” 换成 “black cat under sink”，模型能跟着换目标吗？

这里用 [Jittor](https://github.com/Jittor/jittor) 实现了 [DETRIS（AAAI 2025）](https://ojs.aaai.org/index.php/AAAI/article/download/32380/34535) 的 B 版，并与[作者的 PyTorch 实现](https://github.com/jiaqihuang01/DETRIS)比较。两个编码器、适配器、解码器和分割头均在 Jittor 内运行。**使用作者发布的 RefCOCO 权重，完整验证集上两个框架都得到 76.04% mIoU。** 论文表 1 报告 76.0%。

[完整验证与性能日志](results/scale/REPORT.md) · [Colab 复跑](https://colab.research.google.com/github/Tabris-Ayanami/DETRIS-Jittor/blob/main/colab_refcoco.ipynb) · [GPU 环境和命令](docs/scale.md) · [论文与代码对应](docs/method.md) · [CPU 逐步对齐](results/REPORT.md)

## RefCOCO 整轮微调和完整验证

在 Colab L4 上从作者发布的权重继续训练。**训练覆盖全部 16,994 张图和 42,404 个标注目标。** 每轮每个目标选一句话，按固定规则从 120,624 句描述中选 42,404 句。Jittor 和 PyTorch 按相同顺序各自训练 10,601 步，每批 4 个样本。两侧适配器和分割头参与训练，共 25,518,129 个参数。保留了[训练样本编号](results/scale/jittor_train_ids.csv)、[两边的损失曲线](results/scale/training.png)、[首步梯度](results/scale/first_gradients.json)和[参数更新统计](results/scale/updates.json)。

用 448×448 输入覆盖官方验证划分的 **1,500 张图片、3,811 个目标和 10,834 条描述**。两个框架对同一张图和同一句话分别预测目标轮廓，再映射回原图打分。

| 条件 | PyTorch mIoU | Jittor mIoU | Jittor oIoU | 两边完全相同的轮廓 |
| --- | ---: | ---: | ---: | ---: |
| 作者发布的权重 | 76.036267% | 76.036267% | 74.269801% | 10,672 / 10,834 |
| 各自继续训练一轮 | 76.043068% | 76.043024% | 74.228726% | 7,136 / 10,834 |

逐句平均的 mIoU 衡量模型涂出的区域与人工标注的重叠程度。在累计 31.16 亿个像素位置中，原权重下两框架相差 180 个，各自微调一轮后相差 8,501 个。微调后的 mIoU 只差 0.000044 个百分点。用 NumPy 运行 `python verify_scale.py` 可从[逐句计数](results/scale/val.csv)核对[汇总及置信区间](results/scale/scores.json)。

**继续训练后精度基本持平。** Jittor mIoU 变化为 +0.0068 个百分点，按图片配对重采样的 95% 区间为 −0.0616 至 +0.0737 个百分点，包含零。原权重已在这个任务上充分训练。这里复现了官方权重的评测和整轮继续训练，未重跑论文的 50 轮训练日程。

**同图换描述的检验**　1,405 张图包含一对不同的同类目标。给每个目标各选一句描述，使用原权重时，1,128 张图两句都找对了，另有 237 张只找到一个，40 张两个都没找到。把两句对应的人工标注互换，mIoU 从 76.51% 降到 3.50%。[查看取样规则和失败统计](results/scale/REPORT.md)。

![完整验证结果与双目标测试](results/scale/validation.png)

### 逐步训练日志与损失曲线

两个进程各自执行反向传播和 Adam 更新。下表节选相同步数的日志，保留八位小数，完整记录见 [PyTorch](results/scale/torch_train_steps.csv) 与 [Jittor](results/scale/jittor_train_steps.csv)。

| 步数 | PyTorch BCE | Jittor BCE |
| ---: | ---: | ---: |
| 1 | 0.01711789 | 0.01711756 |
| 6,084 | 0.09874327 | 0.09878828 |
| 10,601 | 0.02146772 | 0.02146651 |

![10,601 步续训的双框架损失与逐步绝对差](results/scale/training.png)

整轮平均绝对差为 7.13 × 10⁻⁷。第 6,084 步是单步差的最大值，约 4.50 × 10⁻⁵。[对齐统计](results/scale/alignment.json)与[梯度记录](results/scale/first_gradients.json)用于比较训练过程。微调前后效果请看相同验证集。

### Colab L4 性能日志

训练阶段每批 4 个样本，共 10,601 步。表中的首批计时含首批计算、可能的即时编译与梯度抽查。单批中位数跳过前两批。

| 框架与训练记录 | 首批 | 单批中位数 | 整轮 | 进程显存采样最大值 |
| --- | ---: | ---: | ---: | ---: |
| [PyTorch 2.14.1](results/scale/torch_train_profile.json) | 3.71 秒 | 0.630 秒 | 7,355.11 秒 | 7,870 MiB |
| [Jittor 1.3.11.0](results/scale/jittor_train_profile.json) | 126.83 秒 | 0.601 秒 | 6,693.95 秒 | 11,590 MiB |

[显存记录](results/scale/gpu.csv)约每 5 秒采样，可能漏掉短时峰值。监测到的 3,720 MiB 差额可能包含中间张量、已预留空间及其他运行时开销。现有数据无法拆分其来源。两个进程曾共用一张卡，重载验证的批量也不同，PyTorch 每批 12 个样本、Jittor 每批 8 个，分别用时 [660.31 秒](results/scale/torch_tuned_profile.json)和 [1,285.57 秒](results/scale/jittor_tuned_profile.json)。这些时间仅反映本次运行条件。

### 从数据准备到 GPU 训练、验证与核验

在 Linux 仓库根目录运行。[Colab 笔记本](colab_refcoco.ipynb)演示了完整环境配置。主解释器 `python` 使用 PyTorch 2.14.1 与 CUDA 13.0，Jittor 1.3.11.0 进程单独使用 Python 3.11、CUDA 12.2、cuDNN 8 和 g++ 12。按[环境说明](docs/environment.md)安装依赖，先把 `JT` 设为计图解释器的绝对路径，并为它配置工具链。完整流程需下载 18,494 张图，建议预留 60 GB 临时空间。Colab 会消耗计算单元。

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

上面按顺序执行以减少资源竞争。外部显存采样另行记录，运行命令本身不生成 `gpu.csv`。仅核对公开日志可在安装 NumPy 后运行 `python verify_scale.py`。

## 补充实验　未训练的参数能否学出选区

训练与验证各 16 张不同的照片、32 句描述。两种条件各自固定起点，在相同的样本顺序上分别运行 PyTorch 与 Jittor。输入 224 × 224，Adam 学习率 10⁻⁴，每批 1 句，4 轮共 128 步。所有验证描述均计分，固定阈值 0.35。两组实验都保留主干，不能与上面的 10,834 句完整验证直接比较。

| 重新初始化并训练的部分 | 框架 | 第一轮至第四轮平均 BCE | 初始验证 mIoU | 末轮验证 mIoU | 最终空掩码 |
| --- | --- | ---: | ---: | ---: | ---: |
| 全部适配器和分割头 | PyTorch | 0.4997 → 0.2859 | 10.64% | 0.87% | 31 / 32 |
| 全部适配器和分割头 | Jittor | 0.5005 → 0.3101 | 10.64% | 0.00% | 32 / 32 |
| 仅最后的文字投影层 | PyTorch | 0.2991 → 0.0884 | 14.55% | 61.31% | 0 / 32 |
| 仅最后的文字投影层 | Jittor | 0.2991 → 0.0884 | 14.55% | 61.31% | 0 / 32 |

**全部重置的四轮训练失败了。** 损失下降时模型仍可能大量选择背景，双框架逐步损失平均绝对差为 0.04225。观察到这个结果后，增加一组只重置 `proj.txt` 的对照。保留已有的任务特征时，两个框架都能重新学习从句向量生成卷积核，逐步损失平均绝对差为 1.57 × 10⁻⁷。两组同时改变了重置范围和参与优化的参数，无法把差异归因于某一个模块。

| 重置全部任务模块 | 只重置文字投影层 |
| --- | --- |
| ![全部重置的平均损失](results/reset/epochs.png) | ![仅重置投影层的平均损失](results/reset/projector/epochs.png) |
| ![前后对照，出现空选区](results/reset/masks.png) | ![前后对照，保留任务特征](results/reset/projector/masks.png) |

两组均展示按编号顺序取出的首对训练和验证样本。列依次为标注、两框架初始预测、两框架末轮预测。运行 `python reset_report.py` 可离线检查[全部重置](results/reset/summary.json)与[仅投影层](results/reset/projector/summary.json)的损失、交并像素、样本顺序及计时汇总。[复跑命令、限制与逐句记录](docs/reset.md)。

### 同机 CPU 计时

采用全部任务模块重置条件。在同一台 WSL2 Ubuntu 22.04 中固定相同的 8 个逻辑处理器，两个进程先后执行。每批 1 句，先将数据放入内存。推理计至结果转回 NumPy，训练包含反向传播、参数更新与同步。两项均跳过前 3 批，统计第 4–53 批。峰值为截至训练结束的进程最大常驻内存，包含加载与初始验证。

| 框架 | 推理中位数 | 训练首步 | 训练中位数 | 50 步训练累计 | 128 步训练累计 | 进程内存峰值 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [PyTorch 2.8.0+cpu](results/reset/torch_profile.json) | [0.346 秒](results/reset/torch_before.csv) | 0.934 秒 | [0.873 秒](results/reset/torch_train.csv) | 44.35 秒 | 111.50 秒 | 1,762.4 MiB |
| [Jittor 1.3.11.0](results/reset/jittor_profile.json) | [0.688 秒](results/reset/jittor_before.csv) | 6.190 秒 | [3.388 秒](results/reset/jittor_train.csv) | 170.58 秒 | 442.57 秒 | 1,637.7 MiB |

这些 CPU 数据来自单次顺序运行，系统仍可能有后台负载。无法用它们解释 GPU 显存差异。

## 同一张照片，换一句话试试

**离线演示**　左图输入 “zebra on left”，右图输入 “right zebra”。绿色表示 Jittor 在同一张照片上选中的像素。两次推理都用作者的 RefCOCO 权重，输入边长 448。关注两匹斑马的头部和脖子相接的地方。

![两次真实预测，左图选中左边的斑马，右图选中右边的斑马](results/zebras/pair.png)

[照片](results/zebras/zebras.jpg)和预测图随仓库提供。照片来自 safaritravelplus 的 [Zebras In The Wild](https://commons.wikimedia.org/wiki/File:Zebras_In_The_Wild.jpg)（[CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/)，960 × 540）。这张照片没有配套的人工标注，只演示描述怎样改变选区，不参与 RefCOCO 计分。准备好权重和 Jittor 环境后，运行下面的命令可以重建[左侧掩码](results/zebras/mask_01.png)、[右侧掩码](results/zebras/mask_02.png)和对照图。

```bash
"$JT" predict.py --image results/zebras/zebras.jpg --text "zebra on left" "right zebra" --size 448 --out ../work/zebra-demo
```

**有标注的双框架比较**　下面是 [COCO 图 575461（在线查看原图）](https://s3.amazonaws.com/images.cocodataset.org/train2014/COCO_train2014_000000575461.jpg) 的人工标注与两套预测。对最初的 16 张配对验证图，先取每张图两句中较低的 IoU，再选这个值最高的一张。两句的 IoU 分别为 0.962 和 0.958。另见[选错人的反例](results/hard_pair.png)。

![两条描述对应的人工标注、PyTorch 和 Jittor 预测与像素差异](results/best_pair.png)

## 原权重 CPU 小样本实验

为了逐步核对梯度、参数更新与不同输入分辨率的影响，另保留最初的小规模实验。该实验和完整验证都从作者已在 RefCOCO 上训练过的模型开始。下图来自小实验。

![同图两句的分辨率实验。上排要求找上面的猫，下排要求找水槽下的黑猫。](results/resolution.png)

以左列标注为准，224 输入时模型把两句话都指向了下方的猫。换成论文的 448 输入后，上方目标的 IoU 从 0 升到 0.806。这是跑完后按增幅选出的个例。其余图片可在[全部 16 组配对结果](results/pairs.png)中查看。

### 小样本结果

按原始 RefCOCO 划分，训练用 **8 张图、16 句**，验证用 **16 张图、32 句**。每图选同类别的两个实例，各取一句，按 ref_id 固定选择顺序。两个集合的图片互不重叠。所有行都用同一批验证样本。

| 模型与逐句记录 | PyTorch mIoU | Jittor mIoU | Jittor 双命中 | 两框架分歧像素数 |
| --- | ---: | ---: | ---: | ---: |
| [224 原权重](results/224_base.csv) | 72.41677% | 72.41691% | 12/16 | 4 |
| [224 微调 3 轮](results/224_tuned.csv) | 72.10686% | 72.10689% | 12/16 | 4 |
| [448 原权重](results/448_base.csv) | 84.19001% | 84.18996% | 14/16 | 1 |
| [448 微调 1 轮](results/448_tuned.csv) | 84.18570% | 84.18570% | 14/16 | 0 |

- **两框架是否一致**　每行累计 8,979,840 个原图像素位置，按两框架二值输出的异或计数。448 原权重只有 1 个像素不同。后处理采用相同的插值实现和 0.35 阈值。
- **模型有没有听懂描述**　双命中要求两句各自与目标的 IoU 都超过 0.5。448 原权重下，Jittor 有 30/32 句命中，14/16 张图双命中。把目标交换后 mIoU 降至 1.74%。[这个失败样本](results/hard_pair.png)中，两端都把远处白衣人和另一个人混在一起。框架一致也可能一起答错。
- **微调是否有帮助**　224 的训练损失连续三轮降低，Jittor 验证 mIoU 却下降约 0.31 个百分点。448 微调后下降约 0.004 个百分点，两个框架给出的二值掩码完全相同。训练样本量很小，不能据此推断完整训练的收益。
- **与论文的关系**　[论文表 1](https://ojs.aaai.org/index.php/AAAI/article/download/32380/34535)中的 DETRIS-B 在完整 RefCOCO val 上为 76.0% mIoU。本项目专门抽取同图同类别实例，样本和训练日程均不同，分数不能直接与论文排名比较。

### 训练与数值对齐

以 224 和 448 为两次独立实验。冻结 CLIP 与 DINOv2 的主干，在每侧第 1、3、5、7、9、11 层插入适配器（从 0 开始编号）。更新全部适配器和分割头，共 **25,518,129** 个参数。使用 FP32、batch 1、Adam、学习率 3×10⁻⁶、种子 2026。为逐步比较，固定 BatchNorm 的统计量并关闭 dropout。详见[优化器与梯度对齐](docs/method.md)。

| 输入 | 更新步数 | 逐步 BCE 最大绝对差 | 首步 8 处梯度最小余弦 | 全部参数增量余弦 |
| --- | ---: | ---: | ---: | ---: |
| [224](results/224_loss.png) | 48 | [6.855×10⁻⁷](results/224_loss.csv) | [0.99999999993](results/224_gradients.csv) | [0.999999586](results/224_updates.csv) |
| [448](results/448_loss.png) | 16 | [3.446×10⁻⁷](results/448_loss.csv) | [0.99999987234](results/448_gradients.csv) | [0.999999088](results/448_updates.csv) |

![224 输入的 PyTorch 与 Jittor 损失及逐步误差](results/224_loss.png)

224 下 Jittor 三轮平均 BCE 依次为 0.04494、0.04044、0.03766。第 4、31、44 步的峰值来自同一条训练描述 `train_1`，该样本的损失从 0.269 降至 0.223。两个框架的差值见图中独立的误差曲线。

[PyTorch 训练日志](results/224_train_torch.jsonl) · [Jittor 训练日志](results/224_train_jittor.jsonl) · [448 训练曲线](results/448_loss.png) · [两端的测试日志、首步耗时、吞吐与内存](results/REPORT.md#性能日志)

在本机 CPU 上，224 微调的每步中位耗时为 PyTorch 1.26 秒、Jittor 3.41 秒。448 原权重每句推理分别为 1.42 秒、5.43 秒。统计跳过前两步，包含 Jittor 同步。Windows 和 WSL2 的运行库与后台负载有差异，耗时仅用于估算复跑成本。

### 适配器对照

保留训练好的其余权重，推理时单独或同时关闭两类适配器。224 输入下，Jittor 的 mIoU 从 72.42% 降至[只关文字侧的 62.52%](results/224_no_ta.csv)、[只关视觉侧的 70.62%](results/224_no_da.csv)和[两侧都关的 58.25%](results/224_neither.csv)。双命中从 12/16 降到 6/16。该[对照实验](probe.py)测量现有权重对两条路径的依赖，没有重新训练消融模型。

## 如何核验与复跑 CPU 小样本实验

跑完整验证或整轮继续训练，请用 [GPU 复跑指南](docs/scale.md)中的下载、训练、测试与计分脚本。下文演示 CPU 小样本流程。

### 1. 先核对仓库里的结果

仅需 Python 3.10 以上和 NumPy。离线核验会检查划分、样本顺序、训练日志、梯度与更新统计、两端预测值和逐句指标，不运行模型。

```bash
git clone https://github.com/Tabris-Ayanami/DETRIS-Jittor.git
cd DETRIS-Jittor
python -m pip install numpy
python verify_scale.py
python verify.py
python reset_report.py
```

要从两端保存的原始 logits 重新生成二值掩码并独立核对交并集，请在下述参考环境中运行 `python verify.py --rescore`。首次只下载验证标注，无需模型权重和照片。

### 2. 配置环境并一键运行

实测为 Windows 11 上 Python 3.12、PyTorch 2.15.0+cpu，WSL2 Ubuntu 22.04 上 Python 3.10、Jittor 1.3.11.0、g++ 11.4。全程使用 CPU。按[安装说明](docs/environment.md)分别安装[参考端依赖](requirements-reference.txt)与[Jittor 端依赖](requirements-jittor.txt)。默认下载约 0.74 GB 数据与权重，建议预留 5 GB 磁盘。脚本在仓库旁创建 `research/` 和 `work/`。

以下为原生 Linux 双环境示例。`python` 指参考端，`$JT` 指 Jittor 解释器。Windows 调用 WSL 的完整命令见[一键运行](docs/environment.md#一键运行)。

```bash
JT="$HOME/.venvs/detris-jt/bin/python"
python workflow.py smoke --jt-python "$JT"
python workflow.py full --jt-python "$JT"
```

`smoke` 只跑逐层检查和两端各一次训练、保存、重载、验证。`full` 重建上述全部实验、图表和逐像素核验，结果写到 `../work/report/`。仓库中的 `results/` 始终保留发布版本。

### 3. 单独运行数据准备、训练与测试

下面给出 `full` 的等价分步命令。在仓库根目录运行，已运行完整流程时无需重复。

```bash
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1
python prepare.py
python reference.py
for size in 224 448
do
    epochs=3
    if [ "$size" = 448 ]; then epochs=1; fi
    "$JT" check_layers.py --size "$size"
    python run.py torch train --size "$size" --epochs "$epochs"
    "$JT" run.py jittor train --size "$size" --epochs "$epochs"
    python run.py torch test --size "$size"
    "$JT" run.py jittor test --size "$size"
    python run.py torch test --size "$size" --tuned
    "$JT" run.py jittor test --size "$size" --tuned
done
python probe.py torch --threads 4
"$JT" probe.py jittor --threads 4
python evaluate.py --probes
python verify.py --fresh --rescore
```

- [prepare.py](prepare.py) 获取固定版本的作者源码、[DETRIS-B 权重](https://huggingface.co/thuteam/DETRIS/tree/66c0bb229f860beed8e36b9518a96526616e4731/base)、[RefCOCO 标注](https://huggingface.co/datasets/jxu124/refcoco/tree/9fba8200c5326e996f789191f095bd464ef1d09e)和选中的 COCO 图像，核对 SHA-256 并生成共用输入。
- [reference.py](reference.py) 加载作者原始模块，转换权重和静态位置表。[check_layers.py](check_layers.py) 在每个尺寸比较 10 处激活。诊断用的作者激活不会送入 Jittor 的训练和测试。
- [detris_jt.py](detris_jt.py) 实现模型。[run.py](run.py) 每次只启动一种框架，测试时 `--tuned` 重载该框架自行更新的参数。[evaluate.py](evaluate.py) 从独立保存的输出生成日志汇总、曲线和 16 张含原图的本地对照图。

### 4. 使用自己的图像和描述

数据准备和权重转换完成后，直接在 Jittor 环境运行。省略 `--image` 和 `--text` 时默认使用 RefCOCO 验证图 576581，和上方离线示例用的是两张不同的斑马照片。输出在 `../work/demo/`，每句话会保存掩码、原始分数和绿色选区的半透明叠加图。给两句话时，另存上下文相同的左右对照图 `pair.png`。

```bash
"$JT" predict.py
"$JT" predict.py --image /path/to/photo.jpg --text "cat on top" "black cat under sink"
```

## 引用与许可

Jiaqi Huang, Zunnan Xu, Ting Liu, Yong Liu, Haonan Han, Kehong Yuan, Xiu Li. [Densely Connected Parameter-Efficient Tuning for Referring Image Segmentation](https://ojs.aaai.org/index.php/AAAI/article/view/32380). AAAI 2025, 39(4), 3653–3661.

本项目为独立的 Jittor 复现，代码按 [MIT 许可证](LICENSE)发布，保留[作者代码](https://github.com/jiaqihuang01/DETRIS/tree/c94b1e1e5253f51eb3a924fe944a455ffe1d75d6)的版权声明。上游模型、RefCOCO 标注和 [COCO 原始照片](https://cocodataset.org/#termsofuse)沿用各自的使用条件。仓库未附带模型权重、完整数据集或 COCO 原始照片。离线演示单独使用上文注明来源的 CC0 照片。
