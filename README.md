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

## CPU 小样本实验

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

## 如何复跑

跑完整验证或整轮继续训练，请用 [GPU 复跑指南](docs/scale.md)中的下载、训练、测试与计分脚本。下文演示 CPU 小样本流程。

### 1. 先核对仓库里的结果

仅需 Python 3.10 以上和 NumPy。离线核验会检查划分、样本顺序、训练日志、梯度与更新统计、两端预测值和逐句指标，不运行模型。

```bash
git clone https://github.com/Tabris-Ayanami/DETRIS-Jittor.git
cd DETRIS-Jittor
python -m pip install numpy
python verify_scale.py
python verify.py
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

数据准备和权重转换完成后，直接在 Jittor 环境运行。省略 `--image` 和 `--text` 可复现 “zebra on left” 与 “right zebra” 这组例子。输出在 `../work/demo/`，每个描述对应一张原图大小的掩码和一个原始分数数组。

```bash
"$JT" predict.py
"$JT" predict.py --image /path/to/photo.jpg --text "cat on top" "black cat under sink"
```

## 引用与许可

Jiaqi Huang, Zunnan Xu, Ting Liu, Yong Liu, Haonan Han, Kehong Yuan, Xiu Li. [Densely Connected Parameter-Efficient Tuning for Referring Image Segmentation](https://ojs.aaai.org/index.php/AAAI/article/view/32380). AAAI 2025, 39(4), 3653–3661.

本项目为独立的 Jittor 复现，代码按 [MIT 许可证](LICENSE)发布，保留[作者代码](https://github.com/jiaqihuang01/DETRIS/tree/c94b1e1e5253f51eb3a924fe944a455ffe1d75d6)的版权声明。上游模型、RefCOCO 标注和 [COCO 原始照片](https://cocodataset.org/#termsofuse)沿用各自的使用条件。仓库不附带模型权重、完整数据集或原始照片。
