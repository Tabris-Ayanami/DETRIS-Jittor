# 在 GPU 上复跑 RefCOCO 实验

[打开 Colab 笔记本](https://colab.research.google.com/github/Tabris-Ayanami/DETRIS-Jittor/blob/main/colab_refcoco.ipynb) · [查看笔记本源文件](../colab_refcoco.ipynb) · [查看完整验证结果](../results/scale/REPORT.md)

## 先看结果，约几秒

已经克隆本仓库且安装了 NumPy 时，进入代码目录运行以下命令。没有 GPU 也能运行。

```bash
python verify_scale.py
```

程序会检查逐批日志的 SHA-256、批次数和顺序，按每条描述的交集和并集重新算分，复核配对结果和按图像重采样的区间。只校验汇总与记录是否一致。想从原始标注重算，需要用下方的模型执行流程产生预测轮廓。

## 在 Colab 上运行

1. 在新 GPU 运行时中打开笔记本。本次实测 L4 约有 22.5 GB 显存。完整运行需数小时，会使用计算单元。先检查余额与使用率。若只检查能否跑通，将第一格的 `FULL` 设为 `False`。这样会各准备 24 张训练和验证图片，每个阶段只用前 8 个样本。
2. 从上到下执行。Colab 自带 PyTorch 和 CUDA 13。Jittor 使用独立 Python 3.11、g++ 12 和 [计图官方提供的 CUDA 12.2 与 cuDNN 8](https://cg.cs.tsinghua.edu.cn/jittor/assets/cuda12.2_cudnn8_linux.tgz)。归档 SHA-256 已写入笔记本。只向 Jittor 子进程传递编译器及库路径。临时空间建议留 60 GB，包含归档、编译工具、原图、数组和预测文件。
3. 完整模式下载 18,494 张图。已有图片会检查后复用，失败会报出文件名。下载中断可重跑下载步骤。首次编译时静候几分钟。若显存不足，先分别执行各阶段，再同时降低两个框架的训练批大小并记录这一改动。
4. 结束时下载压缩包，确认本地大小与 SHA-256，再释放运行时。笔记本不挂载私人网盘。运行时删除后未导出的文件会丢失。每 500 次更新写出的 `latest.npz` 只含参数，不包含 Adam 的历史状态。

仓库中的笔记本按顺序执行，末尾生成对齐统计和曲线。发布的实验曾在同一张卡上同时运行两个独立进程，并从外部记录显存，便于监控进度。复跑时各阶段的具体用时会变化，笔记本保留逐批计时，但不自动生成外部监控的 `gpu.csv`。

## 独立 Linux 环境的执行顺序

按[环境说明](environment.md)准备两个解释器。此处假定 `python` 能调用 PyTorch、OpenCV、PyArrow 和 pycocotools，`$JT` 指向能使用 CUDA 的 Jittor 解释器。两边使用相同源码与上一级目录。下列命令按阶段串行执行，便于小显存环境复跑。

```bash
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 NVIDIA_TF32_OVERRIDE=0
python prepare.py
python reference.py
python scale_data.py --train 16994 --val 1500 --workers 12
python scale_pack.py --size 448 --train 16994 --val 1500
python scale_run.py torch base --cuda --batch 12
"$JT" scale_run.py jittor base --cuda --batch 8
python scale_eval.py --conditions torch_base jittor_base
python verify_scale.py --folder ../work/scale/full/evidence --predictions ../work/scale/full --write-pairs
```

下面两次训练都从作者原权重开始。按相同顺序选择图片和文字，各自更新、保存和重载参数。最后一次评分同时处理四种条件。

```bash
"$JT" scale_run.py jittor train --cuda --batch 4 --lr 1e-6
"$JT" scale_run.py jittor tuned --cuda --batch 8
python scale_run.py torch train --cuda --batch 4 --lr 1e-6
python scale_run.py torch tuned --cuda --batch 12
python scale_eval.py
python scale_alignment.py
python verify_scale.py --folder ../work/scale/full/evidence --predictions ../work/scale/full --write-pairs
python scale_figures.py --folder ../work/scale/full/evidence
```

图表使用 Matplotlib。合并结果保存在 `../work/scale/full/evidence/`。如果此前只评分了原权重，已有的配对表属于两种条件，需要用 `--write-pairs` 根据此次的四种条件重建。为避免覆盖同一阶段的旧结果，可给该实验中所有 `scale_run.py` 和 `scale_eval.py` 命令指定相同的新 `--run`，并相应修改核验目录。

## 数据与实现细节

- [下载脚本](../scale_data.py)用锁定版本的 RefCOCO train 和 validation 标注，检查两边图像编号无交集。按图像编号和划分的 SHA-256 排序，未用模型结果选图。原始 JPEG 清单按 LF 换行后的 SHA-256 为 `f93ea555328a7dfa1df0595e54b6d801a329aa4a5faff89427eba24cedcf8405`。
- [打包脚本](../scale_pack.py)按图像缓存 RGB 字节数组，按目标保存掩码。训练集 16,994 张图对应 42,404 个目标和 120,624 句描述。[作者的训练数据类](https://github.com/jiaqihuang01/DETRIS/blob/c94b1e1e5253f51eb3a924fe944a455ffe1d75d6/utils/dataset.py)每轮为每个目标抽一句。本实验以固定哈希选择这一句，先遍历每张图的首个目标，再处理其余目标。验证集每句都参与评分。图像缩放和词元编码与小实验共享代码。
- [批量训练脚本](../scale_run.py)在一个进程中只使用一个框架。[Jittor 模型](../detris_jt.py)将注意力的头数与批量维合并，分割头用分组卷积给每个样本应用自己的文本卷积核。[批量检查脚本](../check_batch.py)将同一模型分别单张推理、两张一起推理，核对数值差异。
- 训练更新两侧适配器和分割头的 25,518,129 个参数。固定主干和 BatchNorm 统计，禁用 dropout。采用 Adam、FP32、学习率 10⁻⁶，每批 4 个样本，一轮共 10,601 步。训练从作者的任务权重继续，和论文在预训练骨干上采用的 50 轮训练日程有区别。
- [统一评分](../scale_eval.py)执行 sigmoid、双三次插值、逆仿射变换及 0.35 阈值判定。[复核脚本](../verify_scale.py)独立读取原始标注与按位压缩的预测。新实验使用 Colab 的 OpenCV 4.14.0，小实验用本机 OpenCV 5.1.0。两个版本在部分图像插值结果上有差异。每组对照的两个框架始终共用同一份处理后的图像、目标和文本。
