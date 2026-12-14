# CPU 小样本环境与复跑

完整 RefCOCO 验证和 GPU 训练使用[独立的 Colab 环境与命令](scale.md)。以下记录针对本机 CPU 实验。

同一台笔记本的两套独立解释器共用工作目录。Windows 负责下载、转换、作者基准和离线评分，WSL2 只运行 Jittor。也可以在一台 Linux 机器上准备两个虚拟环境。第一次运行需要联网下载依赖、源码、权重、标注和照片。

## 实测环境

| 组件 | 作者基准与评分 | Jittor |
| --- | --- | --- |
| 操作系统 | Windows 11 | WSL2 Ubuntu 22.04 |
| 硬件 | Core i9-13980HX，主机 32 GB 内存 | 同机，WSL 可用约 15.4 GiB |
| Python | 3.12.6 | 3.10.12 |
| 计算框架 | torch 2.15.0+cpu | jittor 1.3.11.0 |
| 数值库 | numpy 2.5.4 | numpy 1.26.4，scipy 1.11.4 |
| 编译与执行 | FP32，torch 线程数 8 | g++ 11.4.0，oneDNN 2.2.0，OMP 8 线程 |
| 图像 | opencv-python-headless 5.1.0.95，pycocotools 2.0.11 | 训练和测试读取已处理数组。独立 JPEG 推理测试过 OpenCV 4.11.0.86 和 5.1.0.95 |
| 其他 | pyarrow 26.0.1，matplotlib 3.11.2，psutil 7.2.2，loguru 0.8.0，fvcore 0.1.5.post20221221，requests 2.32.4，ftfy 6.3.1，regex 2026.12.10 | Pillow 10.4.0，原图推理另用 ftfy 6.3.1 和 regex 2024.11.6 |

这组小实验只使用 CPU，单张图像逐步处理。另在 [Colab L4](../results/scale/REPORT.md) 上用多图批处理跑完一轮训练并复测。表中版本来自本机运行，requirements 文件给出安装范围。不同 BLAS、OpenCV 和框架版本可能带来末位差异。

**复跑时注意图像插值版本。** 正式训练、测试和重计分由参考环境统一处理图像，固定 OpenCV 5.1.0.95。独立的 `predict.py` 需要在 Jittor 环境直接读图。为兼容 NumPy 1.26，默认安装 OpenCV 4.11。实际对照中，两个版本解码同一张斑马照片得到的 RGB 完全相同，仿射缩放后的部分像素有差异。使用隔离的 5.1.0.95 包做附加检查时，两句预测的 logits 都与正式 Jittor 测试逐值一致。若需逐像素核对已发布结果，请用参考环境的 `verify.py --rescore`。

## 文件布局

在有写权限的空父目录里克隆项目。请保留仓库与旁边两个目录的相对关系。

```text
parent/
  DETRIS-Jittor/             本项目，results/ 保存发布时的实验快照
  research/upstream/         prepare.py 获取的作者源码，固定到一次提交
  work/
    assets/                  原始权重、标注、JPEG 和转换后的权重
    manifest.json            实际使用的样本、文本、图片哈希
    224/  448/               输入、位置表、检查点激活及双框架输出
    report/                  本次复跑生成的指标、图表、日志和输出
    gallery/                 16 组带原始图片的本地诊断图
    demo/                    独立推理的二值掩码、logits 和描述
```

输入资源下载约 0.74 GB，不含依赖和克隆的源码。建议预留至少 5 GB 本地可用空间，方便保留输入、训练后参数和编译缓存。默认下载不需要 Hugging Face 登录令牌。

## 安装

在参考端的仓库根目录创建虚拟环境。Windows PowerShell 下执行以下命令。

```powershell
py -3.12 -m venv ..\.venv-ref
$ref = (Resolve-Path ..\.venv-ref\Scripts\python.exe).Path
& $ref -m pip install torch --index-url https://download.pytorch.org/whl/cpu
& $ref -m pip install -r requirements-reference.txt
& $ref -m unittest discover -s tests -v
```

Linux 或 WSL2 需要 Git、g++ 和 Python 3.10 的 venv 支持。在 Linux 终端进入同一仓库目录后运行。Jittor 会生成本机 C++ 算子，首次导入和首次反向传播会额外耗时。

```bash
python3.10 -m venv "$HOME/.venvs/detris-jt"
JT="$HOME/.venvs/detris-jt/bin/python"
"$JT" -m pip install "setuptools==70.3.0" wheel
"$JT" -m pip install -r requirements-jittor.txt
OMP_NUM_THREADS=8 "$JT" -c 'import jittor as jt; print(jt.__version__, jt.flags.use_cuda)'
```

Linux 原生双环境的参考端可用 Python 3.12 建一个单独的 venv，并在其中执行上面的两条 pip 安装命令。下面的 `python` 都指参考端的解释器，`$JT` 指另一套 Jittor 解释器。

## 一键运行

Windows 端能直接从 PowerShell 调用 WSL。下面的命令从 Linux 主目录获取实际解释器路径。

```powershell
$jt = (wsl.exe -d Ubuntu-22.04 -- bash -lc 'echo "$HOME/.venvs/detris-jt/bin/python"').Trim()
& $ref workflow.py smoke --wsl Ubuntu-22.04 --jt-python $jt
& $ref workflow.py full  --wsl Ubuntu-22.04 --jt-python $jt
& $ref workflow.py demo  --wsl Ubuntu-22.04 --jt-python $jt
```

原生 Linux 下运行相同流程。

```bash
python workflow.py smoke --jt-python "$JT"
python workflow.py full --jt-python "$JT"
python workflow.py demo --jt-python "$JT"
```

- `smoke` 进行下载与转换、224 逐层检查、两端各训练一步、重载各自的新参数并比较一个验证样本。它写入 `work/224/smoke`，不覆盖正式训练日志。
- `full` 重建默认样本和位置表，完成两套分辨率的训练、微调前后测试及 224 下的三组适配器对照，最后从 logits 重算掩码并校验结果。它覆盖 `work` 中同名的实验输出，保留仓库里的发布快照。
- `demo` 需要已转换的权重，默认对同一张斑马图运行两条描述，输出原图大小的单通道 PNG。可先运行 `smoke`。

如果使用其他数据量，`prepare.py --train N --val M` 的单位都是图片，每张两条表达。请单独保留这次输出。发布结果的核验器按默认的 8 张与 16 张设计。单独测试可用 `run.py ... --run new_name` 隔离输出，`evaluate.py` 默认为 `experiment`。

## 常见问题

- 源码校验失败时，检查 `git -C ../research/upstream rev-parse HEAD` 和未提交修改。脚本不会重置已有源码。
- 下载中断后可重跑 `prepare.py`。已有权重和标注按 SHA-256 检查，临时文件以 `.part` 结尾。若公共数据站暂不可用，可以先运行 `python verify.py` 检查随仓库提供的证据。
- 只训练或测试准备好的输入时，Jittor 环境无需 PyTorch、pyarrow 或 pycocotools。直接读 JPEG 的 `predict.py` 另需 OpenCV、ftfy、regex 和作者的分词词表。
- 参考端若缺少 `fvcore` 或 `loguru`，请在运行 `reference.py` 的解释器中安装参考端依赖。两个环境不会共享 pip 包。
- WSL 访问挂载盘时读取权重有额外开销。计时从准备好输入后开始，Jittor 等待同步完成。首次编译、CPU 降频和后台负载都会影响时延。
