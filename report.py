"""Create a human-readable index from a completed run, with links to the raw evidence."""

from paths import WORK, read

LABEL = {
    "224_base": "224 原权重",
    "224_tuned": "224 微调后",
    "448_base": "448 原权重",
    "448_tuned": "448 微调后",
    "224_no_ta": "224 关闭文字适配器",
    "224_no_da": "224 关闭视觉适配器",
    "224_neither": "224 同时关闭两者",
}


def render(dest):
    s = read(dest / "summary.json")
    lines = [
        "# 实验记录",
        "",
        (
            "所有分数均来自同一组 RefCOCO 验证子集，共 16 张图、32 条指代表达。每行使用相同输入和共同的后处理。"
            "原权重来自作者在 RefCOCO 上训练的 DETRIS-B。微调实验从各自的原始权重独立开始。"
        ),
        "",
        "[完整指标](summary.json) · [样本与图片哈希](manifest.json)",
        "",
        "## 分割与配对结果",
        "",
        (
            "各设置第一行是 PyTorch，第二行是 Jittor。交叉 mIoU 用同图的另一个目标计分。"
            "双命中要求两句都超过 0.5，双偏好要求两句都更接近自己指向的目标。"
        ),
        "",
        "| 设置与逐条记录 | 框架 | mIoU | oIoU | Pr@50 | Pr@70 | Pr@90 | 双命中 | 双偏好 | 交叉 mIoU |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, result in s["validation"].items():
        for f in ("torch", "jittor"):
            m = result[f]
            lines.append(
                f"| [{LABEL[name]}]({name}.csv) | {f} | {m['miou']:.5%} | {m['oiou']:.5%} | "
                f"{m['pr50']:.3%} | {m['pr70']:.3%} | {m['pr90']:.3%} | "
                f"{m['two_hits']}/16 | {m['both_prefer_own']}/16 | {m['swapped_miou']:.4%} |"
            )
    lines += [
        "",
        "## 模型输出",
        "",
        (
            "每个压缩包保存 64 个 FP32 数组。键由框架和样本编号组成，例如 `jittor_val_198`。"
            "在参考环境运行 `python verify.py --rescore` 可按标注重新生成掩码并核对计分。"
        ),
        "",
        "| 设置与原始 logits | 两端 mIoU 差（百分点） | 最大逐句 IoU 差 | logits 平均绝对差 | 像素分歧数 |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, m in s["validation"].items():
        gap = abs(m["torch"]["miou"] - m["jittor"]["miou"]) * 100
        lines.append(
            f"| [{LABEL[name]}]({name}_logits.npz) | {gap:.7f} | {m['max_iou_gap']:.3e} | "
            f"{m['mean_logit_mae']:.3e} | {m['disagree']} / {m['pixels']:,} |"
        )
    lines += [
        "",
        "## 梯度与参数",
        "",
        "首步在 8 个位置独立比较梯度。更新余弦在全部更新参数的增量上计算。每个尺寸各用一张训练样本做逐层对齐，详细数值见 summary.json 的 layers 字段。",
        "",
        "| 输入与曲线 | 步数 | 平均 BCE 差 | 最大 BCE 差 | 最小梯度余弦 | 全体更新余弦 | 更新相对 L2 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for size, t in s["train"].items():
        lines.append(
            f"| [{size}]({size}_loss.png) | {t['steps']} | {t['mean_loss_gap']:.3e} | "
            f"[{t['max_loss_gap']:.3e}]({size}_loss.csv) | "
            f"[{t['min_gradient_cos']:.11f}]({size}_gradients.csv) | "
            f"[{t['delta_cos']:.9f}]({size}_updates.csv) | {t['delta_rel_l2']:.3e} |"
        )
    lines += [
        "",
        "## 性能日志",
        "",
        (
            "CPU 单样本，前两步不参与稳态指标。吞吐量用其余样本数除以累计秒数。"
            "计时包含张量构建与计算，训练另含反向和 Adam 更新。测试计时包含输出转 NumPy，不含文件读写和掩码后处理。"
            "首次耗时会受编译缓存、梯度拷贝等因素影响。内存为整个进程的峰值，Windows 使用 peak working set，Linux 使用 ru_maxrss。"
            "两套操作系统和底层库不同，个别训练步与验证脚本同时运行。这里记录本机实际开销，不能解释为框架性能排名。"
        ),
        "",
        "| 尺寸 | 阶段 | 框架与逐步日志 | 首步（秒） | 稳态中位数（秒） | 吞吐（样本/秒） | 进程峰值（MiB） |",
        "|---:|---|---|---:|---:|---:|---:|",
    ]
    for size in ("224", "448"):
        for stage in ("train", "base", "tuned"):
            rec = s["train"][size] if stage == "train" else s["validation"][size + "_" + stage]
            stage_label = {"train": "微调", "base": "原权重推理", "tuned": "微调后推理"}[stage]
            for f, p in rec["profiles"].items():
                lines.append(
                    f"| {size} | {stage_label} | [{f}]({size}_{stage}_{f}.jsonl) | "
                    f"{p['first_seconds']:.3f} | {p['median_seconds_after_2']:.3f} | "
                    f"{p['samples_per_second_after_2']:.3f} | {p['peak_process_mib']:.1f} |"
                )
    lines += [
        "",
        "## 诊断图",
        "",
        "[分辨率对照](resolution.png) · [逐图配对](pairs.png) · [较好的一组](best_pair.png) · [较难的一组](hard_pair.png)",
        "",
    ]
    (dest / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    render(WORK / "report")
