# MiniOneRec 本地推理解码复现

本次使用作者发布的 Industrial checkpoint 和官方 Amazon Industrial_and_Scientific 测试集，在 Apple Silicon 上复现生成式推荐推理。复现对象是 **已训练检查点的约束解码与离线评测**。官方训练流程包含 RQ-VAE、SFT 和 GRPO，硬件说明以仓库为准。[官方仓库](https://github.com/AkaliKong/MiniOneRec) · [论文](https://arxiv.org/abs/2510.24431) · [公开检查点](https://huggingface.co/kkknight/MiniOneRec/tree/main/Industrial_ckpt)

## 实验方法

- 官方仓库版本为 `0cbd94de9ea58c59a6b05d4d1dbda7edf8d5b3b1`。测试集共 4,533 条，分别用种子 42 抽取 128 和 512 条，保存行号以便复核。输入仅使用测试行的历史 SID，目标 SID 只参与评估。
- 用商品目录构建 token 前缀树。每条提示只做一次预填充，搜索扩展时按父 beam 重排 KV Cache，再计算合法前缀的累积对数概率。Beam=50，固定长度 SID 分数按累积对数概率排序。
- 使用 PyTorch 2.15.0、Transformers 4.51.3 和 MPS BF16。抽检的 16 条提示与上游 EvalSidDataset 逐 token 一致。512 条实验中的前两个提示，适配器与 Hugging Face 约束 Beam Search 的 Top 10 排名一致。
- 对照为训练集目标 SID 的全局频次排序，使用同一批抽样测试行和 K 值。HR 与 NDCG 按目标 SID 匹配计算。

## 实测结果

| 固定样本 | 方案 | HR@5 | HR@10 | NDCG@10 | 无效 SID | 解码耗时 |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 128 | 训练集热门 SID | 0.0859 | 0.0938 | 0.0835 | — | — |
| 128 | 官方 checkpoint + 目录约束 | 0.1641 | 0.1875 | 0.1485 | 0 / 6,400 | 32.99 秒 |
| 512 | 训练集热门 SID | 0.0586 | 0.0762 | 0.0629 | — | — |
| 512 | 官方 checkpoint + 目录约束 | 0.1211 | 0.1465 | 0.1093 | 0 / 25,600 | 126.83 秒 |

目录关联 **3,686 件商品和 3,670 个唯一 SID**，15 个 SID 对应多个商品。512 条样本中有 43 条目标属于碰撞 SID。排除这些目标后，469 条无歧义样本的 HR@10 为 0.0959。全样本指标的语义是 **SID 命中**，其中命中碰撞 SID 时无法仅凭 SID 确定具体商品。

两次输出保存在 [128 条结果](results/industrial-128.json) 与 [512 条结果](results/industrial-512.json)，内含抽样行号、目标 SID 和候选列表。表中耗时只计自定义解码，适用于本次模型、设备和批大小。

## 复跑命令

在仓库根目录执行。先从作者发布的 [Industrial checkpoint](https://huggingface.co/kkknight/MiniOneRec/tree/main/Industrial_ckpt) 下载推理所需文件，再使用本地路径运行。权重 SHA-256 为 `57531f3d80db89634368829980fbf077938e55a2c5c3f028d943e31e0bf86b55`。

```bash
uvx --from huggingface-hub hf download kkknight/MiniOneRec \
  Industrial_ckpt/config.json Industrial_ckpt/generation_config.json \
  Industrial_ckpt/model.safetensors Industrial_ckpt/special_tokens_map.json \
  Industrial_ckpt/tokenizer.json Industrial_ckpt/tokenizer_config.json \
  --local-dir repro_macos/checkpoint
uv venv --python 3.12 repro_macos/.venv
uv pip install --python repro_macos/.venv/bin/python -r repro_macos/requirements.txt
HF_HUB_OFFLINE=1 repro_macos/.venv/bin/python repro_macos/reproduce.py \
  --checkpoint repro_macos/checkpoint/Industrial_ckpt \
  --output repro_macos/results/industrial-512-rerun.json \
  --device mps --limit 512 --seed 42 --batch-size 8 --beam-width 50 --check-beam
```
