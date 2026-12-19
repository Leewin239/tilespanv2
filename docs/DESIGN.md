# 源码与使用方式

[首页](../README.md) · [复现](RUN.md)

## 从一层 MLP 看执行过程

输入 X 按序列维切分。FC1 需要完整输入和当前 rank 的 gate/up 投影权重。FC2 使用本地中间激活生成部分和，再按序列维归约分发。反向的两个权重梯度仍要读取前向值。v12 在这条路径上同时处理三个决策。

```text
Attention output + residual
         │
         ├─ residual skip ──────────────────────────┐
         └─ RMSNorm → X shard                       │
                       ↓                            │
  FC1 weights NK → AllGather + GEMM → Z             │
                   │                 ↓              │
                   X              SwiGLU → A        │
                   │                        ↓       │
                   │  FC2 weights NK → GEMM + RS → add
                   │                        │
                   └── X, Z, A retained ────┴─→ backward
```

### C1　输入交付和布局

[adapter.py](../src/tilescale_threeops/adapter.py) 读取模型配置，校验每层权重大小、连续性和类型。注意力投影宽度 P = heads × head_dim，允许 P 与隐藏宽度 H 不同。使用中间宽度 F 时，TP2 本地权重依次为 [2F/2,H]、[H,F/2] 和 [H,P/2]。

[training_plan.py](../src/tilescale_threeops/training_plan.py) 核对上游提交并按计划选择内核。[ag.py](../src/tilescale_threeops/kernels/ag.py) 与 [rs.py](../src/tilescale_threeops/kernels/rs.py) 基于 TileScale 改造，允许 weight_nk=True。原生权重每步由 AdamW 更新后直接被读取。默认无需缓存跨步转置副本。

[megatron.py](../src/tilescale_threeops/megatron.py) 将残差和 RMSNorm 输出写入可复用的图输入。[forward_graph.py](../src/tilescale_threeops/forward_graph.py) 只在地址不同时复制动态输入。首次捕获仍需预热。[activation.py](../src/tilescale_threeops/kernels/activation.py) 在 TileLang 中读取拼接的 gate 和 up，完成 SiLU 与乘法。两组图保留独立的重放边界。

### C2　跨前反向保留

[anchor.json](../configs/anchor.json) 指定 native_fc1、native_fc2、delivery 和 backward。[lifecycle.py](../src/tilescale_threeops/lifecycle.py) 校验保留策略。[runtime.py](../src/tilescale_threeops/runtime.py) 分配每层数据及共享工作区。[autograd.py](../src/tilescale_threeops/autograd.py) 负责反向传播。

|值|反向用途|丢弃后的代价|
|---|---|---|
|X，完整输入|FC1 权重梯度|再次 AllGather|
|Z，gate/up 投影|SwiGLU 反向|重新执行 FC1|
|A，激活结果|FC2 权重梯度|由 Z 重算激活|

v12 默认三者全部保留，delivery=reference 直接引用汇集缓冲区。多占显存换取更少的通信和重算。若同层前向先于上一个微批反向再次执行，代际检查会报错。不要绕过检查。关闭保留项还需要匹配的图和执行策略，join 系列要求完整保留。

### C3　提交与选择

[execution.py](../src/tilescale_threeops/execution.py) 定义候选和随机区组。[postq.py](../src/tilescale_threeops/postq.py) 提供 Triton 实现的分组 QKV 拆分、可选 QK RMSNorm 与 RoPE 前反向。注意力核心继续由模型实现。join 使用 TileScale 的 GEMM–AllReduce 输出投影，joinproj 将该投影交回原生 TE，MLP 两个融合点保持启用。

[scripts/choose.py](../scripts/choose.py) 用前八组各选一个旧路径和一个新路径。配对整步中位降幅至少 0.5%，且后八组中位降幅为正、均值更低、至少五组获胜，才接受新方案。后八组参与选择，还需单独启动确认。运行时依据 tokens、TP、隐藏宽度、FFN、层数、头、分组、头维、QK Norm 和 epsilon 精确匹配。跨硬件或软件版本应重新筛选。

默认计划中 plans 和 programs 为空。collective_plan、tile_synthesis、unified_optimizer、readiness、static_launch 等文件保留研究用的候选生成和执行逻辑。五模型结果没有启用针对任意高阶算通图的端到端自动编译。

## 接入已有训练循环

以下示例假定当前工作目录为仓库根目录，两个 rank 已初始化 NCCL、Megatron TP2 和 SP，预训练权重已加载，模型尚未包装或捕获。先将 src 和依赖放入 Python 导入路径。各 rank 使用相同计划和策略文件。完整实现见 [bench.py](../bench.py)。

```python
import json
import os
from pathlib import Path
from tilescale_threeops.adapter import install_auto
from tilescale_threeops.select_policy import geometry

seq = 4096
profiles = json.loads(Path("configs/profiles.json").read_text())
plan = json.loads(Path("configs/anchor.json").read_text())
plan["upstream_root"] = str(Path(os.environ["TILESCALE_ROOT"]).resolve())
key = geometry(model.config, seq, 2)
matches = [p for p in profiles if p["geometry"] == key]
if len(matches) == 1:
    plan["ag_grid"] = matches[0].get("ag_grid", 132)

# 每个进程写自己的配置，避免并发覆盖
path = Path("logs") / f"plan-{os.getpid()}.json"
path.parent.mkdir(exist_ok=True)
path.write_text(json.dumps(plan))
os.environ["TILESPAN_TRAIN_PLAN"] = str(path.resolve())
buffers, execution = install_auto(model, seq, profiles)
try:
    train_one_microbatch_at_a_time(model)  # 替换为训练循环
finally:
    for h in reversed(buffers):
        h.close()
```

只能安装一次。每次新前向之前，上一微批的反向必须已读完保留张量。模型需满足无偏置的稠密 SwiGLU、全维 RoPE、RMSNorm、无 dropout、无激活检查点、BF16 连续 CUDA 权重。示例不负责创建优化器、同步梯度或销毁进程组。请对照 [weights.py](../weights.py) 的 FP32 主权重更新和 [bench.py](../bench.py) 中的 SP 梯度同步。

## 扩展到其他模型

先检查适配器的 Geometry 与 install 限制，再为新检查点实现权重映射。添加配置和 run.sh 的模型选择，校验 QKV 分组顺序、是否绑定词嵌入、归一化与旋转位置编码。先比较原生输出与梯度，随后独立验证内存上限和整步时间。没有匹配的实测策略时请重新筛选。
