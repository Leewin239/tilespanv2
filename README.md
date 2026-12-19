# TileSpan v12

TileSpan 是面向 Megatron-Core 张量并行训练的研究原型。它基于 TileLang 和 TileScale，研究一个实际问题：**融合内核省下的通信时间，有多少能保留到训练步结束？**

以 MLP 第一层为例，前向需要汇集输入 X 并执行矩阵乘法。上游算子在输入到达时就可以开始计算，但框架若先将权重转置并复制，启动时间就会推迟。反向计算权重梯度时还会再次用到 X。TileSpan 让内核直接读取模型当前的权重，保留仍有用途的中间值，并根据包含 AdamW 更新在内的整步耗时选择执行路径。

**版本范围**　这里发布的是 v12。已测试单机两张 H100、TP2 + 序列并行、BF16、4096 tokens、单个在途微批。支持五种稠密模型配置。接入点是 Megatron-Core 的 GPTModel。需要外部 TileScale 源码树和编译环境，不能直接作用于任意 TileScale 程序。未验证 PPU、多节点、MoE 或流水线并行。

[环境与复现](docs/RUN.md) · [源码与组件使用](docs/DESIGN.md) · [实验结果及限制](docs/RESULTS.md) · [上游归属](third_party/NOTICE.md)

## 先选一条使用路径

|目标|入口|
|---|---|
|没有 GPU，先检查配置与选择逻辑|在仓库根目录运行 `python -B -m unittest discover -s tests`，仅需 Python 标准库|
|在 H100 上复现一个模型|按 [运行手册](docs/RUN.md) 配好依赖和权重，再执行下面的命令|
|对比原生、上游与优化版|使用 `native baseline auto` 三种模式，各自独立启动|
|重选执行方案|用 `screen` 采集四条路径，运行 [choose.py](scripts/choose.py)，再独立运行 `auto`|
|接入自己的 Megatron 模型|阅读 [安装位置、输入约束与资源释放](docs/DESIGN.md#接入已有训练循环)|

```bash
git clone https://github.com/Leewin239/tilespanv2.git
cd tilespanv2
cp env.example env.local
# 编辑 env.local，填写依赖路径、权重位置和分配给当前作业的两张卡
source env.local
"$PYTHON" scripts/build_native.py

# 先运行 Qwen3-1.7B。三个模式在同一对卡上顺序执行
TAG=first MODELS=qwen17 MODES="native baseline auto" bash run.sh --warm 5 --steps 20
"$PYTHON" scripts/analyze.py logs
```

输出写入 `logs/`。同一模型和模式重复运行时请更换 TAG。模型权重、实验原始日志和编译产物不随源码发布。输入是固定种子的合成 token，加载预训练权重并执行真实参数更新，结果用于短程性能比较。

## 三个组件

|组件|在每个训练步中做什么|主要代码|
|---|---|---|
|C1 数据交付与布局|区分隐藏宽度和注意力投影宽度。FC1、FC2 直接读连续的 [N,K] 权重。残差和归一化直接写到重放缓冲区。TileLang 内核合并 SwiGLU 前向。|[内核绑定](src/tilescale_threeops/training_plan.py) · [运行时](src/tilescale_threeops/runtime.py) · [内核](src/tilescale_threeops/kernels/)|
|C2 前反向生命周期|保留汇集输入 X、门控与上投影 Z、激活 A，反向复用。检查同层缓冲区是否在读取前被覆盖。|[策略](src/tilescale_threeops/lifecycle.py) · [反向](src/tilescale_threeops/autograd.py)|
|C3 执行规划与选择|保留两组 MLP 前向 CUDA Graph，比较输出投影路径和输入交付方案。按模型形状查询离线策略，两个 rank 检查一致性。|[重放](src/tilescale_threeops/forward_graph.py) · [选择器](scripts/choose.py) · [模型适配](src/tilescale_threeops/adapter.py)|

## 实测结果

下表为历史独立运行的完整训练步耗时中位数，单位 ms。降幅按 `1 − TileSpan / 基线` 计算。上游列使用固定提交的三个 TileScale 内核和项目反向实现。原生列使用 Megatron-Core 与 Transformer Engine。

|模型|原生|上游集成|v12|较原生降幅|较上游降幅|
|---|---:|---:|---:|---:|---:|
|Qwen3-0.6B¹|138.74|121.91|73.64|46.92%|39.59%|
|Qwen3-1.7B|136.25|143.80|99.55|26.94%|30.77%|
|Qwen3-4B-Base|236.12|267.31|183.13|22.44%|31.49%|
|Qwen3-8B-Base|324.77|418.36|284.88|12.28%|31.91%|
|Llama 3 8B²|304.12|400.17|275.81|9.31%|31.08%|

¹ 0.6B 曾在图预热或执行时停滞。后续轻量对照测得原生 112.72 ms，表中 46.92% 对基线波动敏感。优先使用 1.7B 跑通流程。

² Llama 配置沿用历史 RoPE 基数 500000，实验检查点元数据为 10000。详见 [实验限制](docs/RESULTS.md)。

这些结果包含 QKV 后处理、反向复用和投影路径选择等共同收益。当前 QKV 后处理是 Triton 原型。不能把整步降幅全部归因于 TileScale 融合的改进。
