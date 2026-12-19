# 安装与复现

[返回首页](../README.md) · [组件说明](DESIGN.md)

## 1. 准备 Linux 和依赖

已用的机器为 H100 80GB HBM3，132 SM，双卡具备 NVLink 和所需的跨卡多播能力。实验机器驱动为 595.71.05。需要 bash、Git、GNU timeout、C++17 编译器、可用的 CUDA 工具链和以下 Python 环境。这里列的是参考环境，不能单靠安装普通 PyTorch 复现分布式内核。

|组件|参考版本或要求|
|---|---|
|Python / PyTorch|3.10.20 / 2.4.0|
|Transformer Engine|1.12.0+7a7225c4，需匹配 PyTorch、CUDA 及编译器 ABI|
|Triton / safetensors / NumPy|3.0.0 / 0.7.0 / 1.26.4|
|NCCL Python 分发包|nvidia-nccl-cu12 2.20.5|
|TileScale|环境中的分发版本 0.0.2，需要能导入 tilelang.distributed 的构建和固定的上游 Git 工作树|
|Megatron-Core|Pai-Megatron-Patch 的 backends/megatron/Megatron-LM-250624|

在单独的依赖目录中准备工作树。按对应版本的说明构建并安装 TileScale，以及 Megatron 所需的 Transformer Engine 等依赖。仅克隆源码不会自动编译扩展。

```bash
git clone https://github.com/tile-ai/tilescale.git
git -C tilescale checkout --detach 71e71457d40ed6e6a2dad297936bfdbff21d104b
git clone https://github.com/alibaba/Pai-Megatron-Patch.git
git -C Pai-Megatron-Patch checkout --detach a098ca5acbdeaf7172ce0393fa309b39a77506db
```

训练入口会读取上游 examples/distributed 中的三个示例。运行时会核对 HEAD 和示例文件的字节内容，含改造内核的模式也会检查。请保留上游的 .git 目录与原始换行。

## 2. 设置本地路径

回到本仓库根目录。复制 [env.example](../env.example) 为 env.local 并编辑。该文件会由 bash 加载，请只使用可信的本地配置。路径建议用绝对路径。

|变量|指向的内容|
|---|---|
|PYTHON|训练环境的 Python 可执行文件|
|MEGATRON_ROOT|包含 megatron/ 的 Megatron-LM-250624 目录|
|TILESCALE_ROOT|上面固定提交的 TileScale Git 工作树|
|TILESCALE_PYTHON_PATH|如果 TileScale 装在另一个相同 Python ABI 的环境，填写其 site-packages。当前环境已能导入时留空|
|CUDA_VISIBLE_DEVICES|仅填写分配给作业的两张卡，例如 0,1。启动器不申请卡，也不会抢占别的作业|
|TIMEOUT|单次训练的超时秒数，默认 600。首次 JIT 时间较长时可调整|

```bash
source env.local
export PYTHONPATH="$PWD/src:$MEGATRON_ROOT${PYTHONPATH:+:$PYTHONPATH}"
"$PYTHON" - <<'PY'
import os, sys
sys.path.extend(filter(None, os.environ.get("TILESCALE_PYTHON_PATH", "").split(os.pathsep)))
import torch, triton, safetensors, transformer_engine, megatron.core
import tilelang.distributed
print(torch.__version__, tilelang.distributed.__file__)
assert torch.cuda.device_count() == 2
for idx in range(2):
    print(torch.cuda.get_device_properties(idx))
    assert torch.cuda.get_device_properties(idx).multi_processor_count == 132
PY
"$PYTHON" scripts/build_native.py
"$PYTHON" -B -m unittest discover -s tests
```

构建脚本使用当前 PyTorch 头文件生成 src/tilescale_threeops/native/_vmm_dlpack.so。更换 PyTorch 或编译环境后重建。

## 3. 准备预训练权重

|MODELS 标识|模型|变量|对应配置|
|---|---|---|---|
|q06|Qwen3-0.6B|Q06_ROOT|[q06.json](../configs/q06.json)|
|qwen17|Qwen3-1.7B|QWEN17_ROOT|[qwen17.json](../configs/qwen17.json)|
|q4|Qwen3-4B-Base|Q4_ROOT|[q4.json](../configs/q4.json)|
|qwen|Qwen3-8B-Base|QWEN8_ROOT|[qwen.json](../configs/qwen.json)|
|llama3|Llama 3 8B|LLAMA_CHECKPOINT|[llama3.json](../configs/llama3.json)|

Qwen 变量填目录，需有 model.safetensors，或 model.safetensors.index.json 和索引列出的所有分片。Llama 变量填单个可信的、尚未按 TP 切分的 Megatron model_optim_rng.pt，包含 model 和 args。当前加载器不直接读取 Hugging Face Llama 权重。只需设置本次所选模型的权重。检查点张量形状、键和 BF16 类型需与配置一致。AdamW 从新状态启动，不恢复旧优化器。

## 4. 跑基线与 v12

在仓库根目录使用 bash。run.sh 默认读 env.local，依次启动各模型各模式。标签避免重名。为便于排查，首次建议只跑 1.7B。

```bash
TAG=first MODELS=qwen17 MODES="native baseline auto" bash run.sh --warm 5 --steps 20
TAG=large MODELS="q4 qwen llama3" MODES="native baseline auto" bash run.sh --warm 5 --steps 20
TAG=small MODELS=q06 MODES="native baseline auto" bash run.sh --warm 5 --steps 20
python scripts/analyze.py logs
```

|模式|用途|
|---|---|
|native|Megatron-Core + TE，跳过 TileSpan 补丁|
|baseline|接入上游三个原始内核，反向由本项目实现|
|auto|读取 [profiles.json](../configs/profiles.json) 并应用离线策略。未命中或重复匹配时回退 span，仍须满足形状限制|
|span|使用 anchor 的 MLP 和投影路径，关闭 QKV 后处理优化|
|qkv / qproj|加入 QKV 后处理。qproj 使用原生 TE 输出投影|
|join / joinproj|在上一对路径的基础上增加图输入直写和打包 SwiGLU 前向。joinproj 使用原生 TE 输出投影|
|screen|交替运行指定候选，供离线选择器分析|

诊断用的 proj、dx、both、qdx、all 开关组合见 [execution.py](../src/tilescale_threeops/execution.py)，不属于默认四路筛选。

## 5. 重新选择配置

```bash
TAG=tune MODELS="qwen17 q4 qwen llama3" MODES=screen bash run.sh --warm 8 --steps 64 --seed 991
TAG=tune MODELS=q06 MODES=screen bash run.sh --warm 8 --steps 64 --seed 991 --ag-grid 116
mkdir -p logs/tune
cp logs/tune_*_screen.log logs/tune/
python scripts/choose.py logs/tune
TAG=confirm MODELS="qwen17 q4 qwen llama3 q06" MODES=auto bash run.sh --profiles logs/tune/profiles.json --warm 5 --steps 20
python scripts/analyze.py logs
```

可以只跑某一模型。筛选目录里每种几何仅放一份成功的 screen 日志。选择器固定要求 64 个计时步和默认四条路径。结果写入该目录下的 screen.csv 和 profiles.json，内置配置保持不变。0.6B 用 116 个 AG CTA，其他配置默认 132。auto 在命中已有配置时优先采用记录的网格。

## 6. 验证和排查

- 每次启动产生 logs/标签_模型_模式.log。检查两个 rank 的 LOADED、ADAMW_VERIFIED，以及最后的 RESULT JSON。非原生训练还会输出计划、首层参考检查和图构建记录。分析脚本跳过缺少 RESULT 的运行。
- summary.csv 按模型和路径列出整步中位数、均值、P95 以及前向、反向同步和优化器阶段时间。独立运行不要直接混成同一个统计样本。
- 如果 tilelang.distributed 无法导入，请检查实际加载的 Python 包来源。单独的通用 TileLang 构建可能没有所需的分布式扩展。
- 如果遇到显存不足或异常时间，分别新建进程跑 native、baseline、auto。避免混合保留原生临时分配和多种图缓冲。0.6B 曾出现停滞，超时和失败记录不能纳入统计。
- 请保留 Python 断言，勿使用 python -O。全模型形状校验依赖配置匹配，不建议将 --layers 截断测试混入正式比较。
