# SoloSpec OnePass · 昇腾交接文档

建议从 **BS=1、TP=1、K=10 单链**开始。这个分支是 Qwen3.8-27B 的离线研究原型，通过脚本在当前 Python 进程注册并绑定执行器。安装后原生 vLLM 服务不会自动开启 SoloSpec。请勿直接部署到生产。

## 先看进展

BS 是一批同时解码的请求数，TP 是切分一份模型的设备数，K 是每步交给主模型验证的候选数。AR 是主模型逐枚生成的基准。下表均为 BF16、单芯片、贪心解码，单位 token/s，剔除预填充和首枚。

|实验|AR|DSpark K=5|OnePass K=10|结论|
|---|---:|---:|---:|---|
|[单请求长输入与背诵](reports/SoloSpec-Tree33.md)|13.29|47.56|55.06|单链 18/18 请求与 AR 逐枚一致。双分支首枚命中从 58.87% 提到 66.34%，但吞吐只有 49.09|
|[四请求短输入](reports/SoloSpec-BS4.md)|47.99|86.99|75.11|两种投机方案相互一致，各有 6/8 请求与同批 AR 完全一致。拆分投影仅 63.16|

第一组为一条赤兔古文前 1024 枚和 GSM8K 前八题加七个示例，两轮复用输入。第二组为古文复制四份及四道无示例数学题，每条固定 128 枚，一轮。两行不能直接用来计算批量扩展比例。BS=4 古文第 4 条第 35 枚、数学第 3 条第 41 枚首次偏离 AR。后者也存在 AR 自身跨批量差异，根因未确认。四条带示例的长输入曾在预填充耗尽显存。未验证连续混入新请求、随机采样、多卡或整模型图。

## 代码怎么读

[实现目录](../../vllm_ascend/worker/v2/spec_decode/solospec/) 中保留前期 K=3、5、复用和算子实验。优先看以下文件。

|入口|作用|
|---|---|
|spec10.py、aligned10.py、ten10.py|注册 solo10、验证注意力、拼接模型输入和局部 GDN 图|
|io10.py、scan10.py|设备上选候选窗口、组装草稿注意力和递推状态|
|tree11.py、fork11.py、fastfork11.py|主链 9 枚加首位第二候选。备选继承父节点的卷积历史和递推矩阵，选中后提交|
|batch12.py、split12.py|solo12 四请求原型，按请求 ID 保存草稿，后者是拆分投影对照|
|[测试](tests/) 和 [实验脚本](scripts/)|数字为实验阶段。历史脚本依赖各自的本地数据和结果标签，当前复现入口见下方|

每步并行核对旧草稿和生成下一轮候选。P 是已确定的待提交词。验证区 P 加 10 枚候选，草稿区重复 P′ 加 D1 到 D21，共 33 行。若接收 a 枚，新增位置为 a+1，基本取窗从 D(a+2) 到 D(a+11)，实现另有邻位对齐修正。BS=4 满批为 132 行。使用公开 Two-Pass LoRA 微调权重，P′ 开启适配器，草稿不读未验证候选。此配置与作者专训权重及 LiteTree 路径有差异。参见 [SoloSpec](https://github.com/NVlabs/SoloSpec) 和 [K=10 实验](reports/SoloSpec-K10.md)。

## 环境与安装

使用已配好 Ascend 驱动、CANN、ATB、torch_npu、Triton 和 fla_npu 的 Linux 开发容器。参考环境 Python 3.12、CANN 9.3 系列、约 64 GiB 单芯片。先加载所在容器的 CANN 和 ATB 环境。下列命令在独立实验环境运行。若已有对应版本的可编辑 vLLM，可跳过其克隆和安装。安装需要匹配本机工具链的构建依赖。基线 vLLM-Ascend 为 4c69fe4499566ad149efc28fe07ff94d6c984e9f。

~~~bash
git clone https://github.com/vllm-project/vllm.git
git -C vllm checkout 4cc0dd4cb95e7cbe783e2532778520cfda95b914
VLLM_TARGET_DEVICE=empty python3 -m pip install -e ./vllm --no-build-isolation
git clone -b solospec-onepass --single-branch https://github.com/Orla-see/vllm-ascend.git
cd vllm-ascend
python3 -m pip install -e . --no-build-isolation
export VLLM_ENABLE_V1_MULTIPROCESSING=0 OMP_NUM_THREADS=4
export ASCEND_RT_VISIBLE_DEVICES=0
cd experiments/solospec
python3 -c 'import vllm, vllm_ascend, torch_npu, fla_npu; print(vllm.__file__, vllm_ascend.__file__)'
python3 -m unittest discover -s tests -v
~~~

设备号为容器内可见编号，按实际分配调整。确认打印出的源码来自目标分支。以下命令均在 experiments/solospec 运行。

## 准备权重与输入

权重和原始数据不随代码分发。将路径改为本地目录。主模型为 Qwen3.8-27B BF16；适配器使用 [作者发布的 Qwen3.8-27B Two-Pass](https://github.com/NVlabs/SoloSpec) rank 128、scale 2，目录需包含 adapter_config.json 和 adapter_model.safetensors。仅跑单链可以跳过 DSpark 的符号链接。DSpark 需匹配相同主模型。

~~~bash
export SOLOSPEC_MODEL=/models/Qwen3.8-27B
mkdir -p weights datasets/phase9/gsm8k
ln -s /path/to/two_pass weights/two_pass
ln -s /path/to/dspark weights/dspark
for split in train test; do
  curl -fL "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/$split.jsonl" -o "datasets/phase9/gsm8k/$split.jsonl"
done
python3 scripts/prepare.py
~~~

[赤兔请求来源](https://github.com/thu-pacman/chitu/blob/public-main/docs/zh/LOW_LATENCY_INFER_ON_950.md) 和 [GSM8K](https://github.com/openai/grade-school-math)。prepare.py 重建输入清单。BS=4 短题沿用原脚本的二次 Question/Answer 包装，改模板后需重跑全部基线。

## 按顺序复现

每次只运行一个模型。首次先生成固定参考，已有完整 p10f_ar.json 时跳过。中断后请先备份不完整结果。脚本默认使用 results 下的标签，复测换新标签，避免覆盖。

~~~bash
python3 scripts/compare10.py p10f ar
python3 scripts/serial10.py p11s ar
python3 scripts/bench11.py p11c chain
python3 scripts/ds10.py p11d dspark
python3 scripts/bench11.py p11b tree
python3 scripts/fastbench11.py p11f tree
python3 scripts/compare11.py p11b
python3 scripts/compare11.py p11f
~~~

先检查 results/p11s_ar.json 的样本和控制台 DIFF，再看速度。compare11.py 依赖上述固定标签，换标签时同步调整脚本。树分支先做同词和强制换路测试。单链不依赖树。若只跑单链可在第三条命令后查看 results/p11c_chain.json 的 samples，与 p11s_ar.json 按 prompt_index 对照 output。

~~~bash
python3 scripts/short12.py ar ars12
python3 scripts/short12.py chain chs12
python3 scripts/short12.py ds dss12
python3 scripts/strict12.py chain chp12
python3 scripts/report12.py ars12 chs12 dss12 chp12
~~~

四请求也依赖 p10f_ar.json。脚本中缓存块数 138 和 82 分别针对本次 OnePass 和 DSpark 设备，换硬件需重新核对可用显存。看 results/bs4.csv 的 first_mismatch，0 表示对应请求全部一致；有偏差的结果仅用于排查。full_tps 包括部分请求结束后的尾批，steady_tps 只看满批。accept_pct 是接受的候选数占候选总数的百分比，al 为每请求每步实际返回枚数。末步输出截断会使这两个统计略有不同。

## 接手顺序

1. 先定位批量精度差异。固定相同输入，比较首个分叉位置前后的词表分数、请求顺序、状态槽和注意力页表。BS=4 的 GDN 草稿和注意力仍有逐请求调度。
2. 单独测 K=4、5、6 完整覆盖，记录满批和整批吞吐。[此前复用实验](reports/SoloSpec-Reuse-K5.md) 提示缩短行数会牺牲命中。
3. K=6 仅从 D4 起草、接受不足回退仍是设计提案。完整覆盖 21 行，提案 18 行。需补齐前段状态并计入重起草开销。K 固定在多个算子中，不能只改启动参数。

历史 [报告和 CSV](reports/) 保留原测量结果。运行环境、原始权重、生成文本、训练产物和机器专用启动脚本未上传。
