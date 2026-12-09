# ADC-008 · Native GEMM Fusion Lab

真实 C++/Metal FP32 `A[M,K] × B[K,N] + bias[N] → ReLU` 基线。未融合路径保存 GEMM、Bias、ReLU 三个输出，融合路径在 GEMM epilogue 写最终结果；两者均对独立 double 累加参考做校验。保留 GPU 题材，无浏览器模拟 GPU 数值。

## 运行

本次验证环境：macOS 26 / Darwin 25.5、Apple M4、Apple clang 21、Node/Vite。安装 Xcode Command Line Tools，`npm ci` 后：

```sh
npm run test:all
npm run test:topk
npm run bench:native
npm run dev -- --host 127.0.0.1
./native/bench --backend cpu --shape 127,65,131 --repeats 11
./native/bench --backend metal --shape 127,65,131 --repeats 11
./native/service --mode replay --trace burst --batch 16 --summary-only
./native/service --mode replay --trace sparse --batch 16 --summary-only
./native/service --mode stdin --batch 16 --top-k 3
```

Top-K 调用示例（stdin JSONL）：`echo '{"id":"req-1","vector":[0,0,...64 个...],"topK":5}' | ./native/service --mode stdin`；不带 `topK` 的请求仍返回完整 32 项 `output`。

`--shape M,K,N` 为正整数，各维度最大 2048；默认三个形状含 127×65×131 尾部。`--repeats` 允许 2–1000。未知选项/非法形状返回非零。输入为固定 seed=20261209 的 xorshift32、有正负数。每条路径预热 3 次，逐次样本校验、输出所有耗时样本、中位数（偶数样本取中间两项平均）、误差和 checksum。误差检查采用 `abs(actual-reference) <= 1e-4*(1+abs(reference))`，仅为 FP32 基线的测试容差，不宣称覆盖极端消减或任意规模的数值保证。

`npm run bench:native` 生成 `public/benchmark.json`；网页只读取这份可复现测量快照，CPU 与 Metal 分开展示。GPU 数值校验失败立即失败；GPU 初始化/编译/执行失败时记录 `blocked` 和原因，绝不回退为 CPU 并标为 GPU。直接 Metal CLI 同时以非零退出。原根目录题面尚未重写，不代表本次基线能力或验收通过。

## 指标边界

CPU 为 steady_clock 真实批量内核墙钟时间：每组调用次数倍增到累计至少 0.1ms，除以实际调用数得到单次耗时，JSON 的 batchIterations 记录每组次数，避免极小矩阵落到时钟分辨率以下而导出零耗时；Metal 为完成 command buffer 的真实 GPUStartTime/GPUEndTime，包含其中的三个或一个 dispatch。分配、管线编译、host 上传和结果读取不在内核计时内。每个样本都等待完成后比对参考。基线先测未融合后测融合，未做交错随机化或统计置信推断，不把单批中位数差异当作普适加速结论。

`bufferBytes` 是每次执行所需输入和输出/中间张量的逻辑容量计算，不是实测 GPU 内存峰值；独立参考和 host 读回数组不计入它。`processPeakRssBytes` 是 getrusage 获取的整个进程 RSS 高水位，包括参考、host staging 和运行时，不能解释为单个 kernel 或显存峰值。寄存器数未测量，页面不提供代理值。GPU 时间不包含端到端调度/拷贝延迟。

当前 Metal 实现是一线程一输出的直接 GEMM，CPU 为行连续累加；服务可把同模型向量请求组成一次提交，但没有 autotune、tensor core、低精度量化、稀疏、异形矩阵批处理、stride、反向梯度或异步流水线。CPU 算法头文件是标准 C++，当前 CLI 依赖 macOS Foundation/Metal，其他系统需另接构建入口，不宣称跨平台验证完成。

## 最小请求服务

`native/service` 是常驻的真实 Metal 推理进程。启动时固定加载 seed=20261209 的一套 FP32 权重和偏置，接收长度 64 的向量，返回长度 32 的 ReLU 输出。`--mode stdin` 从 JSONL 逐行接收 `{"id":"req-1","vector":[64 个有限数值]}`；同次运行 id 不得重复。接纳时记录单调时钟、复制输入并放入有界队列，设备空闲就从队列取至多 `--batch` 个请求，使用现有 fused 核提交一个真实 Metal command buffer，完成后按 id 回填。默认批上限 16（允许 1–32）、等待队列上限 256（`--queue` 可调）；不主动等满批。非法输入、重复 id 与队列满会返回带原因的 `reject`，GPU 失败返回 `failure`，EOF 时排空已接纳请求。`--summary-only` 仅省略成功请求的逐项输出，数值参考校验由 `--verify` 单独控制。

回放模式 `--mode replay --trace burst|sparse` 走同一队列与 Metal 路径：burst 为 128 个请求、计划间隔 0.025 ms；sparse 为 20 个请求、计划间隔 1 ms。向量由固定规则生成；报告附 `traceVersion`、模型和已接纳输入的 SHA-256。`--verify` 逐项与独立 double 累加参考核对，报告最大缩放误差；稳态性能测量不启用时 `verified=false` 且误差为 `null`，避免把参考计算放进服务关键路径。报告包含接纳/完成/拒绝/失败数、批次数与批大小、队列高水位、吞吐、p50/p95/p99 端到端延迟及原始样本、队列等待、GPU 时间。端到端延迟从实际接纳到 GPU 完成，含打包、提交、等待与读回，不含启动时模型/管线编译。进程报告的 `ownedMetalPeakBytes` 是服务自有 Metal 资源的 `allocatedSize` 合计，`sampledDevicePeakBytes` 是 `MTLDevice.currentAllocatedSize` 在创建和批完成处的采样高水位，`processPeakRssBytes` 是整个进程 RSS 高水位；三者均不等于物理显存驻留峰值。回放到达时间是实验负载，不是产品 SLO；尚无可用于题面的延迟或资源阈值。

## Top-K 最高分候选查询

基线协议每个成功请求都回传全部 32 个 ReLU 输出（即 32 个类别候选的分数）。本次调整在不改变模型、权重、核与既有协议的前提下，新增按请求指定数量返回最高分候选的能力；排序核心是无 ObjC/Metal 依赖的标准 C++17 头文件 `native/topk.hpp`，由 `native/service.mm` 与 `native/test-topk.cpp` 共用。

请求在原有 `{"id","vector"}` 上增加可选整数 `topK`（兼容别名 `top_k`、`k`、`limit`、`count`，按该顺序取第一个出现的字段），`vector` 仍必须是 64 个有限数值。以下成功响应取自全零向量（64 个 `0.0`）的真实服务输出：

```json
{"id":"req-top3","vector":[<64 个有限数值>],"topK":3}
```

- 省略 `topK`（且未给 CLI 默认值）时行为与基线完全一致：成功行仍只有 `"output":[32 个分数]`，不出现 `candidates`。
- 指定 `topK` 时成功行使用精简信封，**不再回传完整 `output`**：

```json
{"type":"result","id":"req-top3","status":"completed","topK":3,"returned":3,
 "candidates":[{"index":8,"score":0.992999971},{"index":17,"score":0.816999972},{"index":25,"score":0.700999975}]}
```

`candidates` 按 `(score 降序, index 升序)` 排列；`index` 是 0..31 的类别坐标，`score` 是融合核产出的同一个 FP32 值，用与基线相同的 `setprecision(9)` 序列化，可逐值核对。分数并列按候选下标升序打破，因此并列结果唯一、稳定、可核验：固定 seed 的零向量有 17 个精确的 ReLU 零分并列，其下标固定为 `[0,2,4,6,7,9,10,11,12,14,18,19,20,22,23,28,30]`，`scripts/test-topk.py` 对此有逐下标断言。

数量边界采用与本仓库一致的严格校验，每种情况都有清楚结果或具名拒绝：

| 请求 `topK` | 服务行为 |
| --- | --- |
| 缺省 | legacy 完整 `"output"`（32 项） |
| `0` | 成功，`"candidates":[]`、`"returned":0`（不依赖任何排序结果） |
| `1..32` | 成功，恰好 K 个候选，按稳定次序排列 |
| `32`（等于类别总数） | 成功，32 个候选的完整排序（index 为 0..31 的一个排列） |
| `>32`（大于类别总数） | `reject`，`reason:"topk_exceeds_categories"`，不占用队列 |
| 负数 / 小数 / 字符串 / 布尔 / `null` / 非数字 | `reject`，`reason:"invalid_topk"` |

非有限输入的行为同样确定：请求向量含 NaN/Inf（包括 Python `json.dumps` 产生的非严格 `NaN`/`Infinity` 记号）时拒绝并返回 `reason:"nonfinite_vector"`；对非严格 JSON 行，服务用 `topk.hpp` 的字符串扫描恢复 `id`（仍经 `validId` 校验），保证拒绝可归属。极端但有限的输入可能使 FP32 累加溢出为非有限分数；此时该请求在选择阶段被检出并单独返回 `reject`/`nonfinite_score`，不会产生未定义次序，也不会把整批标记为设备失败或毒化后续批次。

隔离性是结构性的：`selectTopK` 是对本次请求分数数组的纯函数，使用局部 `order`/堆式 `partial_sort`（K<N 时 O(N log K)，K=N 时全排序），没有任何跨请求的排序缓存、静态结果或可变状态；同一进程内两个分数完全相同的请求（即使 K 不同、位于不同批）各自独立计算，`test_identical_scores_across_requests_never_share_order_state` 与开放流测试对此做行为核验。

另有常驻默认值开关 `--top-k K`（允许 0..32；非法值或越界使进程以非零退出并在 stderr 给出 `invalid --top-k`），对所有省略 `topK` 的请求生效，请求内显式字段优先。报告新增 `candidateCount`（32）、`topkRequests`、`topkReturnedCandidates`（实际序列化的候选总数，可直接与 `completed*32` 的全量读回对比）；`p95LatencyMs` 等既有延迟样本照常包含 top-K 请求。选择 32 个元素的开销为纳秒级，核心在 N=65536、K=64 的规模下也仅约 0.5 ms（sanitizer 构建下）。`scripts/test-topk.py::test_scaled_load_order_volume_and_p95` 以 96 个向量各发一条完整输出请求和一条 K=3 请求（共 192 请求、batch 16），逐条核对次序与分数、断言 K=3 响应行严格短于同向量完整行且总字节比 <0.85，并打印服务端/客户端 p95 与字节比作为负载探针；该测试内的延迟阈值是防回归宽松界，调整任务查询负载的正式验收界限以项目外审计 `../.pinru-audits/adjustment-20261209/adc-008/` 为准。

验证入口：`npm run test:topk`（构建 Metal 服务后跑 `scripts/test-topk.py`）；`npm run test:all` 已同时接入 `native/test-topk` 的 ASan/UBSan 单测与 Python E2E。`native/test-topk.cpp` 是可在 Linux 上用 g++ 直接编译的标准 C++17 测试（3000 组随机性质对照、固定 seed 并列、全部 K 边界、非有限、JSON 与恢复扫描、N=65536 规模）。

## 验证与候选状态

`npm run test:all` 覆盖手算矩阵、输入敏感性、重复执行、单元素/尾部、CPU ASan/UBSan、CPU/Metal double 参考差分、固定 seed、非法输入、请求身份与数值、突发/稀疏回放、前端类型/报告契约/构建，以及 Top-K 的稳定并列次序、K=0/32/>32 边界、非有限输入拒绝、别名与 CLI 默认、跨请求隔离、96 请求混合负载的次序/字节量/p95 和回放计数（`native/test-topk.cpp` 与 `scripts/test-topk.py`）。GPU 路径需要可访问的 Metal 设备；无设备时该项 blocked，不算通过。Top-K 排序核心是纯标准 C++17，`native/test-topk.cpp` 在 Linux g++ + ASan/UBSan 下同样可运行；`scripts/test-topk.py` 与 `scripts/test-service.py` 一样驱动真实 `native/service`，需先在 macOS 上 `npm run build:native`。

外部审计在 `../.pinru-audits/adjustment-20261209/adc-008/`，含 RED/GREEN、sanitizer、真实 JSON、CLI 缺口探测和服务基线复测。原 G8 的请求服务能力已成为工程基线；其余研究方向须按新快照重新核验，不能沿用旧题证据。未修改共享题库或 acceptance。

项目根目录已有[10 条 0-1 与 5 条 Feature 提示词文档](adc-008_提示词_1209.md)，按当前真实 Metal 服务整理，采用可直接使用的标准题面版式。验收状态、预算与 P5/P6 证据单独记录在项目外审计。
