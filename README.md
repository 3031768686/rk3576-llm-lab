# rk3576-llm-lab：在 DshanPi A1（RK3576）上部署轻量 LLM 的实操记录

> 目标：不追求"一键跑通"，而是把每一步的原理、命令、实际输出和踩坑记录下来，形成一份可复现的端侧 LLM 部署学习笔记。

## 硬件与系统环境

| 项目 | 值 |
|---|---|
| 开发板 | DshanPi A1 |
| SoC | Rockchip RK3576（4×Cortex-A72 + 4×Cortex-A53，8 核） |
| NPU | RKNPU（`dmesg` 可见 `RKNPU 27700000.npu` 已加载） |
| 内存 | 7.7 GiB（空闲约 6 GiB） |
| 磁盘 | 57 GB，剩余约 37 GB |
| 系统 | Armbian 26.5.1 noble（Ubuntu 24.04 LTS） |
| 内核 | Linux 6.1.115-vendor-rk35xx aarch64 |
| 编译工具链 | gcc/g++ 13.3.0、cmake 3.28.3、make 4.3、git 2.43.0（已就绪） |

## 部署路线

| 阶段 | 内容 | 状态 |
|---|---|---|
| Step 1 | 获取 llama.cpp 源码 | 完成 |
| Step 2 | 编译 llama.cpp | 完成 |
| Step 3 | 下载并校验 Qwen3.5-2B Q4_K_M | 完成 |
| Step 4 | 首次命令行对话（并发现思考模式问题） | 完成 |
| Step 5 | 用 llama-bench 量化性能 & 内存开销分析 | 完成 |
| Step 6 | 调优实验：线程数、大核绑定、性能波动排查 | 完成 |
| Step 7 | 进阶：RKLLM 上 NPU，对比 CPU 推理 | 完成 |

## 目录说明

```
rk3576-llm-lab/
├── README.md      # 本记录（仓库首页）
├── src/           # llama.cpp 源码（不入库）
├── models/        # GGUF / RKLLM 模型文件（不入库）
└── logs/          # 关键命令的原始输出留档
```

## 实操记录

### Step 1：获取 llama.cpp 源码

**目标**：把 llama.cpp 官方源码拉到开发板上，为编译做准备。

**为什么用源码编译**（而不是直接用预编译包）：
- 能亲手看到 CMake 构建选项，理解 CPU 指令集（NEON）等编译期特性；
- 预编译包对 glibc 版本、CPU 架构有要求，出问题时不好排查；
- 板子的工具链（gcc 13.3 / cmake 3.28）已满足编译要求，无需额外安装。

**命令**（在开发板终端执行）：

```bash
cd ~/rk3576-llm-lab/src
git clone --depth 1 https://github.com/ggml-org/llama.cpp.git
cd llama.cpp
git log -1 --oneline
```

**命令解释**：
- `--depth 1`：只拉取最新一次提交，不下载完整历史（省空间、省时间）；
- `git log -1 --oneline`：确认拉到的版本（commit 哈希 + 标题），后续排障需要知道版本。

**实际输出**（直连 GitHub 失败）：

```text
Cloning into 'llama.cpp'...
fatal: unable to access 'https://github.com/ggml-org/llama.cpp.git/': GnuTLS recv error (-110): The TLS connection was non-properly terminated.
```

**踩坑记录：国内网络下载 GitHub 源码**

| 尝试方式 | 结果 | 原因 |
|---|---|---|
| 直连 `github.com` | `GnuTLS recv error (-110)` TLS 连接被中断 | 跨境链路对 GitHub 的连接被重置，连接建立后无数据 |
| `ghfast.top` 镜像 | `000`，0.008s 失败 | 域名已无法解析（DNS 失败） |
| `gh-proxy.com` 镜像 | `429 Too Many Requests` | 公共镜像用户多，其出口 IP 被 GitHub 限流 |
| `tvv.tw` 镜像（成功） | `Receiving objects: 100% (5853/5853), 40.71 MiB \| 8.02 MiB/s, done.` | 302 跳转到 `ghproxy.icu` 节点，该节点未被限流 |

**最终成功命令**：

```bash
cd ~/rk3576-llm-lab/src
git clone --depth 1 https://tvv.tw/https://github.com/ggml-org/llama.cpp.git
```

**踩坑结论**：
- 报错要分清类型：TLS 中断是链路问题，`000` 秒失败是 DNS 问题，`429` 是镜像被限流，不同原因对应不同换法；
- 公共镜像不稳定是常态，一个不行就换下一个；`tvv.tw` 这类会 302 跳转的镜像（`warning: redirecting to https://ghproxy.icu/...`）往往能绕开被限流的节点；
- 电脑开 VPN 无法直接被开发板使用，需要开「允许局域网连接」并让板子显式走 `-x` / `git -c http.proxy=...`，比较麻烦，优先试镜像更省事。

**版本确认**（`git log -1 --oneline`，在 less 分页器中按 `q` 退出）：

```text
525dba5 (grafted, HEAD -> master, tag: b13719, origin/master, origin/HEAD) sycl: wrap the sequence index in the FA mask scan for shared masks (#35355)
```

### Step 2：配置并编译 llama.cpp

**目标**：把 llama.cpp 编译成开发板可执行文件。

**原理**：CMake 分两步——「配置」阶段探测编译器、CPU 指令集、依赖并生成构建脚本；「构建」阶段按脚本调用 gcc 多进程并行编译、链接。

**命令**：

```bash
cd ~/rk3576-llm-lab/src/llama.cpp

# ① 配置：生成构建文件
cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF

# ② 构建：8 核并行编译
cmake --build build -j 8

# ③ 验证产物
ls build/bin/ | head -20
./build/bin/llama-cli --version
```

**配置阶段实际输出（关键行）**：

```text
-- The C compiler identification is GNU 13.3.0
-- llama.cpp version: 1.2.0-dev
-- CMAKE_BUILD_TYPE=Release
-- CMAKE_SYSTEM_PROCESSOR: aarch64
-- GGML_SYSTEM_ARCH: ARM
-- Found OpenMP_C: -fopenmp (found version "4.5")
-- Including CPU backend
-- ARM detected
-- ARM detected flags: -mcpu=cortex-a72.cortex-a53+crc+crypto
-- Performing Test GGML_MACHINE_SUPPORTS_dotprod - Failed
-- Performing Test GGML_MACHINE_SUPPORTS_i8mm - Failed
-- Performing Test GGML_MACHINE_SUPPORTS_sve - Failed
-- Performing Test HAVE_FMA - Success
-- Warning: ccache not found - ...
-- Could NOT find OpenSSL ... HTTPS support disabled
-- UI: shallow clone, prebuilt UI version: b13719
-- Configuring done (11.6s)
-- Generating done (0.6s)
-- Build files have been written to: /home/a30317/rk3576-llm-lab/src/llama.cpp/build
```

**验证阶段实际输出**：

```text
version: 1.2.0-dev (build 1, commit 525dba5)
built with GNU 13.3.0 for Linux aarch64
```

**要点 / 结论**：
- `-mcpu=cortex-a72.cortex-a53+crc+crypto`：CMake 针对 RK3576 的大小核混合架构生成代码，启用 NEON/FMA；
- `dotprod / i8mm / sve / sme` 全部检测失败：A72/A53 没有这些 ARM 矩阵/向量扩展，CPU 只能吃普通 NEON + FMA —— 这是纯 CPU 推理的上限所在，也解释了后面为什么要上 NPU；
- `OpenMP TRUE`：多线程可用，`llama-cli -t <线程数>` 才有意义；
- `ccache not found`、`OpenSSL not found` 均为无害警告（只影响编译缓存和 llama-server 的 HTTPS）；
- 构建期间 `htop` 可见多个 `cc1plus` 进程、4 颗 A72 大核 100%、内存峰值约 2.7G：`-j 8` 并行编译正常工作，无需干预。

### Step 3：下载 Qwen3.5-2B 模型（Q4_K_M）

**目标**：从 hf-mirror 下载量化后的 GGUF 模型文件到 `models/`。

**为什么选 Qwen3.5-2B Q4_K_M**：2.27B 参数、262K 上下文、混合线性注意力（KV 缓存小）、默认不思考；Q4_K_M 约 1.28 GB，8G 内存板子余量充足；RKLLM 官方支持列表也包含 Qwen3.5 2B，后续上 NPU 可复用同一模型谱系。

**命令**：

```bash
cd ~/rk3576-llm-lab/models
curl -L -C - -o Qwen3.5-2B-Q4_K_M.gguf "https://hf-mirror.com/unsloth/Qwen3.5-2B-GGUF/resolve/main/Qwen3.5-2B-Q4_K_M.gguf"
```

参数说明：`-L` 跟随重定向，`-C -` 断点续传，`-o` 指定保存文件名。

**下载后校验**：

```bash
ls -lh Qwen3.5-2B-Q4_K_M.gguf
sha256sum Qwen3.5-2B-Q4_K_M.gguf
```

预期大小 `1280835840` 字节（约 1.28 GB），SHA256 应为：

```text
aaf42c8b7c3cab2bf3d69c355048d4a0ee9973d48f16c731c0520ee914699223
```

**实际输出**：

```text
100 1221M  100 1221M    0     0  17.1M      0  0:01:11  0:01:11 --:--:-- 24.3M
-rw-rw-r-- 1 a30317 a30317 1.2G Dec 26 03:46 Qwen3.5-2B-Q4_K_M.gguf
aaf42c8b7c3cab2bf3d69c355048d4a0ee9973d48f16c731c0520ee914699223  Qwen3.5-2B-Q4_K_M.gguf
```

**结论**：
- hf-mirror 速度约 17 MB/s，1.22 GiB 用时 71 秒；
- 文件大小与 SHA256 均与官方一致，模型文件完整可信；
- 注意 `curl -L` 第一行 `100 1056` 是跟随重定向的小响应，不是模型本体。

### Step 4：首次命令行对话

**目标**：用 `llama-cli` 加载 Qwen3.5-2B Q4_K_M，完成第一轮中文对话，观察启动日志与生成速度。

**命令**（待执行）：

```bash
cd ~/rk3576-llm-lab/src/llama.cpp
./build/bin/llama-cli -m ~/rk3576-llm-lab/models/Qwen3.5-2B-Q4_K_M.gguf -t 4 -c 4096
```

**踩坑**：1.2.0-dev（b13719）里 `-cnv` 已被移除，报 `error: invalid argument: -cnv`。新版交互模式默认就是对话模式（按模型自带 chat template 拼接 prompt），`--help` 中相关参数变为 `-st, --single-turn`（只跑一轮就退出）。排查方法：

```bash
./build/bin/llama-cli --help | grep -iE "conversation|single-turn|chat-template"
```

**实际输出（开启思考模式）**：

- 启动正常：`build : b1-525dba5`、`ftype : Q4_K - Medium`、`modalities : text`，出现 `>` 提示符；
- 问「你好」后输出 `[Start thinking]`，进入长篇 `Thinking Process`，反复自我纠错（"Wait... Let's..."），长时间不结束，看起来像卡死，实际仍在逐 token 生成。

**实际输出（`-rea off` 关闭思考，成功）**：

```text
> 你好
你好！有什么我可以帮助你的吗？

[ Prompt: 7.7 t/s | Generation: 5.4 t/s ]
```

**结论 / 踩坑**：
- 首次成功生成：模型加载正常、中文回答正常；
- **必须关思考**：1.2.0-dev 的 `llama-cli` 默认 `--reasoning auto` 会按模型模板打开 thinking（模板中 `enable_thinking=true` 才插入思考段），小模型在 CPU 上思考会极慢且容易陷入无限自我纠错；用 `-rea off` 关闭后秒出答案；
- 两个速度指标要分清：
  - `Prompt 7.7 t/s`：**prefill** 阶段（读入你的问题，一次性并行算），受算力限制；
  - `Generation 5.4 t/s`：**decode** 阶段（逐 token 生成），受内存带宽限制，是体感速度；
- 与同架构 RK3588 的公开实测（Qwen3.5-2B Q4_K_M 4 线程 decode 8.68 t/s）相比，RK3576 的 5.4 t/s 符合预期（大核为 A72，弱于 RK3588 的 A76）。

### Step 5：用 llama-bench 量化性能

**目标**：用 llama-bench 做可复现的基准测试（pp=prompt 处理、tg=token 生成），得到模型大小、参数量与标准差，作为后续调优/NPU 对比的基线。

**命令**（待执行）：

```bash
cd ~/rk3576-llm-lab/src/llama.cpp
./build/bin/llama-bench -m ~/rk3576-llm-lab/models/Qwen3.5-2B-Q4_K_M.gguf -t 4 -p 128 -n 64 -r 2
```

**实际输出**：

```text
| model                   |    size | params | backend | threads |  test |           t/s |
| ----------------------- | ------: | -----: | ------- | ------: | ----: | ------------: |
| qwen35 2B Q4_K - Medium | 1.18 GiB | 1.88 B | CPU     |       4 | pp128 | 8.56 ± 0.02   |
| qwen35 2B Q4_K - Medium | 1.18 GiB | 1.88 B | CPU     |       4 |  tg64 | 4.89 ± 0.07   |

build: 525dba5 (1)
```

**结论**：
- 稳定基线（4 线程）：**prefill 8.56 t/s，decode 4.89 t/s**（标准差值很小，结果稳定可信）；
- 权重体积 `1.18 GiB`（= 1.27 GB，与文件 1280835840 字节一致，注意 GiB 与 GB 的区别）；
- `params 1.88 B` 是 llama-bench 统计的可推理权重口径，低于模型公布的 2.27B（词嵌入等参数的统计口径差异，不影响部署）；
- 后续所有优化（改线程、换量化、上 NPU）都拿这组数字当对照组。

### Step 6：调优实验

**目标**：理解线程数与大小核调度的关系，找出这块板子的最优线程配置。

**实验 6.1：线程数 2 / 4 / 6 / 8 对比**（待执行）

```bash
./build/bin/llama-bench -m ~/rk3576-llm-lab/models/Qwen3.5-2B-Q4_K_M.gguf -t 2,4,6,8 -p 128 -n 64 -r 2
```

**实际输出**：

```text
| model                   |    size | params | backend | threads |  test |          t/s |
| ----------------------- | ------: | -----: | ------- | ------: | ----: | -----------: |
| qwen35 2B Q4_K - Medium | 1.18 GiB | 1.88 B | CPU     |       2 | pp128 |  4.46 ± 0.10 |
| qwen35 2B Q4_K - Medium | 1.18 GiB | 1.88 B | CPU     |       2 |  tg64 |  2.32 ± 0.02 |
| qwen35 2B Q4_K - Medium | 1.18 GiB | 1.88 B | CPU     |       4 | pp128 |  6.62 ± 0.08 |
| qwen35 2B Q4_K - Medium | 1.18 GiB | 1.88 B | CPU     |       4 |  tg64 |  3.19 ± 0.14 |
| qwen35 2B Q4_K - Medium | 1.18 GiB | 1.88 B | CPU     |       6 | pp128 |  8.47 ± 1.43 |
| qwen35 2B Q4_K - Medium | 1.18 GiB | 1.88 B | CPU     |       6 |  tg64 |  4.82 ± 0.14 |
| qwen35 2B Q4_K - Medium | 1.18 GiB | 1.88 B | CPU     |       8 | pp128 | 10.04 ± 0.10 |
| qwen35 2B Q4_K - Medium | 1.18 GiB | 1.88 B | CPU     |       8 |  tg64 |  3.98 ± 0.13 |
```

**观察与结论**：
- **prefill（pp）随线程数单调上升**：4.46 → 6.62 → 8.47 → 10.04，说明 prefill 是计算密集型，能吃到更多核心；
- **decode（tg）不随线程数单调**：2.32 → 3.19 → 4.82 → 3.98，6 线程最好、8 线程反而回落到 3.98。原因是 8 线程会用到 4 颗 A53 小核，解码每步都要线程同步（OpenMP barrier），慢核拖住快核；
- **⚠️ 数据可复现性存疑**：同一 `-t 4` 配置在 Step 5 测得 8.56 / 4.89，本次只有 6.62 / 3.19，差异巨大。需排查 CPU 调频策略（governor）、温度降频、后台负载等干扰因素后再下结论。

**实验 6.2：排查性能波动原因**（待执行）

检查 CPU 调频策略、温度、后台负载。

```bash
grep . /sys/devices/system/cpu/cpufreq/policy*/scaling_governor
grep . /sys/class/thermal/thermal_zone*/temp
ps -eo pcpu,comm --sort=-pcpu | head
```

**实际输出**：

```text
/sys/devices/system/cpu/cpufreq/policy0/scaling_governor:ondemand
/sys/devices/system/cpu/cpufreq/policy4/scaling_governor:ondemand

thermal_zone0..5/temp: 48076 ~ 50846   （约 48~51℃，未降频）

%CPU COMMAND
 119 llama-cli
12.8 mpv
 8.8 zsh
 7.7 htop
 7.7 node
 4.1 node
 3.1 harness-server
 3.0 gnome-shell
 2.8 irq/117-rtw89_pci
```

**结论（性能波动的三个原因）**：
1. **有残留的 `llama-cli` 后台进程在跑，占 119% CPU**（之前的对话会话没退出），直接抢走一个多核心 —— 这是主因；另外 `mpv` 在放视频，也占 12.8%；
2. **CPU 调频策略是 `ondemand`**，频率随负载动态升降，基准测试期间容易引入波动；
3. 温度 48~51℃ 正常，不是降频导致。

**处理办法**：
- `pkill llama-cli` 杀掉残留对话进程，关掉 mpv；
- 基准测试期间把 governor 切到 `performance`（重启后失效）：

```bash
cd /sys/devices/system/cpu/cpufreq
echo performance | sudo tee policy*/scaling_governor
cd ~
```

- 然后重跑 `-t 2,4,6,8` 对比，数据才可信。

**清理环境 + performance 调频后的重测结果**：

```text
| model                   |    size | params | backend | threads |  test |          t/s |
| ----------------------- | ------: | -----: | ------- | ------: | ----: | -----------: |
| qwen35 2B Q4_K - Medium | 1.18 GiB | 1.88 B | CPU     |       2 | pp128 |  4.56 ± 0.00 |
| qwen35 2B Q4_K - Medium | 1.18 GiB | 1.88 B | CPU     |       2 |  tg64 |  3.03 ± 0.00 |
| qwen35 2B Q4_K - Medium | 1.18 GiB | 1.88 B | CPU     |       4 | pp128 |  8.53 ± 0.03 |
| qwen35 2B Q4_K - Medium | 1.18 GiB | 1.88 B | CPU     |       4 |  tg64 |  4.89 ± 0.03 |
| qwen35 2B Q4_K - Medium | 1.18 GiB | 1.88 B | CPU     |       6 | pp128 |  9.70 ± 0.00 |
| qwen35 2B Q4_K - Medium | 1.18 GiB | 1.88 B | CPU     |       6 |  tg64 |  5.12 ± 0.04 |
| qwen35 2B Q4_K - Medium | 1.18 GiB | 1.88 B | CPU     |       8 | pp128 | 10.17 ± 0.10 |
| qwen35 2B Q4_K - Medium | 1.18 GiB | 1.88 B | CPU     |       8 |  tg64 |  4.11 ± 0.10 |
```

**结论**：
- 结果与 Step 5 基线完全一致（`-t 4`：8.53 / 4.89），标准差极小，数据可信；
- **decode 最优是 6 线程（5.12 t/s）**，4 线程 4.89，8 线程掉到 4.11（小核拖累同步）；
- prefill 则随线程数一路涨到 10.17（8 线程），计算密集场景可用满 8 核；
- 性能测试守恒定律：**测之前先确认没有残留进程、关掉无关负载、固定调频策略**。

**实验 6.3：大核绑定（taskset）**

先确认大小核归属：

```text
/sys/devices/system/cpu/cpufreq/policy0/related_cpus:0 1 2 3   # A53 小核
/sys/devices/system/cpu/cpufreq/policy4/related_cpus:4 5 6 7   # A72 大核
```

```bash
taskset -c 4-7 ./build/bin/llama-bench -m ~/rk3576-llm-lab/models/Qwen3.5-2B-Q4_K_M.gguf -t 4 -p 128 -n 64 -r 2
```

```text
| qwen35 2B Q4_K - Medium | 1.18 GiB | 1.88 B | CPU | 4 | pp128 | 8.52 ± 0.03 |
| qwen35 2B Q4_K - Medium | 1.18 GiB | 1.88 B | CPU | 4 |  tg64 | 4.97 ± 0.17 |
```

**结论**：对比未绑定的 8.53 / 4.89，差异在噪声范围内（tg 标准差 ±0.17），说明默认调度器本来就把 4 个线程安排在 4 颗大核上，**绑定大核收益可忽略**，日常用 `-t 4` 或 `-t 6`（decode 5.12）即可。

**Step 6 总结（CPU 侧最优配置）**：
- decode 最优：`-t 6`（5.12 t/s）> `-t 4`（4.89）> `-t 8`（4.11）；prefill 用 8 线程最快但不影响体感；
- 必关思考：`-rea off`；
- 基准测试前：杀掉残留进程、关播放器、切 `performance` 调频。

### Step 7：进阶——RKLLM 上 NPU

**目标**：用 Rockchip 官方 RKLLM 运行时，把同一个 Qwen3.5-2B 模型放到 NPU 上跑，对比 CPU 的 5 t/s。

**思路（为什么这样选）**：
- CPU 只有 4 颗 A72 + NEON，且没有 dotprod/i8mm；板子有 6 TOPS 的 RKNPU，但 llama.cpp 的 CPU 后端完全没用到它；
- RKLLM 模型需要 **x86 上用 rkllm-toolkit 转换**，板端无法直接转；所以走「**下载官方/社区预转换好的 RK3576 模型 + 板端跑 `librkllmrt.so`**」路线，不需要 x86 电脑、不需要 Docker；
- 推理脚本用 Python `ctypes` 直接调 `librkllmrt.so`（官方 Flask demo 就是这么做的），板子上已有 Python 3 和 gcc，最简单。

**选型**：
- 运行时：`airockchip/rknn-llm` 的 `release-v1.3.1` 分支的 `librkllmrt.so`（7,674,816 字节，支持 RK3576；向下兼容旧 toolkit 模型）；
- 模型：`RKNNAI/RK3576-LLM-Qwen3.5-2B` 的 `Qwen3.5-2B-w4a16-2-2048`（w4a16 量化、2 核 NPU、2K 上下文，toolkit v1.2.4，2,257,841,070 字节，SHA256 `93e2822d4c8a46412c7cbdceddfd9a17e10e66cb82f9986907ac5b547a5a6dd5`）；
- 板端 NPU 特征（已确认）：RK3576 没有 `/dev/rknpu`，NPU 以 DRM 设备形式出现（本机为 `/sys/class/drm/card0`，驱动 `RKNPU`），当前用户已属于 `render` 组可免 root 访问；NPU devfreq 已在最高档 950 MHz；内核 rknpu 驱动 0.9.8；`/dev/dri/renderD128` 为 NPU 渲染节点。

#### 7.1 检查 NPU 硬件与权限

```bash
ls /dev/dri/
readlink /sys/class/drm/card0/device/driver
groups
cat /sys/class/devfreq/27700000.npu/cur_freq
```

**预期**：看到 `/dev/dri/renderD128` 等节点；驱动指向 `RKNPU`；`groups` 包含 `render`；频率 `950000000`。

**实际输出**：

```text
by-path  card0  card1  card2  renderD128  renderD129  renderD130
../../../bus/platform/drivers/RKNPU
a30317 tty disk dialout sudo audio video plugdev games users netdev bluetooth render input systemd-journal gpio
950000000
```

**结论**：NPU 硬件、驱动（RKNPU，card0）、render 组权限、满频 950 MHz 全部就绪。

#### 7.2 下载并验证 RKLLM 运行时

目标目录：`~/rk3576-llm-lab/runtime/`（不入库）。

```bash
mkdir -p ~/rk3576-llm-lab/runtime
cd ~/rk3576-llm-lab/runtime
curl -L -o librkllmrt.so "https://gh-proxy.com/https://raw.githubusercontent.com/airockchip/rknn-llm/release-v1.3.1/rkllm-runtime/Linux/librkllm_api/aarch64/librkllmrt.so"
ls -l librkllmrt.so && file librkllmrt.so && ldd librkllmrt.so
```

**预期**：大小为 `7674816` 字节；`ELF 64-bit LSB shared object, ARM aarch64`；`ldd` 无 "not found"。

**备用地址**（gh-proxy.com 失效时）：`https://tvv.tw/https://raw.githubusercontent.com/airockchip/rknn-llm/release-v1.3.1/rkllm-runtime/Linux/librkllm_api/aarch64/librkllmrt.so`

**实际输出**：

```text
100 7494k  100 7494k  0  0  6455k  0  0:00:01 0:00:01 --:--:-- 6461k
-rw-rw-r-- 1 a30317 a30317 7674816 Dec 26 04:45 librkllmrt.so
librkllmrt.so: ELF 64-bit LSB shared object, ARM aarch64, version 1 (SYSV), dynamically linked, stripped
libgomp.so.1 / libpthread.so.0 / libstdc++.so.6 / libdl.so.2 / libm.so.6 / libgcc_s.so.1 / libc.so.6  => 全部找到
```

**结论**：运行时大小、架构、依赖全部符合预期，可以加载。

#### 7.3 下载并校验 RKLLM 模型（Qwen3.5-2B w4a16，2.25 GB）

```bash
cd ~/rk3576-llm-lab/models
curl -L -C - -o Qwen3.5-2B-w4a16-2-2048.rkllm "https://hf-mirror.com/RKNNAI/RK3576-LLM-Qwen3.5-2B/resolve/main/Qwen3.5-2B-w4a16-2-2048/Qwen3.5-2B.rkllm"
sha256sum Qwen3.5-2B-w4a16-2-2048.rkllm
```

**预期**：`2257841070` 字节；SHA256 `93e2822d4c8a46412c7cbdceddfd9a17e10e66cb82f9986907ac5b547a5a6dd5`。

**实际输出**：

```text
100 2143M  100 2143M  0  0  21.8M  0  0:01:38 0:01:38 --:--:-- 24.0M
-rw-rw-r-- 1 a30317 a30317 2257841070 Dec 26 04:48 Qwen3.5-2B-w4a16-2-2048.rkllm
93e2822d4c8a46412c7cbdceddfd9a17e10e66cb82f9986907ac5b547a5a6dd5  Qwen3.5-2B-w4a16-2-2048.rkllm
```

**结论**：体积与 SHA256 和官方 `SHA256SUMS` 完全一致。

**补充：为什么 `.rkllm` 是 2.25 GB，比 GGUF Q4 的 1.28 GB 大？**
- RKLLM 的 w4a16 只把权重矩阵量化到 4 bit，词嵌入/输出层等仍保留 16 bit（Qwen3.5 词表很大，这一块占不少）；
- 同时模型文件里还打包了 RKLLM 运行时需要的图信息、量化参数等元数据；
- 这是端侧两种路线不同的取舍：GGUF 追求最小体积，RKLLM 追求 NPU 能直接执行。

#### 7.4 ctypes 脚本跑通 NPU 推理

**原理**：官方 RKLLM 运行时是 `librkllmrt.so`，它导出了 C API（`rkllm_init` / `rkllm_run` / `rkllm_destroy` / `rkllm_set_chat_template`）。Python 的 `ctypes` 可以直接加载 `.so` 并按 C 头文件 `rkllm.h` 里的布局声明结构体，不需要编译 C++ demo。

脚本位置：`scripts/rkllm_chat.py`（基于 `rkllm.h` 的 `release-v1.3.1` 版本声明结构体）。

**运行**：

```bash
cd ~/rk3576-llm-lab
```

```bash
python3 scripts/rkllm_chat.py "你好，请用一句话介绍你自己"
```

**实际输出**：

```text
I rkllm: rkllm-runtime version: 1.3.1, rknpu driver version: 0.9.8, platform: RK3576
I rkllm: loading rkllm model from /home/a30317/rk3576-llm-lab/models/Qwen3.5-2B-w4a16-2-2048.rkllm
I rkllm: rkllm-toolkit version: 1.2.4b3, max_context_limit: 2048, npu_core_num: 2, target_platform: RK3576, model_dtype: W4A16
I rkllm: Enabled cpus: [4, 5, 6, 7]
I rkllm: Enabled cpus num: 4
I rkllm: Using mrope
[rkllm_init] ret=0, 耗时 4.97s, 线程数=4, CPU mask=0xf0
I rkllm: Reset chat template:
I rkllm: System_prompt: <|im_start|>system\nYou are a helpful assistant.<|im_end|>\n
I rkllm: Prompt_prefix: <|im_start|>user\n
I rkllm: Prompt_postfix: <|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n
W rkllm: Calling rkllm_set_chat_template will disable the internal automatic chat template parsing, including enable_thinking. Make sure your custom prompt is complete and valid.
我是 Qwen3.5，由阿里巴巴通义实验室研发的超大规模语言模型。
[RKLLM/NPU] 首token 1.56s | prefill 18.77 t/s (29 tok) | decode 6.85 t/s (18 tok) | 内存 1488 MB | 总耗时 4.19s
```

**逐条解读**：
- `rkllm-runtime version: 1.3.1, rknpu driver version: 0.9.8, platform: RK3576`：运行时、内核驱动、芯片三者匹配；
- `rkllm-toolkit version: 1.2.4b3, max_context_limit: 2048, npu_core_num: 2, model_dtype: W4A16`：模型是 toolkit 1.2.4 转的，runtime 1.3.1 向下兼容；NPU 双核协同；w4a16 量化；
- `Enabled cpus: [4, 5, 6, 7]`：脚本里设的 CPU mask `0xf0` 生效，只让 4 颗 A72 大核参与；
- `Using mrope`：Qwen3.5 的多模态位置编码（纯文本也走这套路径）；
- `rkllm_init ret=0, 4.97s`：加载成功，仅 5 秒；
- 警告 `Calling rkllm_set_chat_template will disable the internal automatic chat template parsing...`：自定义模板后，运行时的自动模板/思考开关失效，由我们自己的模板决定——因为模板里已写入空的 `<think></think>` 段，所以**没有出现思考内容**，直接给出答案；
- 首轮性能：首 token 1.56s，prefill 18.77 t/s，decode 6.85 t/s，内存 1488 MB。

**首次结论（NPU vs CPU，同一模型 Qwen3.5-2B）**：

| 指标 | CPU llama.cpp（4 线程，基准） | NPU RKLLM（首测） | 倍数 |
|---|---|---|---|
| prefill | 8.53 t/s | 18.77 t/s | ≈2.2× |
| decode | 4.89 t/s | 6.85 t/s | ≈1.4× |
| 内存 | ~1.3 GB | 1488 MB | 接近 |

注意：本次只生成了 18 个 token，样本太短，还有首轮热身、调度波动因素，需要**长回答 + 多次重复**才能得到可靠结论。NPU 6.85 t/s 也低于 RK3576 跑 Qwen2.5-1.5B 的公开参考（11~19 t/s），可能原因：Qwen3.5-2B 的混合线性注意力结构对 NPU 不算友好、w4a16 反量化开销、输出太短等，后面可以验证。

#### 7.5 公平对比实验（待执行）

1. 长回答测 NPU：`python3 scripts/rkllm_chat.py "请用大约100个字介绍一下什么是端侧大模型部署"`，重复 2~3 次；
2. 与 CPU 基准（decode 4.89 t/s）和 NPU 首测（6.85 t/s）对照；
3. 可选：测试 `RKLLM_THREADS=8`、`--npu` 性能观察。

**实际输出**：

```text
首token 0.87s | prefill 41.80 t/s (36 tok) | decode 6.69 t/s (63 tok) | 内存 1488 MB | 总耗时 10.30s
```

两次 NPU 测速对比：

| 测试 | 生成长度 | prefill | decode |
|---|---|---|---|
| 首测（短问 18 tok） | 18 tok | 18.77 t/s | 6.85 t/s |
| 长答（63 tok） | 63 tok | 41.80 t/s | 6.69 t/s |

**结论**：
- decode 稳定在 **6.7~6.85 t/s**，与生成长度无关，可信；
- prefill 从 18.77 提升到 41.80 t/s，首轮明显含冷启动/热身因素，长测更接近真实；
- 对比 CPU llama.cpp 基准（prefill 8.53 / decode 4.89）：**NPU 在 prefill 上快约 5 倍，decode 上快约 1.4 倍**。

## 最终总结：CPU vs NPU（同一模型 Qwen3.5-2B）

| 指标 | CPU（llama.cpp，Q4_K_M，4 线程，大核） | NPU（RKLLM，w4a16，2 核，4 线程大核） |
|---|---|---|
| 模型文件 | 1.28 GB（GGUF） | 2.25 GB（rkllm） |
| 运行时 | 源码编译 llama.cpp | 预编译 librkllmrt.so |
| prefill（读 prompt） | 8.53 t/s | 41.80 t/s（≈5×） |
| decode（体感速度） | 4.89 t/s | 6.69~6.85 t/s（≈1.4×） |
| 进程内存 | ~1.3 GB | 1488 MB |
| 思考模式 | 需 `-rea off` | 自定义模板里塞空 `<think>` 段 |
| 生态成熟度 | 极高、量化档位多、可自行转换 | 依赖厂商工具链，模型需预转换（x86/Docker） |

**为什么 NPU 的 decode 提升没有 prefill 那么大？**
- prefill 是大量矩阵并行计算，NPU 的算力优势能充分发挥（5 倍）；
- decode 每生成一个 token 都要把全部权重从 DDR 读一遍，是**内存带宽受限**；NPU 和 CPU 共享同一条 DDR 通道，且 RKLLM 模型体积更大（2.25 GB），所以带宽瓶颈决定了 decode 只提升约 1.4 倍；
- 这也解释了为什么"上 NPU"不等于"飞快"：端侧 LLM 的 decode 速度最终受限于内存带宽；想再快只能换更小模型（如 Qwen3.5-0.8B）或更小的量化/模型。

## 后续可以玩的方向

- Qwen3.5-0.8B：CPU/GPU/NPU 三种跑法对比（decode 预计翻倍）；
- `llama-server` / RKLLM Flask server：做成 OpenAI 兼容 API，局域网调用；
- 结合视觉模型（mmproj / vision rknn）做图文问答；
- 语音助手全链路（ASR + LLM + TTS）。
