# 增量学习点 — 第三轮深度分析

> 本文档记录在制定复现 plan 过程中，对比前两轮分析新发现的技术细节和认知增量。

---

## 一、架构层面的新认知

### 1.1 "本地编排 + 远程推理" 的微服务架构

**前两轮认知**：知道系统有 Embedding/Reranker/LLM 等组件

**本轮增量**：理解了系统的核心架构模式——**主应用本身不直接加载任何模型**

```
FastAPI 主进程 (CPU)
├── HTTP → Embedding 服务 (独立进程/Docker, GPU 0)
├── HTTP → HiChunk vLLM 服务 (独立进程/Docker, GPU 1)
├── HTTP → OCR 服务 (独立进程/Docker, GPU 2)
├── HTTP → Reranker API (远程)
├── HTTP → LLM API (远程)
└── 本地: ChromaDB + SQLite + MinIO
```

**为什么这样设计**：
1. **关注点分离**：主应用只负责编排和路由，不关心模型推理细节
2. **独立扩缩容**：Embedding/QPS高可以多部署几个实例
3. **故障隔离**：一个GPU服务挂了，其他功能不受影响
4. **部署灵活性**：三个GPU服务可以部署在不同机器上

**前两轮的盲点**：没有意识到 `start.sh` 只启动 uvicorn，GPU 模型是独立服务

### 1.2 项目没有训练代码

**前两轮认知**：看到 `pyproject.toml` 有 `rl` 依赖组，`configs/agents/examples/rl_train/` 有配置文件，以为有RL训练代码

**本轮增量**：
- `rl` 依赖组只有 `aiolimiter`（速率限制器）和 `tencentcloud-sdk-python`（腾讯云SDK），都是**API调用工具**
- `rl_train/` 下的 yaml 是**用于收集训练 trajectory 的 Agent 配置**，不是训练脚本
- 代码中搜索 `torch`, `Trainer`, `peft`, `trl` 等训练关键词，**零匹配**
- 唯一相关的是 `base_benchmark.py` 中的 TODO 注释：`# TODO: wrap the data like @verl / @torch`

**正确理解**：项目是纯推理/评测/知识构建系统。RL后训练需要用外部框架（verl/TRL/OpenRLHF），项目提供的是**数据收集能力**（Agent 执行轨迹）和**评测能力**（Judge 框架）

### 1.3 OCR 是预处理而非实时处理

**前两轮认知**：以为文件上传时实时调用 OCR 模型

**本轮增量**：
- 代码中 OCR 的实际调用链：文件上传 → MinIO 存储 → **预处理**（OCR + Chunk + 元数据提取）→ 派生文件存入 MinIO `sysfile` bucket
- 知识构建时只是**读取预处理好的派生文件**，不再调用 OCR
- OCR 和 Chunk 使用 `asyncio.Semaphore(2)` 限制并发，但处理是**上传时一次性完成**

---

## 二、部署层面的新认知

### 2.1 HiChunk 部署的复杂度

**前两轮认知**：知道 HiChunk 用 vLLM 部署，是 MoE 模型

**本轮增量**：
- 必须**手动注册自定义模型到 vLLM**：把 `utu_v1.py` 和 `registry.py` 复制到 vLLM 安装目录的 `vllm/model_executor/models/`
- 版本依赖严格：`torch==2.7.0` + `vllm==0.9.1` + `transformers==4.53.0` + `liger_kernel`
- 必须加 `--enforce-eager`（禁用 torch compile）和 `--trust-remote-code`
- 模型架构是 `UTUV1ForCausalLM`，包含 MLA (Multi-head Latent Attention) 和 MoE
- 需要独立的 Python 3.12 虚拟环境

**为什么这么复杂**：HiChunk 是腾讯自研的模型架构，不是标准的 LLaMA/GPT 架构，vLLM 默认不支持，需要注册自定义模型类

### 2.2 Flash Attention 是 OCR 的硬依赖

**前两轮认知**：知道 OCR 需要 GPU

**本轮增量**：
- Flash Attention V2 是**强制依赖**，不是可选优化
- 安装方式是平台特定的 wheel 文件：`flash_attn-2.7.4.post1+cu12torch2.6cxx11abiFALSE-cp310-cp310-linux_x86_64.whl`
- 只支持 CUDA 12.x + Python 3.10 + PyTorch 2.6 + Linux x86_64
- 不能用 CPU 推理，Flash Attention 只支持 CUDA

### 2.3 Embedding 服务的 CPU fallback

**前两轮认知**：以为 Embedding 必须 GPU

**本轮增量**：Embedding 服务代码中有明确的设备自动选择：
```python
if torch.cuda.is_available():
    self.device = torch.device(f"cuda:{gpu_id}")
elif torch.backends.mps.is_available():
    self.device = torch.device("mps")
else:
    self.device = torch.device("cpu")
```

文档也标注了"仅 CPU 模式"。这意味着 Embedding 是唯一可以纯 CPU 运行的 GPU 组件。

### 2.4 端口冲突和并发限制

**前两轮认知**：知道各服务有端口配置

**本轮增量**：
- 三个 GPU 服务**默认都用 8501 端口**，同一机器部署必须分配不同端口
- OCR 使用 `asyncio.Lock()` 串行处理 + `asyncio.Semaphore(2)` 限制并发
- HiChunk vLLM 的 `--max-num-batched-tokens 32768` 控制批处理上限

---

## 三、评测层面的新认知

### 3.1 评测完全不需要本地 GPU

**前两轮认知**：知道有评测框架，但不确定 Judge 模型怎么运行

**本轮增量**：
- **Rollout**（Agent执行）：通过远程 LLM API（`UTU_LLM_BASE_URL`）
- **Judge**（答案判定）：通过远程 Judge API（`JUDGE_LLM_BASE_URL`）
- **规则匹配**（部分场景）：纯 CPU 字符串操作
- 评测的并发瓶颈在**远程 API 的 rate limit**，不在本地 GPU

### 3.2 评测的断点续跑机制

**前两轮认知**：知道有 `exp_id` 概念

**本轮增量**：
- `exp_id` 实现了**实验隔离**：不同实验的样本互不干扰
- `stage` 字段实现了**分步执行**：`init → rollout → judged`
- 可以 `--step rollout` 只跑 rollout，`--step judge` 只跑 judge
- 增量评测：如果 `exp_id` 已存在，自动加载已有数据

### 3.3 评测指标的计算细节

**前两轮认知**：知道有 Accuracy、NDCG 等指标

**本轮增量**：
- **Accuracy 计算排除 invalid**：`judged_response == "invalid"` 的样本不参与 accuracy 计算
- **校准误差**（Calibration Error）：衡量模型"信心"与实际准确率的偏差，公式是加权平均 `|accuracy - avg_confidence|`
- **分级指标**：按难度等级分别计算 accuracy，暴露模型在不同难度下的表现差异
- **Judge 的两步判定**：先精确匹配，不命中再调用 LLM 做语义判断

### 3.4 工具使用分析脚本

**前两轮认知**：不知道有工具分析能力

**本轮增量**：
- `scripts/analysis/tool_usage.py` 可以解析 trajectory 中的 tool_calls
- 统计：总轮次、工具调用频次分布、平均每轮工具调用数
- 这个脚本对理解 Agent 行为模式非常有价值

---

## 四、存储层面的新认知

### 4.1 ChromaDB 的孤立目录清理

**前两轮认知**：知道 ChromaDB 做向量存储

**本轮增量**：
- `ChromaStore.cleanup_orphaned_directories()` 方法可以清理孤立的 segment 目录
- 工作原理：从 `chroma.sqlite3` 查询活跃 segment UUID → 遍历物理目录 → 删除不在活跃列表中的 UUID 目录
- 这是处理 ChromaDB 异常退出后残留数据的重要工具

### 4.2 FAISS 的删除局限

**前两轮认知**：知道支持 ChromaDB 和 FAISS 两种后端

**本轮增量**：
- FAISS 不支持高效删除：删除只从映射中移除记录，**索引本身不重建**
- 删除后搜索仍可能返回已删除结果（但会被映射过滤）
- 搜索时有过滤器会扩大检索范围：`search_k = top_k * 10 if filters else top_k`

### 4.3 MinIO 的双 bucket 设计

**前两轮认知**：知道用 MinIO 存文件

**本轮增量**：
- **`ufile` bucket**：存储用户上传的原始文件
- **`sysfile` bucket**：存储系统派生文件（OCR markdown、layout图、Chunk 文件）
- 这种分离设计便于：独立管理权限、独立清理策略、独立监控

---

## 五、Agent 执行层面的新认知

### 5.1 Workforce 的反思重试机制

**前两轮认知**：知道 WorkforceAgent 有重试

**本轮增量**：
- 重试不是简单重复，而是**带反思的重试**
- 失败后 LLM 生成反思："失败原因是..."
- 反思结果存入 `reflection_history`
- 下次重试时注入 prompt："之前的反思：..."
- 这比简单的重试更智能，能从错误中学习

### 5.2 事件队列的优雅关闭

**前两轮认知**：知道用 `asyncio.Queue` 做流式输出

**本轮增量**：
- `QueueCompleteSentinel` 是一个特殊标记对象，表示队列结束
- **无论成功还是失败**，`finally` 中都确保 `QueueCompleteSentinel` 入队
- 这防止了消费者永远阻塞在 `queue.get()` 上
- 异常通过 `_stored_exception` 存储，在消费者退出时重新抛出

### 5.3 记忆操作的静默降级

**前两轮认知**：知道记忆系统有容错

**本轮增量**：
- 记忆检索和存储被 `try/except` 包裹，失败**仅记录 warning 日志**，不中断主流程
- 这是一个重要的设计决策：宁可丢失记忆功能，也不能阻断用户的正常问答
- 但也意味着：记忆系统的错误可能被静默忽略，需要通过日志监控发现

---

## 六、监控和追踪层面的新认知

### 6.1 双通道追踪设计

**前两轮认知**：知道有 Phoenix 追踪

**本轮增量**：
- **OTel + Phoenix 通道**：完整的 LLM/Tool/Agent span 属性，用于可视化分析
- **DB 追踪通道**：持久化到 MySQL/SQLite，用于程序化查询
- 两个通道**独立运行**，互不依赖
- trace_id 映射：openai-agents 的 trace_id 通过 metadata 存储在 Phoenix 中，实现关联

### 6.2 Token 使用量的细分追踪

**前两轮认知**：知道有 token 统计

**本轮增量**：追踪系统记录了非常细粒度的 token 信息：
```
LLM_TOKEN_COUNT_PROMPT: 输入 token
LLM_TOKEN_COUNT_COMPLETION: 输出 token
LLM_TOKEN_COUNT_TOTAL: 总 token
LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_READ: 缓存读取 token
LLM_TOKEN_COUNT_COMPLETION_DETAILS_REASONING: 推理 token
```

但这些只在追踪层，**应用层没有聚合和限制**——这是一个关键的改进点。

### 6.3 监控系统的局限

**前两轮认知**：知道有 `/health` 和 `/monitor` 端点

**本轮增量**：
- 监控**没有时序数据存储**：只看当前状态，无法看历史趋势
- **没有告警机制**：指标异常时不会自动通知
- **没有自动清理**：MinIO 的 `cleanup_old_objects()` 需要手动调用
- SQLiteMonitor 的 `vacuum_database()` 需要手动触发

---

## 七、配置系统的新认知

### 7.1 Hydra 的 defaults 组合机制

**前两轮认知**：知道用 YAML 配置

**本轮增量**：
- Hydra 的 `defaults` 实现了**配置组合**：`/model/base@orchestrator_model` 把 model 配置注入到 orchestrator_model 字段
- `@package _global_` 表示配置应用到全局
- `_self_` 控制自身配置的合并顺序
- 这使得配置可以高度模块化和复用

### 7.2 环境变量的安全处理

**前两轮认知**：知道用 `${oc.env:VAR}` 引用环境变量

**本轮增量**：
- OmegaConf 在加载时自动解析 `${oc.env:...}` 占位符
- 敏感字段（`api_key`, `base_url`）在 `__repr__` 中会脱敏
- `.env` 文件通过 `python-dotenv` 加载，`start.sh` 中 `source .env`

---

## 八、复现过程中的关键认知

### 8.1 最小可行部署是纯 API 模式

**核心发现**：即使没有 GPU，也可以通过纯 API 模式运行系统的核心功能（问答、检索、编排）。GPU 组件（Embedding/OCR/HiChunk）都是可选的增强。

### 8.2 模型下载是最大的时间瓶颈

**核心发现**：Youtu-HiChunk 的 MoE 模型可能很大（多个 safetensors 分片），在网络不好的情况下下载可能需要数小时。建议提前下载或使用镜像。

### 8.3 vLLM 自定义模型注册是最大坑

**核心发现**：需要手动修改 vLLM 的源码注册自定义模型，这在 vLLM 版本更新时可能失效。建议使用 Docker 镜像避免环境冲突。

### 8.4 评测结果的可复现性依赖 API 稳定性

**核心发现**：评测结果依赖远程 LLM API 的输出。不同时间、不同 API 版本可能导致结果略有差异。建议：
- 记录评测时的 API 版本和模型版本
- 使用 `exp_id` 隔离不同实验
- 保存原始评测数据用于对比

---

## 九、面试角度的增量价值

### 9.1 可以讲的"踩坑故事"

| 坑 | 场景 | 解决方案 | 面试价值 |
|----|------|---------|---------|
| vLLM自定义模型注册 | HiChunk部署 | 手动修改registry.py | 展示动手能力 |
| Flash Attention安装 | OCR部署 | 找对wheel版本 | 展示环境配置经验 |
| 同步调用阻塞事件循环 | 系统变慢 | asyncio.to_thread包装 | 展示异步编程理解 |
| ChromaDB负分数 | 检索结果为空 | threshold<=0时跳过过滤 | 展示问题定位能力 |

### 9.2 可以展示的系统设计能力

1. **微服务架构**：GPU模型作为独立服务，通过HTTP API调用
2. **优雅降级**：Rerank失败→纯Embedding；HiChunk失败→通用LLM分块
3. **增量构建**：三重hash校验避免重复处理
4. **记忆系统**：四层架构+技能学习+自动淘汰
5. **评测体系**：四阶段流水线+断点续跑+多维度指标

---

*本文档基于第三轮复现 plan 制定过程中的增量分析，最后更新：2026 年 6 月*
