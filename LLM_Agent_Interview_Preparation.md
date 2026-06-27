# LLM & Agent 应用面试准备指南 — 基于 Youtu-RAG 项目

> 本文档基于对 Youtu-RAG 项目的深度代码分析，整理了 LLM 算法实习面试中可能考察的核心知识点、深度问题和回答思路。

---

## 目录

- [一、项目介绍模板](#一项目介绍模板)
- [二、RAG 系统核心考察点](#二rag-系统核心考察点)
- [三、Agent 架构与编排考察点](#三agent-架构与编排考察点)
- [四、记忆系统考察点](#四记忆系统考察点)
- [五、检索优化与向量数据库考察点](#五检索优化与向量数据库考察点)
- [六、LLM 应用工程考察点](#六llm-应用工程考察点)
- [七、后训练与微调相关考察点](#七后训练与微调相关考察点)
- [八、代码细节深挖问题](#八代码细节深挖问题)
- [九、场景题与开放性问题](#九场景题与开放性问题)
- [十、技术名词速查表](#十技术名词速查表)

---

## 一、项目介绍模板

### 1.1 一分钟版本

> Youtu-RAG 是腾讯优图实验室开源的新一代 Agentic RAG 系统，基于"本地部署 + 自主决策 + 记忆驱动"范式。相比传统 RAG 的固定 pipeline（离线切块→向量检索→拼接生成），我们实现了让 Agent 自主决定**是否检索、如何检索、何时调用记忆**。系统支持 8+ 种 Agent（KB Search、Text2SQL、Excel Agent 等），采用 Planner-Worker-Reporter 编排模式处理复杂任务，并设计了四层记忆机制（working/episodic/procedural/semantic）实现 QA 经验的持续学习。

### 1.2 三分钟版本（STAR 法则）

**Situation**: 传统 RAG 系统存在三大瓶颈：隐私风险（数据需上传云端）、记忆缺失（每次对话独立）、检索僵化（固定 pipeline 无法适应多样化问题）。

**Task**: 构建一个具备自主决策能力的本地化 RAG 系统，支持多种数据源（PDF/Excel/数据库），能根据问题类型自动选择最优检索策略。

**Action**:
- 设计了分层 Agent 架构：SimpleAgent → OrchestratorAgent → OrchestraReactSqlAgent，支持从简单对话到复杂多步推理
- 实现了两阶段检索（Embedding Recall + Rerank），支持时间感知的元数据检索
- 设计了四层记忆系统 + 技能学习机制，Agent 可以从成功经验中提取可复用技能
- 使用 HiChunk 语义分块替代固定长度切分，保留文档层级结构

**Result**: 在 Text2SQL 任务上相比 Vanna baseline 提升 24-34 个百分点，在长文档 QA 上相比 Naive Retrieval 提升 5-15 个百分点。

### 1.3 关键技术亮点（面试时主动提及）

| 亮点 | 一句话描述 | 考察深度 |
|------|-----------|---------|
| **HiChunk 语义分块** | 用 LLM 识别文档语义边界，生成多层级 Markdown 标题结构 | ⭐⭐⭐ |
| **两阶段检索** | 先粗召回 top_k×3 候选，再用 Reranker 精排 | ⭐⭐⭐ |
| **时间感知检索** | LLM 分析查询时间意图，自动构建时间范围过滤器 | ⭐⭐ |
| **四层记忆系统** | working/episodic/procedural/semantic，仿照人类认知 | ⭐⭐⭐ |
| **Planner-Worker-Reporter** | 经典编排模式，支持任务分解、并行执行、结果汇总 | ⭐⭐ |
| **技能学习** | 从成功执行轨迹中提取可复用技能，存入 procedural memory | ⭐⭐ |

---

## 二、RAG 系统核心考察点

### 2.1 传统 RAG vs Agentic RAG

**面试问题**: "传统 RAG 有什么问题？你们的 Agentic RAG 是怎么解决的？"

**回答框架**:

```
传统 RAG 的三大瓶颈：
1. 检索僵化：固定 pipeline（query → retrieve → generate），无法根据问题复杂度动态调整
2. 记忆缺失：每次对话独立，无法从历史 QA 中学习
3. 单一检索：只支持向量检索，无法处理结构化数据（Excel/SQL）

Youtu-RAG 的解决方案：
1. 自主决策：Agent 根据问题类型判断是否需要检索、用什么工具检索
   - 简单闲聊 → 直接回答
   - 知识问答 → KB Search Agent + 向量检索
   - 数据查询 → Text2SQL Agent + SQL 生成
   - 复杂任务 → Orchestrator 多 Agent 协作

2. 记忆驱动：四层记忆机制
   - working memory: 当前会话上下文
   - episodic memory: 跨会话的 QA 历史
   - procedural memory: 可复用的技能/工作流
   - semantic memory: 事实知识/数据库 Schema

3. 多工具协作：支持向量检索、元数据过滤、Web 搜索、SQL 查询、代码执行等
```

### 2.2 分块策略深挖

**面试问题**: "你们的分块策略是什么？为什么不用固定长度切分？"

**回答要点**:

**固定长度切分的问题**:
- 破坏语义完整性：一个句子可能被切成两半
- 丢失层级结构：文档的标题、章节等结构信息丢失
- 无法适应内容密度：技术文档和散文的密度不同

**HiChunk 语义分块的实现** (`utu/rag/knowledge_builder/chunk_processor.py`):

```python
# 核心算法流程
1. 文本按句子拆分 (text2sentence)
2. 滑动窗口迭代 (窗口大小 16384 tokens)
3. LLM 判断分割点: 输出 {line_number}, {segment_level}, {be_a_title?}
4. 最多 10 层粒度的层级分割
5. 递归处理未分割的残余行
6. 生成带 Markdown 标题层级的文档
```

**为什么这样设计**:
- 保留文档逻辑层级（章节→小节→段落）
- 语义边界的判断比固定长度更准确
- 生成的 Markdown 结构便于后续检索和展示

**追问**: "HiChunk 的开销大吗？怎么优化？"
- 开销：每次分块需要调用 LLM，延迟较高
- 优化：使用专门训练的小模型（Youtu-HiChunk）替代通用 LLM；Semaphore 限制并发；增量构建（ETag + hash 校验）

### 2.3 检索策略深挖

**面试问题**: "你们的检索策略是怎样的？为什么需要两阶段？"

**回答要点**:

**两阶段检索** (`utu/rag/rag_tools/kb_search_toolkit.py`):

```
Stage 1 (Recall):  检索 top_k × recall_multiplier 个候选 (如 3×3=9)
Stage 2 (Rerank):  使用 reranker 从中选出 top_k 个最相关结果
```

**为什么需要两阶段**:
- Embedding 检索（ANN）速度快但精度有限，适合粗召回
- Reranker（Cross-Encoder）精度高但计算量大，只能处理少量候选
- 两阶段平衡了召回率和精度

**追问**: "Reranker 和 Embedding 检索有什么区别？"
- **Embedding 检索**: Bi-Encoder，query 和 document 分别编码，计算向量相似度（余弦/内积），速度快
- **Reranker**: Cross-Encoder，query 和 document 拼接后一起编码，输出相关性分数，精度高但慢

**追问**: "你们的向量数据库用的什么？为什么选它？"
- ChromaDB：轻量级、嵌入式、支持持久化、API 简单
- 适合本地部署场景，不需要额外服务
- 每个知识库独立 collection，隔离性好

### 2.4 元数据检索

**面试问题**: "什么是元数据检索？和普通向量检索有什么区别？"

**回答要点**:

**元数据检索** (`utu/rag/rag_tools/meta_retrieval_toolkit.py`):

```
普通向量检索：query → embedding → 向量相似度搜索
元数据检索：query → 意图分析 → 元数据过滤 + 向量检索
```

**时间感知检索的实现**:
1. `query_analysis`: LLM 分析查询的时间意图
   - 提取 `is_temporal`, `time_orientation`(past/future/range/latest)
   - 生成 `standard_tags`(如 2025-H1) 和 `match_strategy`
2. 构建时间过滤器：将 tags 转为时间戳范围
3. ChromaDB 过滤语法：`$eq/$in/$and` 组合

**示例**:
- 查询："2025年上半年的财报"
- 分析结果：`is_temporal=true`, `time_orientation=range`, `standard_tags=["2025-H1"]`
- 过滤器：`publish_date_min_stamp <= 2025-06-30 AND publish_date_max_stamp >= 2025-01-01`

---

## 三、Agent 架构与编排考察点

### 3.1 Agent 类型与职责

**面试问题**: "你们系统里有哪些 Agent？各自负责什么？"

**回答框架**:

| Agent 类型 | 职责 | 适用场景 |
|-----------|------|---------|
| **SimpleAgent** | 基础执行单元，封装 openai-agents SDK | 简单对话、单一工具调用 |
| **OrchestratorAgent** | 链式编排，顺序执行多个 worker | 多步推理、信息聚合 |
| **ParallelOrchestratorAgent** | 并行编排，组内并行、组间顺序 | 需要同时查询多个数据源 |
| **WorkforceAgent** | 劳动力模式，Plan-Assign-Execute-Check 循环 | 复杂任务分解与验证 |
| **OrchestraReactSqlAgent** | Text2SQL 专用，Planner-Worker-Reporter | 数据库查询 |
| **ExcelAgent** | Excel 分析专用，问题拆解 + Python 执行 | 表格数据分析 |

### 3.2 编排模式深挖

**面试问题**: "Planner-Worker-Reporter 模式是怎么工作的？和 ReAct 有什么区别？"

**Planner-Worker-Reporter** (`utu/rag/rag_agents/orchestra_react_text2sql.py`):

```
Planner: 制定执行计划（哪些数据库需要查询、查询顺序）
Worker:  执行具体任务（生成 SQL、执行查询）
Reporter: 汇总结果生成最终报告
```

**vs ReAct**:
- ReAct: Thought → Action → Observation → Thought → ... 循环
- PWR: 明确的三阶段分工，Planner 可以一次性规划多个子任务

**追问**: "你们的 Planner 是怎么实现的？"
- 使用 LLM 生成结构化输出（JSON 格式的任务列表）
- 支持 few-shot examples（从 episodic memory 中检索历史 SQL 相关 QA）
- 最多 `max_turn_num` 轮迭代

### 3.3 工具注册机制

**面试问题**: "你们的工具是怎么注册和加载的？"

**回答要点**:

**三层工具模式** (`utu/tools/base.py`, `utu/config/agent_config.py`):

```python
# 1. @register_tool 装饰器
class SearchToolkit(AsyncBaseToolkit):
    @register_tool
    async def search(self, query: str) -> dict:
        ...

# 2. TOOLKIT_MAP 全局注册表
TOOLKIT_MAP = {
    "search": SearchToolkit,
    "kb_search": KBSearchToolkit,
    ...
}

# 3. 三种加载模式
class ToolkitConfig:
    mode: Literal["builtin", "customized", "mcp"]
    # builtin: 从 TOOLKIT_MAP 查表实例化
    # customized: 从指定文件动态加载类
    # mcp: 创建 MCP Server 连接
```

**工具过滤**: `activated_tools` 字段控制只激活部分工具方法

### 3.4 Agent 配置驱动

**面试问题**: "你们的 Agent 是怎么从配置文件变成实际行为的？"

**配置加载流程**:

```
YAML 配置文件
    ↓ (Hydra + OmegaConf)
ConfigLoader._load_config_to_dict()
    ↓ (环境变量解析)
AgentConfig (Pydantic 模型)
    ↓ (get_agent 工厂)
SimpleAgent / OrchestratorAgent / ...
    ↓ (build() 方法)
Agent 实例 (含 tools, model, instructions)
```

**关键配置文件**:
- `configs/agents/simple/base.yaml`: SimpleAgent 基础配置
- `configs/agents/orchestrator/base.yaml`: Orchestrator 配置（含 workers 定义）
- `configs/rag/frontend_agents.yaml`: 前端可用 Agent 列表
- `configs/rag/rag_tools/kb_search.yaml`: KB 搜索工具配置

---

## 四、记忆系统考察点

### 4.1 四层记忆架构

**面试问题**: "你们的记忆系统是怎么设计的？为什么需要四层？"

**回答要点**:

**四层记忆** (`utu/tools/memory_toolkit.py`):

| 类型 | 含义 | 用途 | 存储位置 |
|------|------|------|---------|
| **working** | 工作记忆 | 当前会话上下文，对话历史 | 内存 |
| **episodic** | 情景记忆 | 跨会话的 QA 历史 | ChromaDB |
| **procedural** | 程序记忆 | 可复用的技能/工作流 | ChromaDB (独立 collection) |
| **semantic** | 语义记忆 | 事实知识、数据库 Schema | ChromaDB |

**为什么要这样分**:
- 仿照人类认知系统（Atkinson-Shiffrin 记忆模型）
- 不同类型的记忆有不同的生命周期和访问模式
- working memory 会话结束即清空，episodic memory 长期保留

**追问**: "记忆是怎么检索的？"

**记忆检索评分**:
```python
# 搜索记忆时的综合评分
relevance_score = 0.5 × similarity + 0.3 × importance + 0.2 × recency

# 搜索技能时的评分
skill_score = 0.4 × similarity + 0.3 × importance + 0.2 × success_rate + 0.1 × recency

# 时间衰减
recency_score = 0.5 ^ (age_hours / 24)  # 指数衰减，24小时减半
```

### 4.2 技能学习机制

**面试问题**: "你们的技能学习是怎么实现的？"

**回答要点**:

**SkillExtractor** (`utu/tools/memory_toolkit.py`):

```
成功执行轨迹
    ↓
LLM 分析提取
    ↓
skill_name + description + trigger_patterns + tags
    ↓
存入 procedural memory (独立 ChromaDB collection)
    ↓
下次遇到相似问题时检索复用
```

**关键设计**:
- `trigger_patterns`: 触发模式，用于匹配相似问题
- `record_usage()`: 追踪技能的成功率，用于权重更新
- 技能搜索考虑相似度、重要性、成功率、时间衰减

**追问**: "技能学习有什么挑战？"
- 技能质量评估：如何判断提取的技能是否可靠？
- 技能泛化：过于具体的技能难以复用，过于泛化的技能不够精确
- 技能冲突：多个技能可能有重叠或矛盾

### 4.3 记忆注入方式

**面试问题**: "记忆是怎么注入到 prompt 中的？"

**注入格式** (`utu/agents/simple_agent.py`):

```
# 相关历史上下文
{memory_context}
---
# 当前问题
{input}
```

**记忆注入流程**:
1. `_check_memory_config()`: 检查环境变量 `memoryEnabled`
2. `_retrieve_memory_context(query)`: 检索四类记忆上下文
3. `_enhance_input_with_memory(input)`: 注入记忆到 prompt
4. Agent 执行
5. `_store_execution_to_memory()`: 存储结果到 working + episodic memory

---

## 五、检索优化与向量数据库考察点

### 5.1 Embedding 模型选择

**面试问题**: "你们用的什么 Embedding 模型？怎么选的？"

**回答要点**:
- Youtu-Embedding: 腾讯优图自研的中文向量编码器，2B 参数
- 支持本地部署，数据不出域
- 也可以接入其他 Embedding API（如 OpenAI、Jina）

**选型考虑**:
- 中文效果：中文场景下需要专门优化的模型
- 维度：768/1024/1536 维，维度越高表达能力越强但存储/计算开销越大
- 速度：在线场景需要低延迟
- 部署方式：本地部署 vs API 调用

### 5.2 Reranker 的作用

**面试问题**: "Reranker 是做什么的？和 Embedding 检索有什么区别？"

**回答要点**:

**Embedding 检索（Bi-Encoder）**:
- query 和 document 分别编码为向量
- 计算向量相似度（余弦/内积）
- 速度快（ANN 搜索），适合大规模候选集

**Reranker（Cross-Encoder）**:
- query 和 document 拼接后一起编码
- 输出相关性分数
- 精度高但计算量大，只能处理少量候选

**两阶段策略**:
- Stage 1: Embedding 粗召回 top_k × 3 候选
- Stage 2: Reranker 精选出 top_k 结果

### 5.3 向量数据库选型

**面试问题**: "为什么选 ChromaDB？和其他向量数据库有什么区别？"

**ChromaDB 特点**:
- 轻量级、嵌入式，无需额外服务
- 支持持久化
- API 简单，Python 原生支持
- 每个知识库独立 collection，隔离性好

**vs 其他方案**:
| 方案 | 特点 | 适用场景 |
|------|------|---------|
| **ChromaDB** | 轻量嵌入式 | 本地部署、小规模 |
| **Milvus** | 分布式、高性能 | 大规模生产环境 |
| **Pinecone** | 全托管 SaaS | 不想自建 |
| **FAISS** | Facebook 开源，纯向量 | 需要极致性能 |
| **Weaviate** | 支持混合搜索 | 需要向量+关键词 |

### 5.4 相似度度量

**面试问题**: "向量相似度有哪些计算方式？有什么区别？"

| 度量 | 公式 | 特点 |
|------|------|------|
| **余弦相似度** | cos(A,B) = A·B / (|A|×|B|) | 只关注方向，不受长度影响 |
| **内积** | A·B | 关注方向和长度 |
| **欧氏距离** | |A-B| | 关注绝对距离 |

**Youtu-RAG 使用余弦相似度**，因为：
- Embedding 模型通常输出归一化向量
- 余弦相似度不受向量长度影响
- 值域 [-1, 1]，便于设置阈值

---

## 六、LLM 应用工程考察点

### 6.1 Prompt Engineering

**面试问题**: "你们的 Prompt 是怎么设计的？有什么技巧？"

**Youtu-RAG 中的 Prompt 设计**:

**1. System Prompt 模板化** (`configs/agents/simple/*.yaml`):
```yaml
agent:
  name: KBSearchAgent
  instructions: |
    你是一个知识库搜索助手。
    当用户提问时，你需要：
    1. 分析问题是否需要检索
    2. 使用 kb_embedding_search 工具检索相关内容
    3. 基于检索结果回答问题
    ...
```

**2. Few-shot Examples**:
- Text2SQL Agent 使用从 episodic memory 检索的历史 QA 作为 few-shot
- Planner 使用预定义的 plan examples (`plan_examples/chain.json`)

**3. 结构化输出**:
- 工具调用使用 Function Calling（JSON Schema）
- SQL 生成使用带语法约束的 prompt

### 6.2 Function Calling / Tool Use

**面试问题**: "Function Calling 是怎么工作的？你们怎么处理工具调用？"

**回答要点**:

**openai-agents SDK 的 FunctionTool**:
```python
# 将 @register_tool 标记的方法转换为 FunctionTool
from agents import function_tool

@function_tool
async def search(query: str, num_results: int = 5) -> dict:
    """搜索工具"""
    ...
```

**工具调用流程**:
1. LLM 输出工具调用请求（JSON 格式）
2. 框架解析并执行对应工具函数
3. 将工具返回结果注入到对话历史
4. LLM 基于工具结果生成最终回答

**追问**: "工具调用失败怎么办？"
- 重试机制：最多重试 3 次
- 错误处理：捕获异常，返回错误信息给 LLM
- 降级策略：工具不可用时提示用户或切换其他工具

### 6.3 流式输出

**面试问题**: "你们的流式输出是怎么实现的？"

**SSE (Server-Sent Events) 流式**:

```python
# 后端
async def stream_response():
    async for event in agent.run_streamed(query):
        yield format_sse_event({
            "type": "delta",  # 或 reasoning, tool_call, tool_output, done
            "content": event.content
        })

# 前端
const eventSource = new EventSource('/api/chat');
eventSource.onmessage = (e) => {
    const data = JSON.parse(e.data);
    if (data.type === 'delta') appendText(data.content);
    if (data.type === 'tool_call') showToolCall(data);
    if (data.type === 'done') finishResponse(data);
};
```

**事件类型**: start, delta, reasoning, tool_call, tool_output, run_item, done, error

### 6.4 并发控制

**面试问题**: "你们怎么控制并发的？"

**Semaphore 限制并发** (`utu/rag/api/routes/files.py`):

```python
# OCR 和 Chunk 处理使用 Semaphore 限制并发
ocr_semaphore = asyncio.Semaphore(2)
chunk_semaphore = asyncio.Semaphore(2)

async with ocr_semaphore:
    result = await process_ocr(file)
```

**为什么要限制**:
- OCR/Chunk 调用 GPU 模型，资源有限
- 避免同时处理大量文件导致 OOM
- 保证单个请求的处理质量

---

## 七、后训练与微调相关考察点

### 7.1 LLM 后训练概述

**面试问题**: "什么是 LLM 后训练（Post-Training）？包括哪些阶段？"

**回答框架**:

```
预训练 (Pre-training)
    ↓ 大规模语料，学习语言知识
SFT (Supervised Fine-Tuning)
    ↓ 指令数据，学习遵循指令
RLHF (Reinforcement Learning from Human Feedback)
    ↓ 人类偏好数据，学习人类偏好
DPO (Direct Preference Optimization)
    ↓ 直接偏好优化，简化 RLHF
...
```

### 7.2 SFT 相关

**面试问题**: "SFT 的数据格式是什么？有什么注意事项？"

**数据格式**:
```json
{
  "instruction": "请总结以下文档...",
  "input": "文档内容...",
  "output": "总结结果..."
}
```

**或对话格式**:
```json
{
  "messages": [
    {"role": "system", "content": "你是一个文档助手"},
    {"role": "user", "content": "请总结以下文档..."},
    {"role": "assistant", "content": "总结结果..."}
  ]
}
```

**注意事项**:
- 数据质量 > 数据数量
- 指令多样性：覆盖不同任务类型
- 回复质量：人工标注或高质量模型生成
- 长度分布：避免过长或过短的样本

### 7.3 RLHF / DPO 相关

**面试问题**: "RLHF 和 DPO 有什么区别？"

**RLHF 流程**:
1. 收集偏好数据（人类标注哪个回复更好）
2. 训练 Reward Model
3. 用 PPO 算法优化 LLM，最大化 reward

**DPO 简化**:
- 直接从偏好数据优化 LLM，无需训练 Reward Model
- 损失函数：`L = -log σ(β(log π(y_w|x)/π_ref(y_w|x) - log π(y_l|x)/π_ref(y_l|x)))`
- 更简单、更稳定

**追问**: "在 RAG 场景下，后训练可以怎么用？"
- **SFT**: 训练模型更好地遵循 RAG 指令（如"基于以下检索结果回答"）
- **RLHF/DPO**: 训练模型生成更准确、更忠实于检索结果的回答
- **工具调用训练**: 训练模型更好地决定何时调用工具、如何解析工具返回

### 7.4 RAG 场景下的训练机会

**面试问题**: "在 RAG 系统中，有哪些可以训练/微调的点？"

| 训练点 | 数据来源 | 目标 |
|--------|---------|------|
| **Embedding 模型微调** | 领域内的 query-document 对 | 提升领域内检索精度 |
| **Reranker 微调** | 领域内的相关性标注数据 | 提升重排序精度 |
| **LLM 微调 (SFT)** | RAG 场景的指令数据 | 提升遵循 RAG 指令的能力 |
| **LLM 微调 (DPO)** | 好/坏回答的偏好数据 | 提升回答质量 |
| **SQL 生成微调** | NL-SQL 对 | 提升 Text2SQL 准确率 |
| **元数据提取微调** | 文档-元数据对 | 提升元数据提取精度 |

### 7.5 Youtu-RAG 中的模型

**面试问题**: "你们项目里用了哪些模型？"

| 模型 | 用途 | 规模 |
|------|------|------|
| **Youtu-LLM** | 通用 LLM（推理、规划、生成） | 未公开 |
| **Youtu-Embedding** | 中文向量编码 | 2B |
| **Youtu-Parsing** | OCR 文档解析 | 未公开 |
| **Youtu-HiChunk** | 层级语义分块 | 未公开 |

---

## 八、代码细节深挖问题

### 8.1 设计模式

**面试问题**: "你们项目里用了哪些设计模式？"

| 设计模式 | 应用场景 | 代码位置 |
|---------|---------|---------|
| **工厂模式** | `get_agent(config)` 根据类型创建 Agent | `utu/agents/__init__.py` |
| **装饰器模式** | `@register_tool` 注册工具方法 | `utu/tools/utils.py` |
| **策略模式** | `auto_rerank` 开关、`format_style` 选择 | 各 toolkit |
| **模板方法** | `BaseRetriever` 定义检索接口 | `utu/rag/knowledge_retrieval/` |
| **组合模式** | `HybridRetriever` 组合 `VectorRetriever` | 同上 |
| **观察者模式** | `_event_queue` + 流式事件 | Agent 执行 |
| **Builder 模式** | `SimpleAgent.build()` 延迟初始化 | `utu/agents/simple_agent.py` |
| **状态机** | `MetaRetrievalToolkit` 查询状态管理 | `utu/rag/rag_tools/` |

### 8.2 异步编程

**面试问题**: "你们项目里怎么用异步的？"

**关键异步模式**:

```python
# 1. async/await 贯穿全链路
async def run_streamed(query):
    result = await agent.run(query)
    async for event in stream:
        yield event

# 2. asyncio.gather 并行执行
results = await asyncio.gather(*[task() for task in tasks])

# 3. asyncio.to_thread 同步转异步
result = await asyncio.to_thread(sync_function, args)

# 4. Semaphore 控制并发
sem = asyncio.Semaphore(2)
async with sem:
    await limited_task()

# 5. Queue 异步通信
queue = asyncio.Queue()
await queue.put(event)
event = await queue.get()
```

### 8.3 错误处理

**面试问题**: "你们怎么处理 LLM 调用的错误？"

**重试机制**:
```python
@retry(max_attempts=3, delay=1.0)
async def call_llm(prompt):
    response = await client.chat.completions.create(...)
    return response
```

**降级策略**:
- LLM 调用失败 → 返回错误信息
- 工具调用失败 → 重试或切换工具
- Embedding 服务不可用 → 报错提示

### 8.4 增量构建

**面试问题**: "你们的知识库是怎么做增量构建的？"

**三重哈希校验** (`utu/rag/knowledge_builder/agent.py`):

```python
# ETag: 文件内容的 MD5
# metadata_hash: 元数据的哈希
# derived_files_hash: 派生文件（OCR/Chunk）的哈希

if source.etag == new_etag and \
   source.metadata_hash == new_metadata_hash and \
   source.derived_files_hash == new_derived_hash:
    # 跳过处理
    continue
```

---

## 九、场景题与开放性问题

### 9.1 系统设计题

**问题**: "如果要让你设计一个多 Agent 协作系统，你会怎么设计？"

**回答框架**:

```
1. Agent 职责划分
   - 每个 Agent 专注一个领域（搜索、SQL、分析等）
   - 避免职责重叠

2. 编排模式选择
   - 简单任务：单 Agent
   - 多步推理：链式编排（Orchestrator）
   - 需要验证：循环编排（Workforce）
   - 并行查询：并行编排

3. 通信机制
   - 同步：直接调用
   - 异步：事件队列
   - 流式：SSE/WebSocket

4. 错误处理
   - 重试机制
   - 降级策略
   - 超时控制

5. 状态管理
   - 会话状态（working memory）
   - 持久化状态（episodic memory）
```

### 9.2 优化题

**问题**: "RAG 系统的检索效果不好，怎么优化？"

**优化方向**:

```
1. 分块优化
   - 固定长度 → 语义分块（HiChunk）
   - 调整 chunk_size 和 overlap

2. Embedding 优化
   - 使用更大的模型
   - 领域微调
   - 多语言支持

3. 检索策略优化
   - 两阶段检索（Embedding + Rerank）
   - 混合检索（向量 + 关键词）
   - 元数据过滤

4. 查询优化
   - 查询改写（HyDE）
   - 查询扩展
   - 意图分析

5. 生成优化
   - 更好的 prompt
   - 引用标注
   - 幻觉检测
```

### 9.3 对比题

**问题**: "RAG vs 长上下文（Long Context），哪个更好？"

**回答要点**:

| 维度 | RAG | 长上下文 |
|------|-----|---------|
| **知识更新** | 实时（更新文档即可） | 需要重新推理 |
| **成本** | 低（只检索相关片段） | 高（处理整个上下文） |
| **精度** | 依赖检索质量 | 依赖模型能力 |
| **延迟** | 检索 + 生成 | 一次性推理 |
| **可解释性** | 高（可追溯来源） | 低 |

**Youtu-RAG 的实验发现**:
- 长文档单点提取：RAG 优势明显（88% vs 83%）
- 长文档多点提取：RAG 优势更大（85% vs 70%）
- 全文理解：长上下文有优势

### 9.4 开放性问题

**问题**: "你觉得 Agent 的未来发展方向是什么？"

**思考方向**:
1. **自主性提升**: Agent 能够自主规划、执行、反思、学习
2. **多模态融合**: 不只是文本，还包括图像、视频、音频
3. **长期记忆**: 从短期对话到长期知识积累
4. **技能学习**: 从成功经验中提取可复用技能
5. **协作能力**: 多 Agent 之间的高效协作
6. **安全可控**: 可解释性、可控性、安全性

---

## 十、技术名词速查表

| 缩写 | 全称 | 中文 | 说明 |
|------|------|------|------|
| RAG | Retrieval-Augmented Generation | 检索增强生成 | 结合检索和生成的范式 |
| SFT | Supervised Fine-Tuning | 监督微调 | 使用标注数据微调模型 |
| RLHF | Reinforcement Learning from Human Feedback | 基于人类反馈的强化学习 | 用人类偏好训练模型 |
| DPO | Direct Preference Optimization | 直接偏好优化 | 简化版 RLHF |
| PPO | Proximal Policy Optimization | 近端策略优化 | RLHF 中的优化算法 |
| ANN | Approximate Nearest Neighbor | 近似最近邻 | 向量检索算法 |
| HNSW | Hierarchical Navigable Small World | 分层可导航小世界图 | ANN 的一种实现 |
| Bi-Encoder | - | 双编码器 | Embedding 检索用 |
| Cross-Encoder | - | 交叉编码器 | Reranker 用 |
| HyDE | Hypothetical Document Embeddings | 假设文档嵌入 | 查询优化技术 |
| NDCG | Normalized Discounted Cumulative Gain | 归一化折损累积增益 | 检索质量指标 |
| Recall@K | - | K 结果召回率 | 检索覆盖率指标 |
| MCP | Model Context Protocol | 模型上下文协议 | 工具调用协议 |
| SSE | Server-Sent Events | 服务器发送事件 | 流式通信协议 |
| ORM | Object-Relational Mapping | 对象关系映射 | 数据库访问技术 |
| OOM | Out of Memory | 内存溢出 | 资源不足错误 |

---

## 附录：常见面试问题 checklist

### 基础概念
- [ ] 什么是 RAG？和纯生成有什么区别？
- [ ] 什么是 Agent？和传统对话系统有什么区别？
- [ ] 什么是 Function Calling？
- [ ] 什么是 Embedding？为什么需要？
- [ ] 什么是 Reranker？和 Embedding 检索有什么区别？

### 技术深挖
- [ ] 你们的分块策略是什么？为什么这样设计？
- [ ] 你们的检索策略是什么？为什么需要两阶段？
- [ ] 你们的记忆系统是怎么设计的？
- [ ] 你们的 Agent 编排是怎么实现的？
- [ ] 你们的工具注册机制是怎么工作的？

### 工程实践
- [ ] 你们怎么处理 LLM 调用的错误？
- [ ] 你们怎么做增量构建？
- [ ] 你们怎么控制并发？
- [ ] 你们的流式输出是怎么实现的？

### 后训练相关
- [ ] 什么是 SFT？数据格式是什么？
- [ ] RLHF 和 DPO 有什么区别？
- [ ] 在 RAG 场景下，有哪些可以训练的点？
- [ ] Embedding 模型怎么微调？

### 场景题
- [ ] RAG 检索效果不好，怎么优化？
- [ ] RAG vs 长上下文，哪个更好？
- [ ] 怎么设计一个多 Agent 协作系统？
- [ ] Agent 的未来发展方向是什么？

---

*本文档基于 Youtu-RAG 项目 v1.0.0 代码分析生成，最后更新时间：2026 年 6 月*
