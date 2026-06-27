# Youtu-RAG 全流程复现 Plan（8×4090 算力评估）

> 基于 8 张 RTX 4090（每张 24GB VRAM，共 192GB）的算力，制定从环境搭建到全流程复现的分阶段计划。

---

## 一、算力评估与资源分配

### 1.1 各组件显存需求

| 组件 | 模型大小 | 显存需求 | 是否必须GPU | 部署方式 |
|------|---------|---------|:-----------:|---------|
| **Youtu-Embedding-2B** | ~2B参数 | 3-6 GB | 可CPU但GPU快 | 常驻 |
| **Youtu-HiChunk** | MoE架构 | 16-24 GB | 必须 | 常驻(vLLM) |
| **Youtu-Parsing** | VL模型 | 8-16 GB | 必须(Flash Attn) | 按需 |
| **Reranker** | - | 0 GB(API) | 否 | API调用 |
| **LLM推理** | - | 0-70 GB | 可选 | API或本地 |

### 1.2 8卡4090分配方案

```
┌─────────────────────────────────────────────────────────────────┐
│                    8×RTX 4090 显存分配 (共192GB)                  │
├─────────┬───────────────────────────────────┬───────────────────┤
│  GPU 0  │  Youtu-Embedding-2B (~5GB)        │  常驻              │
│  GPU 1  │  Youtu-HiChunk vLLM (~22GB)       │  常驻              │
│  GPU 2  │  Youtu-Parsing OCR (~12GB)        │  按需/常驻         │
│  GPU 3  │  LLM本地推理(可选, ~20GB) 或 备用  │  可选              │
│  GPU 4  │  评测并发Agent / 备用              │  按需              │
│  GPU 5  │  评测并发Agent / 备用              │  按需              │
│  GPU 6  │  评测并发Agent / 备用              │  按需              │
│  GPU 7  │  评测并发Agent / 备用              │  按需              │
└─────────┴───────────────────────────────────┴───────────────────┘
```

**推荐分配**：
- **GPU 0**: Embedding服务（常驻，~5GB）
- **GPU 1**: HiChunk vLLM服务（常驻，~22GB）
- **GPU 2**: OCR服务（常驻，~12GB）
- **GPU 3-7**: 闲置或用于本地LLM推理/Qwen2.5-72B-AWQ(多卡并行)

**为什么不把LLM放本地**：
- DeepSeek-Chat API 性价比极高（百万token约1元）
- 本地部署70B+模型需要4-8卡并行，推理速度远不如API
- 本地LLM主要用于HiChunk fallback和元数据提取，调用量不大

---

## 二、分阶段复现计划

### Phase 0: 环境准备（Day 1）

**目标**：搭建基础环境，确保代码能跑通

```bash
# 0.1 克隆项目
cd /data/home/yizhou
git clone https://github.com/TencentCloudADP/youtu-rag.git
cd youtu-rag

# 0.2 安装uv包管理器
curl -LsSf https://astral.sh/uv/install.sh | sh
source ~/.bashrc

# 0.3 创建虚拟环境并安装依赖
uv sync
source .venv/bin/activate

# 0.4 配置环境变量
cp .env.example .env
# 编辑 .env 填入以下必要配置：
#   - UTU_LLM_API_KEY (DeepSeek API key)
#   - JINA_API_KEY (Reranker API key, 可选)
#   - SERPER_API_KEY (Web搜索, 可选)

# 0.5 启动MinIO（对象存储）
# 方式1: Docker
docker run -d -p 9000:9000 -p 9001:9001 \
  -e MINIO_ROOT_USER=minioadmin \
  -e MINIO_ROOT_PASSWORD=minioadmin \
  minio/minio server /data --console-address ":9001"

# 方式2: 本地安装（参考 https://min.io/docs/minio/linux/index.html）

# 0.6 验证MinIO
# 访问 http://localhost:9001 创建buckets: ufile, sysfile

# 0.7 启动主服务（无GPU模式，验证基础功能）
bash start.sh
# 访问 http://localhost:8000 验证WebUI
```

**验证标准**：
- [ ] `uv sync` 成功无报错
- [ ] MinIO 运行正常，buckets 创建成功
- [ ] 主服务启动，WebUI 可访问
- [ ] `/health` 端点返回正常

**预计耗时**：2-4小时

---

### Phase 1: Embedding 服务部署（Day 1-2）

**目标**：部署 Youtu-Embedding-2B，验证向量化功能

```bash
# 1.1 下载模型权重
cd /data/home/yizhou
git lfs install
git clone https://huggingface.co/tencent/Youtu-Embedding
# 或BF16版本（显存减半）:
# git clone -b bfloat16 --single-branch https://huggingface.co/tencent/Youtu-Embedding

# 1.2 安装Embedding服务依赖
pip install transformers==4.51.3 torch numpy scipy scikit-learn \
    huggingface_hub fastapi uvicorn

# 1.3 创建Embedding服务脚本
# 从项目文档复制 embedding_server.py（约280行）
# 或直接使用项目中已有的服务代码

# 1.4 启动服务（指定GPU 0）
CUDA_VISIBLE_DEVICES=0 python embedding_server.py \
    --checkpoint /data/home/yizhou/Youtu-Embedding \
    --port 8501 \
    --max_length 1024

# 1.5 验证服务
curl http://localhost:8501/health
curl -X POST http://localhost:8501/embed_query \
    -H "Content-Type: application/json" \
    -d '{"query": "什么是机器学习？"}'

# 1.6 配置.env
# UTU_EMBEDDING_URL=http://localhost:8501
# UTU_EMBEDDING_MODEL=youtu-embedding-2B
```

**验证标准**：
- [ ] 模型加载成功，显存占用约5GB
- [ ] `/health` 返回正常
- [ ] `/embed_query` 返回2048维向量
- [ ] `/embed_docs` 批量嵌入正常

**预计耗时**：3-5小时（含模型下载）

---

### Phase 2: HiChunk 服务部署（Day 2-3）

**目标**：部署 Youtu-HiChunk vLLM 服务，验证语义分块

```bash
# 2.1 下载模型权重
cd /data/home/yizhou
git lfs install
git clone https://huggingface.co/tencent/Youtu-HiChunk

# 2.2 创建独立虚拟环境（HiChunk需要特定版本依赖）
uv venv hichunk --python 3.12
source hichunk/bin/activate
uv pip install torch==2.7.0 vllm==0.9.1 transformers==4.53.0 liger_kernel

# 2.3 注册自定义模型到vLLM
# 找到vllm安装路径
VLLM_PATH=$(python -c "import vllm; print(vllm.__path__[0])")
# 复制自定义模型文件
cp /data/home/yizhou/Youtu-HiChunk/utu_v1.py $VLLM_PATH/model_executor/models/
cp /data/home/yizhou/Youtu-HiChunk/registry.py $VLLM_PATH/model_executor/models/
# 注意：registry.py是增量修改，需要在原有注册表中添加条目

# 2.4 启动vLLM服务（指定GPU 1）
CUDA_VISIBLE_DEVICES=1 python -m vllm.entrypoints.openai.api_server \
    --model /data/home/yizhou/Youtu-HiChunk \
    --served-model-name HiChunk \
    --port 8502 \
    --host 0.0.0.0 \
    --trust-remote-code \
    --dtype bfloat16 \
    --max-num-batched-tokens 32768 \
    --enforce-eager \
    --seed 0

# 2.5 验证服务
curl http://localhost:8502/v1/models
curl -X POST http://localhost:8502/v1/completions \
    -H "Content-Type: application/json" \
    -d '{"model": "HiChunk", "prompt": "测试分块", "max_tokens": 100}'

# 2.6 配置.env
# UTU_CHUNK_BASE_URL=http://localhost:8502
# UTU_CHUNK_MODEL=HiChunk

# 2.7 启用chunk配置
# 编辑 configs/rag/file_management.yaml:
#   chunk:
#     enabled: true
```

**验证标准**：
- [ ] vLLM 启动成功，显存占用约22GB
- [ ] `/v1/models` 返回 HiChunk 模型
- [ ] 上传文档时触发语义分块，生成带层级标题的 Markdown

**已知坑**：
- vLLM版本必须严格匹配0.9.1
- 必须加 `--enforce-eager`，否则可能兼容性问题
- `--trust-remote-code` 必须，因为使用自定义模型架构
- registry.py 需要增量修改原有注册表，不是直接覆盖

**预计耗时**：4-8小时（含模型下载和vLLM配置调试）

---

### Phase 3: OCR 服务部署（Day 3）

**目标**：部署 Youtu-Parsing，验证文档解析

```bash
# 3.1 创建独立conda环境（OCR需要Python 3.10）
conda create -n youtu-parsing python=3.10 -y
conda activate youtu-parsing

# 3.2 安装Youtu-Parsing
pip install git+https://github.com/TencentCloudADP/youtu-parsing.git#subdirectory=youtu_hf_parser

# 3.3 安装Flash Attention V2（关键依赖）
pip install https://github.com/Dao-AILab/flash-attention/releases/download/v2.7.4.post1/flash_attn-2.7.4.post1+cu12torch2.6cxx11abiFALSE-cp310-cp310-linux_x86_64.whl

# 3.4 下载模型权重
cd /data/home/yizhou
git lfs install
git clone https://huggingface.co/tencent/Youtu-Parsing

# 3.5 安装服务依赖
pip install fastapi uvicorn pydantic Pillow

# 3.6 启动服务（指定GPU 2）
CUDA_VISIBLE_DEVICES=2 python youtu_parsing_server.py \
    --model_path /data/home/yizhou/Youtu-Parsing \
    --enable_angle_correct \
    --port 8503

# 3.7 验证服务
curl http://localhost:8503/health

# 3.8 配置.env
# UTU_OCR_BASE_URL=http://localhost:8503
# UTU_OCR_MODEL=youtu-ocr

# 3.9 启用OCR配置
# 编辑 configs/rag/file_management.yaml:
#   ocr:
#     enabled: true
```

**验证标准**：
- [ ] OCR服务启动成功，显存占用约12GB
- [ ] 上传PNG/PDF图片，返回OCR解析结果
- [ ] 解析结果包含Markdown格式文本

**已知坑**：
- Flash Attention必须安装，且是平台特定的wheel
- asyncio.Lock()串行处理，并发能力有限
- worker数量建议保持为1（模型全局单例）

**预计耗时**：3-5小时

---

### Phase 4: Reranker 配置（Day 3，30分钟）

**目标**：配置Reranker，提升检索精度

```bash
# 方案A: 使用Jina Reranker API（推荐，免费额度）
# 注册 https://jina.ai 获取API Key
# .env配置:
# UTU_RERANKER_MODEL=jina-reranker-v3
# UTU_RERANKER_URL=https://api.jina.ai/v1/rerank
# UTU_RERANKER_API_KEY=your_key

# 方案B: 本地部署Reranker（需要额外GPU）
# 使用 bce-reranker-base 或其他开源reranker
# 需要自行编写服务脚本
```

**验证标准**：
- [ ] Reranker API 调用正常
- [ ] 检索结果排序改善

**预计耗时**：30分钟（API模式）

---

### Phase 5: 全链路功能验证（Day 4）

**目标**：验证所有核心功能

```bash
# 5.1 确保所有服务运行
# Terminal 1: 主服务
bash start.sh

# Terminal 2: Embedding (GPU 0)
CUDA_VISIBLE_DEVICES=0 python embedding_server.py --port 8501

# Terminal 3: HiChunk (GPU 1)
CUDA_VISIBLE_DEVICES=1 python -m vllm.entrypoints.openai.api_server --port 8502 ...

# Terminal 4: OCR (GPU 2)
CUDA_VISIBLE_DEVICES=2 python youtu_parsing_server.py --port 8503

# Terminal 5: MinIO
minio server /data --console-address ":9001"
```

**功能验证清单**：

| 功能 | 验证步骤 | 预期结果 |
|------|---------|---------|
| 文件上传 | 上传PDF/Word/Excel | 文件出现在MinIO，OCR解析完成 |
| 知识库创建 | 创建知识库 → 关联文件 → 构建 | 向量化完成，ChromaDB有数据 |
| KB Search | 选择知识库 → 提问 | 检索到相关chunk + 回答 |
| Meta Retrieval | 带时间的查询 | 时间过滤生效 |
| Text2SQL | 关联SQLite → 提问 | SQL生成+执行+结果展示 |
| Excel Agent | 上传Excel → 提问 | Python代码执行+分析 |
| Web Search | 提问需要联网的问题 | 搜索+回答 |
| 记忆功能 | 开启Memory → 多轮对话 | 短期/长期记忆生效 |
| Agent切换 | 切换不同Agent | 功能正常切换 |

**预计耗时**：1天

---

### Phase 6: 评测系统复现（Day 5-7）

**目标**：复现论文中的评测结果

```bash
# 6.1 准备评测数据集
# GAIA数据集
python scripts/data/process_gaia.py

# WebWalkerQA数据集
python scripts/data/process_web_walker_qa.py

# 6.2 配置评测环境变量
# .env中添加:
# JUDGE_LLM_TYPE=chat.completions
# JUDGE_LLM_MODEL=deepseek-chat
# JUDGE_LLM_BASE_URL=https://api.deepseek.com/v1
# JUDGE_LLM_API_KEY=your_key

# 6.3 运行评测
# 单个benchmark
python scripts/run_eval.py --config_name gaia --exp_id gaia_test_001

# WebWalkerQA
python scripts/run_eval.py --config_name ww --exp_id ww_test_001

# 仅运行judge（rollout已完成时）
python scripts/run_eval.py --config_name gaia --exp_id gaia_test_001 --step judge

# 6.4 查看结果
python scripts/db/dump_db.py --exp_id gaia_test_001 --op stat

# 6.5 工具使用分析
python scripts/analysis/tool_usage.py --exp_id gaia_test_001
```

**评测数据集和指标**：

| 数据集 | 规模 | 指标 | 预期复现结果 |
|--------|------|------|-------------|
| Text2SQL (4子集) | 245-1390条 | Accuracy | 27-69% |
| Excel QA | 500条 | LLM Judge | 37.5 |
| FactGuard | 700条 | Accuracy | 88% |
| Sequential-NIAH | 2000条 | Accuracy | 60-85% |
| 元数据检索 | 483条 | NDCG@5 | 50% |

**关键注意**：
- 评测全部通过远程API，不需要本地GPU
- 并发数可调：GAIA建议5，WebWalkerQA建议50
- Judge并发数可设较高（64），因为只是API调用
- 评测结果存入SQLite，支持增量和断点续跑

**预计耗时**：2-3天（含API调用时间）

---

### Phase 7: 记忆系统深度体验（Day 7-8）

**目标**：理解和验证四层记忆机制

```bash
# 7.1 启用记忆功能
# .env:
# memoryEnabled=true
# MEMORY_STORE_PATH=./rag_data/memory_data

# 7.2 测试短期记忆
# 开启Memory → 多轮对话 → 验证上下文保持

# 7.3 测试长期记忆
# 跨session对话 → 验证历史QA被检索

# 7.4 测试技能学习
# 重复相似问题 → 验证技能复用

# 7.5 查看ChromaDB记忆数据
python -c "
import chromadb
client = chromadb.PersistentClient(path='./rag_data/memory_data')
collections = client.list_collections()
for c in collections:
    print(f'{c.name}: {c.count()} documents')
"
```

**预计耗时**：1天

---

### Phase 8: 知识构建深度体验（Day 8-9）

**目标**：理解文档处理全流程

```bash
# 8.1 测试不同分块策略
# 上传同一文档，对比:
# - 无HiChunk: recursive分块 (chunk_size=1000)
# - 有HiChunk: 语义层级分块

# 8.2 测试元数据提取
# 上传含日期的文档 → 检查publish_date, key_timepoints提取

# 8.3 测试增量构建
# 第一次构建 → 添加新文件 → 再次构建 → 验证增量处理

# 8.4 查看ChromaDB向量数据
python -c "
import chromadb
client = chromadb.PersistentClient(path='./rag_data/vector_store')
collections = client.list_collections()
for c in collections:
    print(f'{c.name}: {c.count()} chunks')
    if c.count() > 0:
        sample = c.peek(1)
        print(f'  Sample keys: {list(sample[\"metadatas\"][0].keys())}')
"
```

**预计耗时**：1天

---

## 三、RL后训练相关

> **重要发现**：项目中**没有训练代码**。`configs/agents/examples/rl_train/` 下的配置是用于**收集训练trajectory的Agent配置**，不是训练脚本。

### 3.1 项目中的RL相关内容

```
configs/agents/examples/rl_train/
├── qa_python.yaml    # Python QA Agent配置（用于收集trajectory）
├── qa_wiki.yaml      # Wiki QA Agent配置
└── browser.yaml      # 浏览器Agent配置

pyproject.toml:
rl = [
    "aiolimiter>=1.2.1",              # 速率限制器
    "tencentcloud-sdk-python>=3.0.1474", # 腾讯云SDK
]
```

### 3.2 如果要做RL后训练，需要什么

```
训练框架选择：
├── verl (字节) - 适合大规模RL训练
├── TRL (HuggingFace) - 适合小规模SFT/DPO
├── OpenRLHF - 适合RLHF/PPO训练
└── LLaMA-Factory - 适合SFT/LoRA微调

GPU需求估算（以7B模型为例）：
├── SFT: 2-4张4090 (7B模型BF16约14GB + 优化器状态)
├── DPO: 2-4张4090
├── RLHF/PPO: 4-8张4090 (需要Actor + Critic + Reward Model)
└── GRPO: 4-8张4090

推荐流程：
1. 用Youtu-RAG收集高质量trajectory（项目已有能力）
2. 用LLM Judge标注trajectory质量
3. 用SFT/DPO训练（TRL或LLaMA-Factory）
4. 评估训练效果（复用项目评测框架）
```

### 3.3 8卡4090的RL训练可行性

| 训练方法 | 可训练模型大小 | 4090可行性 | 备注 |
|---------|--------------|:----------:|------|
| LoRA SFT | 7B-14B | ✅ 可行 | 2-4卡 |
| Full SFT | 7B | ✅ 可行 | 4-8卡 |
| DPO | 7B-14B | ✅ 可行 | 4-8卡 |
| RLHF/PPO | 7B | ⚠️ 勉强 | 需要4+卡，显存紧张 |
| GRPO | 7B | ✅ 可行 | 4-8卡 |
| 70B+ | 70B | ❌ 不可行 | 需要A100/H100 |

---

## 四、时间线总览

```
Week 1:
├── Day 1:   Phase 0 (环境准备) + Phase 1 (Embedding部署)
├── Day 2:   Phase 2 (HiChunk部署)
├── Day 3:   Phase 3 (OCR部署) + Phase 4 (Reranker配置)
├── Day 4:   Phase 5 (全链路验证)
├── Day 5-7: Phase 6 (评测复现)
├── Day 7-8: Phase 7 (记忆系统)
└── Day 8-9: Phase 8 (知识构建)

Week 2 (可选):
├── Day 10-11: RL后训练数据收集
├── Day 12-13: SFT/DPO训练
└── Day 14:    训练效果评估
```

**总预计耗时**：1-2周（含调试时间）

---

## 五、风险和应对

| 风险 | 概率 | 影响 | 应对方案 |
|------|:----:|------|---------|
| HiChunk vLLM部署失败 | 中 | 高 | fallback到通用LLM做分块 |
| Flash Attention安装失败 | 低 | 中 | 跳过OCR，使用API替代 |
| 模型下载速度慢 | 中 | 中 | 使用huggingface镜像或预下载 |
| API额度用完 | 低 | 中 | 更换API provider或充值 |
| ChromaDB数据损坏 | 低 | 低 | 删除重建，重新构建知识库 |

---

## 六、检查清单

### 环境检查
- [ ] Python 3.12+
- [ ] uv 包管理器
- [ ] CUDA 12.x
- [ ] 8张4090驱动正常
- [ ] MinIO运行正常
- [ ] DeepSeek API Key

### 服务检查
- [ ] Embedding服务 (GPU 0, port 8501)
- [ ] HiChunk vLLM服务 (GPU 1, port 8502)
- [ ] OCR服务 (GPU 2, port 8503)
- [ ] MinIO服务 (port 9000/9001)
- [ ] 主FastAPI服务 (port 8000)

### 功能检查
- [ ] 文件上传（PDF/Word/Excel/图片）
- [ ] 知识库创建和构建
- [ ] KB Search Agent
- [ ] Meta Retrieval Agent
- [ ] Text2SQL Agent
- [ ] Excel Agent
- [ ] Web Search Agent
- [ ] 记忆功能
- [ ] Agent切换

### 评测检查
- [ ] GAIA评测运行
- [ ] WebWalkerQA评测运行
- [ ] Text2SQL评测运行
- [ ] 评测结果统计
