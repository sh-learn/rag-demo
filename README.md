# 🔍 RAG Demo — 检索增强生成系统

> A Retrieval-Augmented Generation (RAG) system built with ChromaDB, Sentence Transformers, and Anthropic Claude.

## 📖 项目简介

本项目实现了一个完整的 **RAG（Retrieval-Augmented Generation）** 流程，展示了如何通过检索外部知识库来增强大语言模型的回答能力，避免模型"幻觉"问题。

**核心功能：**
- 📄 将文本文档转化为向量并存储到向量数据库
- 🔎 根据用户问题进行语义检索，找到最相关的文档
- 🤖 将检索到的文档作为上下文，由 LLM 生成准确的回答
- ❌ 当知识库中没有相关信息时，模型会如实告知，而非编造答案

## 🏗️ 系统架构

```mermaid
graph LR
    A[用户提问] --> B[Query Embedding]
    B --> C[向量相似度检索]
    C --> D[Top-K 相关文档]
    D --> E[构造 Prompt]
    E --> F[LLM 生成回答]
    F --> G[返回答案 + 来源]

    subgraph 离线索引
        H[原始文档] --> I[Document Embedding]
        I --> J[(ChromaDB 向量数据库)]
    end

    J --> C
```

## 🛠️ 技术栈

| 组件 | 技术 | 说明 |
|------|------|------|
| 向量化模型 | [Sentence Transformers](https://www.sbert.net/) (`all-MiniLM-L6-v2`) | 将文本转换为 384 维向量 |
| 向量数据库 | [ChromaDB](https://www.trychroma.com/) | 轻量级向量存储和相似度检索 |
| 大语言模型 | [Anthropic Claude](https://www.anthropic.com/) | 基于检索上下文生成自然语言回答 |
| 配置管理 | [python-dotenv](https://github.com/theskumar/python-dotenv) | 安全管理 API 密钥等敏感信息 |

## 📁 项目结构

```
rag-demo/
├── README.md              # 项目说明文档
├── requirements.txt       # Python 依赖
├── .env.example           # 环境变量模板（不含真实密钥）
├── .gitignore             # Git 忽略规则
├── main.py                # 程序入口
└── src/
    ├── __init__.py
    ├── config.py           # 配置管理（从环境变量读取 API Key）
    ├── embeddings.py       # 文档向量化模块
    ├── retriever.py        # 向量检索模块
    └── generator.py        # LLM 生成回答模块
```

## 🚀 快速开始

### 1. 克隆项目

```bash
git clone https://github.com/your-username/rag-demo.git
cd rag-demo
```

### 2. 安装依赖

```bash
# 建议使用虚拟环境
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

pip install -r requirements.txt
```

### 3. 配置环境变量

```bash
# 复制环境变量模板
cp .env.example .env

# 编辑 .env 文件，填入你的 API Key
# ANTHROPIC_API_KEY=sk-your-actual-key
# ANTHROPIC_BASE_URL=https://api.anthropic.com  (可选，自定义 API 地址)
```

> ⚠️ **安全提示**：`.env` 文件已在 `.gitignore` 中配置忽略，不会被提交到 Git 仓库。

### 4. 运行

```bash
python main.py
```

## 📝 示例输出

```
============================================================
RAG (Retrieval-Augmented Generation) Demo
============================================================

📌 Step 1: Loading embedding model...
Model loaded. Embedding dimension: 384

📌 Step 2: Indexing documents into vector database...
Added 7 documents to vector database ✅

📌 Step 3: Initializing LLM generator...

📌 Step 4: Running RAG queries...
------------------------------------------------------------

❓ Question: Q3的净利润是多少？
📄 Retrieved 3 documents:
   [1] Q3营收为8.5亿元，其中云服务占比60%
   [2] Q3财报显示公司净利润为2.3亿元，同比增长15%
   [3] CEO张三于2020年创立公司，总部位于北京
💡 Answer: 根据参考文档，Q3净利润为2.3亿元，同比增长15%。
------------------------------------------------------------

❓ Question: 公司有多少员工？
📄 Retrieved 3 documents:
   [1] 公司员工总数为3000人，研发团队占40%
   [2] ...
💡 Answer: 公司员工总数为3000人，其中研发团队占40%（约1200人）。
------------------------------------------------------------

❓ Question: 公司的股价是多少？
📄 Retrieved 3 documents:
   [1] ...
💡 Answer: 文档中没有相关信息。
------------------------------------------------------------
```

## 🔑 核心模块说明

### config.py — 配置管理
- 使用 `python-dotenv` 从 `.env` 文件加载环境变量
- 提供获取 API Key、Base URL、模型名称的函数
- 包含输入校验和友好的错误提示

### embeddings.py — 文档向量化
- 封装 `SentenceTransformer` 模型的加载和编码
- 支持批量文档编码和单条查询编码
- 使用 `all-MiniLM-L6-v2` 模型，输出 384 维向量

### retriever.py — 向量检索
- 基于 ChromaDB 实现文档的存储和相似度检索
- 支持配置 Top-K 返回数量
- 使用余弦相似度进行语义匹配

### generator.py — LLM 生成
- 封装 Anthropic Claude API 调用
- 使用 System Prompt 约束模型行为（不编造信息）
- 将检索到的文档作为上下文注入 Prompt

## 🔮 扩展方向

- [ ] 支持从文件（PDF/TXT/Markdown）加载文档
- [ ] 添加文档分块（Chunking）策略
- [ ] 支持持久化向量数据库（ChromaDB PersistentClient）
- [ ] 添加 Web API 接口（FastAPI）
- [ ] 支持多种 LLM 后端（OpenAI、本地模型等）
- [ ] 添加检索效果评估指标（Recall@K、MRR）
- [ ] 实现 Hybrid Search（向量检索 + 关键词检索）

## 📄 License

MIT License
