# Academic Paper Processing & Semantic Network Pipeline (Top5)

这是一个高性能、全自动的学术论文深度处理管线，旨在将数以千计的原始 PDF 论文转化为结构化的知识库，并构建一个多维度的语义推荐网络。

## 🚀 核心工作流 (Pipeline)

项目遵循以下四个核心阶段，确保数据从感官（图像/文本）到逻辑（标签/向量）的升华：

### Phase 0: OCR 提取与清洗
*   **脚本**: `batch_ocr_db.py`
*   **工作内容**: 调用多模态模型（如 Qwen-VL）对 `ScihubTop5` 目录下的 PDF 进行全量识别，生成结构化的 Markdown 源码。

### Phase 1: 多维度深度分析
*   **脚本**: `analyze_papers_db.py`
*   **工作内容**: 针对 OCR 后的内容，利用大模型提取 14 个核心学术指标（研究问题、核心变量、识别挑战、估计结果等），并将结果持久化至 SQLite 数据库 `articles` 表中。

### Phase 2: 带理由的量化打标 (Tagging)
*   **脚本**: `tagging_papers_batch.py`
*   **工作内容**: 
    1. 依据 `Education` 目录下的标签库进行语义匹配。
    2. 输出不仅包含标签名，还包含 **Score (相关度得分)** 和 **Reason (详细判断理由)**。
    3. 支持断点续传：若数据库中缺失分值或理由，可运行 `fill_missing_tags.py` 进行数据追溯。

### Phase 3: 矩阵加速的向量网络 (Vectorization)
*   **脚本**: `build_vector_network.py`
*   **技术亮点**:
    *   **多维向量**: 为每篇文章在 11 个核心特征维度上生成 Embedding（使用 `text-embedding-v3`）。
    *   **性能飞跃**: 废弃了传统的 $O(N^2)$ 嵌套循环，采用 **NumPy 矩阵点积 (`np.dot`)** 算法。
    *   **效率对比**: 3,000 篇论文的全局相似度对齐时间从数小时缩短至 **1 分钟内**。

---

## 🛠️ 技术架构

*   **数据库**: SQLite (`articles.db`) - 存储全文、分析结论、原始 BLOB 向量及标签。
*   **API 管理**: 采用 API Key 循环池机制，支持大规模并发请求及自动容错。
*   **计算加速**: 使用 L2 归一化后的矩阵运算，确保存储与计算的数学严谨性。
*   **可视化监控**: `dashboard.py` (基于 Streamlit) - 提供漏斗转化图、单篇效果深度预览及任务管理中心。

## 📂 目录结构

*   `ScihubTop5/`: 原始 PDF 存放地。
*   `Analysis_Output/`: 存储每篇文章的中间产物（MD 分片、标签 JSON、相似度结果）。
*   `Education/`: 包含四个维度的学术标签库（Excel/CSV）。
*   `Pipeline_Full_Implementation_Case/`: 存放用于验收的工作流完整产物样本。

## 💻 运行建议

1.  **数据初筛**: 确保环境变量 `.env` 中填入足够的 API Key。
2.  **执行分析**: `python analyze_papers_db.py`
3.  **量化打标**: `python tagging_papers_batch.py`
4.  **构建网络**: `python build_vector_network.py`
5.  **启动监控**: `streamlit run dashboard.py`

---
*本项目已完整实现对经济学 Top 5 期刊论文的自动化知识提取与语义索引。*
