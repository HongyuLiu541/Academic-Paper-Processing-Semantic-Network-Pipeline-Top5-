import sqlite3
import os
import sys
import json
import itertools
import time
import re
import threading
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from openai import OpenAI
from tqdm import tqdm

# 1. 配置路径
BASE_DIR = Path(r"F:\Tutorial_Top5\Top5")
EDUCATION_DIR = Path(r"F:\Tutorial_Top5\Education")
QWEN_OCR_DIR = Path(r"F:\Tutorial_Top5\Qwen OCR")
DB_PATH = BASE_DIR / "articles.db"
ENV_PATH = QWEN_OCR_DIR / ".env"
OUTPUT_DIR = BASE_DIR / "Analysis_Output"

OUTPUT_DIR.mkdir(exist_ok=True)

# --- 全局运行模式配置 ---
# "multi-step": 之前的多步缓存模式 (4次请求，命中缓存廉价)
# "single-pass": 一次性全量提取模式 (1次请求，彻底避开缓存丢失风险)
ANALYZE_MODE = "single-pass" 

# 2. 加载 API Keys
def load_api_keys():
    if not ENV_PATH.exists():
        raise FileNotFoundError(f"找不到配置文件: {ENV_PATH}")
    
    with open(ENV_PATH, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip().startswith("DASHSCOPE_API_KEYS"):
                keys_str = line.split("=", 1)[1].strip().strip("'\"")
                keys = [k.strip() for k in keys_str.split(",") if k.strip()]
                return itertools.cycle(keys)
    raise ValueError("配置文件中未找到 DASHSCOPE_API_KEYS")

class ThreadSafeCycle:
    def __init__(self, iterable):
        self.iterable = list(iterable)
        self.iterator = itertools.cycle(self.iterable)
        self.lock = threading.Lock()

    def __next__(self):
        with self.lock:
            return next(self.iterator)

# 3. 核心 Prompt 定义 (基于 Education/tasks.md)
ROLE_PROMPT = """你是一名顶尖的计量经济学大学教师，擅长从顶级期刊论文中提取关键计量经济学信息，并将其转化为结构化的教学案例素材。
## Task
请阅读上传的论文文件，严格按照下方的【输出结构】提取关键信息。

## Constraints and Rules
1. **严格基于原文**：所有提取内容必须直接源自提供的文档。严禁编造、推测或引入外部知识。
2. **缺失处理**：如果论文的某一部分没有明确提及或无法从文中推断出具体信息，该字段必须严格输出为 "NA"。不要尝试填补空白。
3. **语言风格**：使用专业、精炼的学术中文。对于核心变量和模型，保留必要的英文术语（如 IV, DID, RDD, Fixed Effects 等），严禁在正文描述中滥用日常英文。
4. **格式要求**：请使用 Markdown 格式，利用标题、列表和加粗来增强可读性。
5. **结果列表**：在“估计结果列表”和“稳健性分析”部分，必须严格以 Markdown 表格形式呈现。
6. **禁止任何理由**：直接输出提取结果，严禁输出任何分析过程、判断理由或冗余的开场白/结束语。
7. **预备内容硬约束**：“### 0. 预备内容”仅能回答“Non-empirical”或“是”这两个字，严禁附带任何解释。
"""

QUESTIONS = [
    # 第一步：极简判断 + 基础维度
    """### 0. 预备内容
请对论文进行以下判断（仅回答“Non-empirical”或“是”，禁止输出任何其他文字）：
- 判断该论文是否包含应用计量经济学模型或方法开展的实证研究。
- **判断结果为“是”的标准**：必须包含使用现实数据、利用计量经济学方法和模型开展这两个要素。
- **判断结果为“Non-empirical”的标准**：以下四种情况不算实证研究：（1）论文仅有数值模拟；（2）通过模型参数校准进行模拟或者反事实分析；（3）仅有典型事实的统计或者图表分析；（4）仅有理论推导和分析。

**规则**：
- 如果判断结果为“Non-empirical”，请直接输出 "Non-empirical" 并立即终止后续所有输出。
- 如果判断结果为“是”，则开始提取（直接给结果）：

### 1. 研究背景 (Research Background)
- 简述研究发生的现实背景或理论缺口。
- **要求**：请输出为一个或者数个段落，约300-600字。**必须翻译并改写为专业、精炼的学术中文**（严禁直接粘贴英文原文）。

### 2. 研究问题 (Research Question)
- 用一句话清晰概括核心因果问题（X 对 Y 的影响）。
- **要求**：**必须使用中文表述**（中文长度不超过 100 字）。

### 3. 数据来源 (Data Sources)
- 列出主要数据集名称、时间跨度、地理范围及数据层级（如：城市级、个体级）。
- **要求**：请以罗列（item）的形式列出。**所有内容必须翻译为中文**。

### 4. 核心变量 (Key Variables)
- **被解释变量 (Y)**：定义及构造方式。
- **核心解释变量 (X)**：定义及构造方式。
- **工具变量/识别变量 (Z/IV)**：如有，详细说明其定义及来源。
- **控制变量**：列举主要的控制变量类别。
- **要求**：请以罗列（item）的形式列出。核心变量名和原始定义必须翻译成中文（可括号中保留变量简称）。""",
    
    # 第二步：模型与策略
    """### 5. 核心模型 (Core Model)
- 写出核心的计量经济学方程（使用 LaTeX 格式列出模型，并配以文字描述），并明确使用的估计方法（如 OLS, 2SLS, FE, Diff-in-Diff 等）。
- **要求**：计量经济学模型必须严格按照原文公式书写，并解释公式中的变量名。所有描述内容**必须翻译并改写为中文**。

### 6. 识别挑战 (Identification Challenges)
- 明确指出文章讨论的识别挑战（如：反向因果、遗漏变量、测量误差等）。
- **要求**：请输出为一个或者数个段落，约300-600字。**必须使用中文深度解析**，严禁简单摘抄原文。

### 7. 解决方案 (Identification Strategy)
- 详细描述作者如何解决上述挑战（如：IV 的具体逻辑、自然实验的设计、平行趋势检验等）。
- **要求**：请输出为一个或者数个段落，请强调识别的逻辑，约300-600字。**必须使用专业学术中文撰写**。""",

    # 第三步：结果与稳健性
    """### 8. 估计结果列表 (Estimation Results Table)
| 模型规格 | 因变量 | 核心自变量 | 系数估计值 | 显著性 | 样本量 (N) | 备注 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
*(注：请提取文中最重要的 1-3 个基准回归结果填入此表格中)*
- **要求**：**表格中的标题和备注属性必须使用中文**。

### 9. 研究结果诠释 (Interpretation of Results)
- 解释核心系数的经济学含义（大小、方向、显著性）。
- 提及重要的稳健性检验结果（如有）。
- **要求**：请输出为一个或者数个段落，约300-1000字。**必须翻译为专业、精炼的学术中文**（严禁保留英文原句）。

### 10. 政策启示 (Policy Implications)
- 总结文章提出的政策建议或反事实推演结论。
- **要求**：请输出为一个或者数个段落，约300-600字。**必须使用中文撰写**。

### 11. 稳健性与敏感性分析深度拆解 (Robustness and Sensitivity Deep Dive)
- 关键稳健性检验列表：列出文中最重要的3-5个稳健性检验。请输出为如下表格：
| 模型规格 | 因变量 | 核心自变量 | 系数估计值 | 显著性 | 样本量 (N) | 备注 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
- 敏感性分析结论：核心系数在何种极端假设下会发生符号翻转或显著性消失？
- 异质性分析亮点：文章是否发现了不同子样本下的显著差异？
- **要求**：除表格外，其余部分请输出为一个或者数个段落。**全文必须使用中文翻译与改写**。""",

    # 第四步：评估与教学
    """### 12. 潜在局限与批评 (Limitations and Subsequent Critiques)
- 作者自陈局限：作者在文中“结论与讨论”部分主动承认的不足。
- 批判式评价：该文识别策略或结论的主要质疑点。
- **要求**：请输出为一个或者数个段落，**必须翻译为中文**。

### 13. 识别策略的“反事实”推演 (Counterfactual Strategy Analysis)
- 朴素估计量偏差方向：如果不使用文中的高级识别策略，会出现哪些问题。
- 替代方法推演：如果作者使用了另一种流行的方法，可能会得到什么结论？
- “如果没有发生”的情景：平行趋势的反事实描述。
- **要求**：请输出为一个或者数个段落，约300-600字。**必须翻译并改写为中文**。

### 14. 教学讨论题与课堂活动建议 (Pedagogical Discussion Questions)
- 核心辩论题 / 延伸作业建议 / 跨学科联想。
- **要求**：请输出为一个或者数个段落，约300-600字。**必须使用中文表述**。"""
]
# 4. 清理大模型废话
def clean_llm_text(text):
    """
    清理大模型输出中的冗余开场白和结束语。
    注意：必须保留 Markdown 表格分隔符 (| :--- |) 和代码块标记 (```)。
    """
    # 仅移除明确属于“废话”且出现在行首的特定模式
    patterns = [
        r"^根据提供的.*提取.*",
        r"^以上是.*内容.*",
        r"^希望这些信息对您有所帮助.*",
        r"^请注意，以下是.*",
    ]
    lines = text.split('\n')
    cleaned_lines = []
    for line in lines:
        stripped = line.strip()
        # 排除掉那些明确的废话行
        if any(re.match(p, stripped) for p in patterns):
            continue
        # 特外：只有当行仅包含 ```markdown 或 ``` 且出现在内容的极其边缘时，才考虑清理
        # 但为了稳妥起见，我们选择保留所有 ``` 标记，由前台渲染引擎处理
        cleaned_lines.append(line)
    return "\n".join(cleaned_lines).strip()

# 5. 分析单篇文章
# 5. 分析单篇文章
# 5. 分析单篇文章
def analyze_article(paper_id, full_text, api_key_pool):
    client = OpenAI(
        api_key=next(api_key_pool),
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1"
    )
    
    start_time = time.time()
    print(f"\n🔍 [Paper {paper_id}] 开始深度分析 (原文长度: {len(full_text)})")
    
    system_prompt = f"{ROLE_PROMPT}\n\n<paper_text>\n{full_text}\n</paper_text>\n\n注意：请直接开始输出内容，严禁任何开场白或结束语。"
    
    all_responses = []
    
    for i, q in enumerate(QUESTIONS):
        step_start = time.time()
        print(f"📡 [Paper {paper_id}] 正在执行步骤 {i+1}/4...")
        
        # 💡 【核心修复 1：绝对静态的前缀】
        # 抛弃 conversation_history，每次只发送静态的长文 System 和当前的问题。
        # 保证 System 的几万字一字节都不差，100% 触发廉价缓存！
        current_messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": q}
        ]
        
        response = client.chat.completions.create(
            model="qwen-plus",
            messages=current_messages,
            temperature=0.1,
            extra_headers={"x-dashscope-session-cache": "enable"} 
        )
        content = response.choices[0].message.content
        
        # 💡 【核心修复 2：提取并打印真实的缓存数据】
        # 安全地获取 Usage 字典，防止不同版本 OpenAI SDK 的属性冲突
        usage_dict = response.usage.model_dump() if hasattr(response.usage, "model_dump") else vars(response.usage)
        prompt_tokens = usage_dict.get('prompt_tokens', 0)
        cached_tokens = 0
        if 'prompt_tokens_details' in usage_dict and usage_dict['prompt_tokens_details']:
            cached_tokens = usage_dict['prompt_tokens_details'].get('cached_tokens', 0)
        
        step_elapsed = time.time() - step_start
        print(f"✅ [Paper {paper_id}] 步骤 {i+1} 完成，用时 {step_elapsed:.1f}s | 消耗输入: {prompt_tokens} (🎯 命中缓存: {cached_tokens})")
        
        # 第一步判定：超强力正则重写
        if i == 0:
            if "Non-empirical" in content:
                print(f"🚫 [Paper {paper_id}] 判定为 Non-empirical，终止后续步骤。")
                return "Non-empirical"
            
            new_content = re.sub(r'(### 0\..*?)(### 1\.)', r'### 0. 预备内容\n是\n\n\2', content, flags=re.S)
            if new_content == content: 
                 body_parts = re.split(r'### 1\.', content)
                 if len(body_parts) > 1:
                     content = "### 0. 预备内容\n是\n\n### 1." + body_parts[1]
            else:
                content = new_content

        all_responses.append(content)
                
    total_elapsed = time.time() - start_time
    print(f"🏆 [Paper {paper_id}] 深度分析全部完成！总计用时 {total_elapsed:.1f}s")
    return "\n\n".join(all_responses)

# 5.1 分析单篇文章 (终极一次性提取版)
def analyze_article_single_pass(paper_id, full_text, api_key_pool):
    client = OpenAI(
        api_key=next(api_key_pool),
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1"
    )
    
    start_time = time.time()
    print(f"\n🔍 [Paper {paper_id}] 开始全量深度分析 (原文长度: {len(full_text)})")
    
    system_prompt = f"{ROLE_PROMPT}\n\n<paper_text>\n{full_text}\n</paper_text>\n\n注意：请直接开始输出内容，严禁任何开场白或结束语。"
    
    # 💡【核心改动】：把之前的 4 步问题，用换行符硬拼成 1 个超级问题
    combined_question = "\n\n".join(QUESTIONS)
    
    print(f"📡 [Paper {paper_id}] 正在执行全量合并提取 (模式: {ANALYZE_MODE})...")
    
    current_messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": combined_question}
    ]
    
    try:
        response = client.chat.completions.create(
            model="qwen-plus",
            messages=current_messages,
            temperature=0.1,
            max_tokens=8000  # 强制给足输出空间
        )
        content = response.choices[0].message.content
        
        # 获取 Token 消耗统计
        usage_dict = response.usage.model_dump() if hasattr(response.usage, "model_dump") else vars(response.usage)
        prompt_tokens = usage_dict.get('prompt_tokens', 0)
        
        print(f"✅ [Paper {paper_id}] 全量提取完成！| 消耗输入: {prompt_tokens}")
        
        # 第一步判定：检测是否为 Non-empirical
        if "Non-empirical" in content[:200]: 
            print(f"🚫 [Paper {paper_id}] 判定为 Non-empirical，终止处理。")
            return "Non-empirical"
        
        # 强制格式规范化
        new_content = re.sub(r'(### 0\..*?)(### 1\.)', r'### 0. 预备内容\n是\n\n\2', content, flags=re.S)
        if new_content == content: 
             body_parts = re.split(r'### 1\.', content)
             if len(body_parts) > 1:
                 content = "### 0. 预备内容\n是\n\n### 1." + body_parts[1]
        else:
            content = new_content
            
        total_elapsed = time.time() - start_time
        print(f"🏆 [Paper {paper_id}] 处理成功！总计用时 {total_elapsed:.1f}s")
        return content

    except Exception as e:
         print(f"❌ [Paper {paper_id}] API 请求失败: {e}")
         return "NA"



# 6. 保存各部分文件 (ID_1.md ... ID_14.md)
def save_split_files(paper_id, full_analysis):
    paper_dir = OUTPUT_DIR / str(paper_id)
    paper_dir.mkdir(exist_ok=True)
    
    # 正则提取各个章节
    # 优化点：支持 #, ##, ### 等多级标题，以及数字后的点、冒号、顿号等分隔符
    sections = re.split(r'\n#{1,4}\s+(\d+)[\.、:：]?\s*', full_analysis)
    
    content_map = {}
    if len(sections) > 1:
        # 如果第一部分不是空的，说明第0项之前有内容
        for i in range(1, len(sections), 2):
            num = sections[i]
            body = sections[i+1].strip()
            
            # 针对 0. 预备内容 进行超强制截断
            if num == "0":
                body = "Non-empirical" if "Non-empirical" in body or "否" in body else "是"
            
            # 其他部分清理正文中的废话
            else:
                body = clean_llm_text(body)
            
            content_map[num] = body
            
    # 保存 1-14
    for n in range(1, 15):
        n_str = str(n)
        file_path = paper_dir / f"{paper_id}_{n_str}.md"
        content = content_map.get(n_str, "NA")
        with open(file_path, "w", encoding="utf-8") as f:
            f.write(content)
            
    # 生成 ID_0.md (1-11 汇总)
    summary_path = paper_dir / f"{paper_id}_0.md"
    summary_content = ""
    for n in range(1, 12):
        n_str = str(n)
        summary_content += f"### {n}. {content_map.get(n_str, 'NA')}\n\n"
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write(summary_content)

def process_single_article(paper_id, md_text, api_key_pool):
    """处理单篇文章的逻辑 (单篇文章内部调用是顺序的)"""
    # 【修复三：增加最外层 try-except，防止任何单篇错误导致进度条混淆或线程崩溃】
    try:
        if ANALYZE_MODE == "single-pass":
            analysis_text = analyze_article_single_pass(paper_id, md_text, api_key_pool)
        else:
            # 这里的 analyze_article 内部会按顺序调用 QUESTIONS 中的 4 个 Query
            analysis_text = analyze_article(paper_id, md_text, api_key_pool)
        
        if analysis_text and analysis_text != "Non-empirical":
            # 存入数据库
            update_conn = sqlite3.connect(DB_PATH, timeout=60)
            update_cursor = update_conn.cursor()
            update_cursor.execute("UPDATE articles SET analysis_result=? WHERE Paperid=?", (analysis_text, paper_id))
            update_conn.commit()
            update_conn.close()
            
            # 生成分割文件
            save_split_files(paper_id, analysis_text)
        else:
            # 标记为非实证研究
            update_conn = sqlite3.connect(DB_PATH, timeout=60)
            update_cursor = update_conn.cursor()
            update_cursor.execute("UPDATE articles SET analysis_result='Non-empirical' WHERE Paperid=?", (paper_id,))
            update_conn.commit()
            update_conn.close()
        return True
        
    except Exception as e:
        # 发生错误时，将错误打印在控制台，但不会阻断其他线程运行
        # 数据库状态也不会被更新，方便以后重新跑这批失败的文章
        print(f"\n❌ [Paper {paper_id}] 致命错误，处理失败: {e}")
        return False

# 7. 主循环
def main():
    MAX_WORKERS = 5  # 增加并发数，处理多篇文章
    
    with open(ENV_PATH, "r", encoding="utf-8") as f:
        keys = []
        for line in f:
            if line.strip().startswith("DASHSCOPE_API_KEYS"):
                keys_str = line.split("=", 1)[1].strip().strip("'\"")
                keys = [k.strip() for k in keys_str.split(",") if k.strip()]
                break
    
    if not keys:
        print("错误: 配置文件中未找到 DASHSCOPE_API_KEYS")
        return
        
    api_key_pool = ThreadSafeCycle(keys)

    conn = sqlite3.connect(DB_PATH, timeout=60)
    cursor = conn.cursor()
    
    # 获取已完成 OCR 但尚未分析的文章
    cursor.execute("SELECT Paperid, markdown_content FROM articles WHERE is_processed=1 AND analysis_result IS NULL")
    articles = cursor.fetchall()
    conn.close() # 读取完后立即关闭，由各个线程自己管理更新连接
    
    # 过滤掉内容为空或为 "NA" 的文章
    valid_articles = []
    for pid, text in articles:
        if text and text.strip() != "" and text.strip() != "NA":
            valid_articles.append((pid, text))
        else:
            print(f"⚠️ Paper {pid}: Markdown 内容为空或为 NA，标记为 Non-empirical 并跳过。")
            update_conn = sqlite3.connect(DB_PATH, timeout=60)
            update_cursor = update_conn.cursor()
            update_cursor.execute("UPDATE articles SET analysis_result='Non-empirical' WHERE Paperid=?", (pid,))
            update_conn.commit()
            update_conn.close()
            
    if not valid_articles:
        print("🎉 没有待分析的有效文章。")
        return

    print(f"🚀 开始分析 {len(valid_articles)} 篇文章 (并发数: {MAX_WORKERS})...")
    
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        # 使用 list 让它立即开始迭代并提交任务，同时配合 tqdm 显示进度
        futures = {executor.submit(process_single_article, pid, text, api_key_pool): pid for pid, text in valid_articles}
        
        for future in tqdm(as_completed(futures), total=len(futures), desc="深度分析中"):
            future.result()

    print("✅ 分析任务完成！")

if __name__ == "__main__":
    main()
