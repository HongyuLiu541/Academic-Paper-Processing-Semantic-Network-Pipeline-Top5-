import sqlite3
import os
import sys
import tempfile
import itertools
import time
import re
import json
import threading
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

import dashscope
import fitz  # PyMuPDF
from tqdm import tqdm

# --- 预编译正则表达式以提升速度 ---
RE_PARENS_NUM = re.compile(r"\(\d+\.\d+\)")
RE_STAT_KEYWORDS = re.compile(r"(?i)R2|R-squared|Observations|Notes:|Significant at")
RE_MATH_SYMBOLS = re.compile(r"[βΣγτμλσ⊗∼×±≠≤≥∑∫∝∞∈]")
RE_STRUCT_KEYWORDS = re.compile(r"(?i)Table \d+|Equation|\\sum|\\int")

# ================= 1. 环境与路径配置 =================
BASE_DIR = Path(r"F:\Tutorial_Top5\Top5")
QWEN_OCR_DIR = Path(r"F:\Tutorial_Top5\Qwen OCR")
DB_PATH = BASE_DIR / "articles.db"
ENV_PATH = QWEN_OCR_DIR / ".env"
CACHE_DIR = BASE_DIR / "ocr_cache"
CACHE_DIR.mkdir(exist_ok=True)

# 并发控制
# 注意：API 限制通常由 API Key 数量决定。如果有 5 个 Key，建议并发设为 5-10
MAX_PAPER_WORKERS = 9  # 同时处理的文章数
MAX_PAGE_OCR_WORKERS = 10 # 每篇文章 OCR 时的页面并行度

# ================= 2. API Key 池管理 =================err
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

API_KEY_POOL = load_api_keys()
POOL_LOCK = threading.Lock()

def get_next_key():
    with POOL_LOCK:
        return next(API_KEY_POOL)

# ================= 3. 页面类型智能判定 =================
def is_complex_page(page, text_content):
    """
    判定页面是否需要 OCR (优化版: 降低精细度提升速度)。
    策略：先进行快速文本模式匹配，仅在命中特征时才调用昂贵的 get_text("blocks") 校验布局。
    """
    clean_text = text_content.strip()
    if len(clean_text) < 50: return True # 极短文本通常是扫描页或图表
    
    # 1. 快速检查特征 (不涉及布局)
    # 检查显著性星号 (星号检查极快)
    has_stars = '*' in clean_text
    
    # 检查括号数字、统计关键词、数学符号及结构化关键词
    has_parens = RE_PARENS_NUM.search(clean_text)
    has_stat = RE_STAT_KEYWORDS.search(clean_text)
    has_math = RE_MATH_SYMBOLS.search(clean_text)
    has_struct = RE_STRUCT_KEYWORDS.search(clean_text)
    
    # 如果没有任何复杂特征，直接返回 False，避免调用 page.get_text("blocks")
    if not (has_stars or has_parens or has_stat or has_math or has_struct):
        return False
        
    # 2. 命中特征后，通过布局块数量进行二次判定 (提高阈值以降低 OCR 频率)
    blocks = page.get_text("blocks")
    num_blocks = len(blocks)
    
    # 表格/回归结果特征 (星号、括号或统计词): 阈值从 20 提高到 30
    if (has_stars or has_parens or has_stat) and num_blocks > 30:
        return True
        
    # 数学符号特征: 阈值从 15 提高到 25
    if has_math and num_blocks > 25:
        return True
        
    # 结构化关键词特征: 阈值从 30 提高到 45
    if has_struct and num_blocks > 45:
        return True 
        
    return False

# ================= 4. OCR 核心逻辑 =================
def ocr_single_page(image_path, paper_id, page_num, model="qwen-vl-plus"):
    cache_file = CACHE_DIR / str(paper_id) / f"p{page_num:03d}.json"
    if cache_file.exists():
        with open(cache_file, "r", encoding="utf-8") as f:
            return json.load(f)["text"]

    api_key = get_next_key()
    messages = [{"role": "user", "content": [{"image": f"file://{image_path}"}, {"text": "Transcribe all visible content from the image into standard Markdown format."}]}]
    
    try:
        response = dashscope.MultiModalConversation.call(model=model, messages=messages, api_key=api_key)
        if response.status_code != 200:
            return f"❌ OCR ERROR (P{page_num}): {response.message}"
        
        content = response.output.choices[0].message.content
        text = "\n".join([it["text"] for it in content if "text" in it]).strip()
        
        # 写入缓存
        (CACHE_DIR / str(paper_id)).mkdir(parents=True, exist_ok=True)
        with open(cache_file, "w", encoding="utf-8") as f:
            json.dump({"text": text, "ts": time.time()}, f, ensure_ascii=False)
        return text
    except Exception as e:
        return f"❌ OCR EXCEPTION (P{page_num}): {e}"

# ================= 5. 单篇文章处理主函数 =================
def process_article_hybrid(paper_id, title):
    # 动态获取 PDF Blob，避免内存一次性爆炸
    try:
        with sqlite3.connect(DB_PATH, timeout=60) as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT pdf_content FROM articles WHERE Paperid=?", (paper_id,))
            res = cursor.fetchone()
            pdf_blob = res[0] if res else None
    except Exception as e:
        return f"DB_QUERY_ERROR: {e}", "[FAILED-DB]"

    if not pdf_blob: return "NA", "[MISSING]"
    
    try:
        doc = fitz.open(stream=pdf_blob, filetype="pdf")
        num_pages = len(doc)
        results = [None] * num_pages
        
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            
            # --- 阶段 1: 判定与准备 ---
            ocr_tasks = []
            for i in range(num_pages):
                page = doc[i]
                raw_text = page.get_text()
                
                if is_complex_page(page, raw_text):
                    # 准备 OCR
                    img_path = tmp_path / f"p{i+1:03d}.jpg"
                    page.get_pixmap(dpi=150).save(str(img_path))
                    ocr_tasks.append((i, str(img_path.resolve())))
                else:
                    # 快速提取
                    blocks = page.get_text("blocks")
                    blocks.sort(key=lambda b: (b[1], b[0]))
                    results[i] = "\n\n".join([b[4].strip() for b in blocks if b[4].strip()])
            
            if len(ocr_tasks) > 0:
                tqdm.write(f"📝 Paper {paper_id}: {num_pages}页中检测到 {len(ocr_tasks)}页 需 OCR 处理...")
            else:
                tqdm.write(f"⚡ Paper {paper_id}: 全文文字版，秒级完成。")

            # --- 阶段 2: 并发执行 OCR 任务 ---
            if ocr_tasks:
                with ThreadPoolExecutor(max_workers=MAX_PAGE_OCR_WORKERS) as executor:
                    futures = {executor.submit(ocr_single_page, path, paper_id, idx+1): idx for idx, path in ocr_tasks}
                    for future in as_completed(futures):
                        idx = futures[future]
                        results[idx] = future.result()
            
            doc.close()
            
            # --- 阶段 3: 合并与截断 (参考文献检测) ---
            final_md = []
            for text in results:
                final_md.append(text)
                # 参考文献截断 logic 保持不变
                if (len(final_md) > num_pages * 0.15) and (re.search(r"(?im)^\s*#{1,3}\s+(References|Bibliography|参考文献|BIBLIOGRAPHY).*", text)):
                    break
                    
            tag = f"[HYBRID: {len(ocr_tasks)} OCR / {num_pages-len(ocr_tasks)} TEXT]"
            return "\n\n".join(final_md), tag

    except Exception as e:
        return f"ERROR: {e}", "[FAILED]"

# ================= 6. 管线主逻辑 =================
def main():
    print("="*50)
    print("🚀 启动专业版高性能 Hybrid OCR 管线 (v3.2)")
    print("--- 策略：文字版秒提 + 复杂页自动转 OCR ---")
    print("="*50 + "\n")
    
    # 1. 读取任务 (仅取 ID 和 Title，不取 Blob)
    print("📋 正在从数据库检索待处理任务列表...")
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    # 恢复 Non-empirical 过滤，确保只处理实证相关的 PDF
    query = """
    SELECT Paperid, title 
    FROM articles 
    WHERE has_pdf=1 AND is_processed=0 
    AND (analysis_result IS NULL OR analysis_result != 'Non-empirical')
    """
    cursor.execute(query)
    tasks = cursor.fetchall()
    conn.close()
    
    if not tasks:
        print("🎉 所有任务已处理完成！")
        return

    print(f"📦 发现 {len(tasks)} 篇待处理论文，开始并行处理 (并发: {MAX_PAPER_WORKERS})...\n")

    # 2. 并发处理多篇文章
    with ThreadPoolExecutor(max_workers=MAX_PAPER_WORKERS) as executor:
        futures = {executor.submit(process_article_hybrid, pid, title): pid for pid, title in tasks}
        
        with tqdm(total=len(tasks), desc="🏆 总管线进度", unit="篇", dynamic_ncols=True) as pbar:
            for future in as_completed(futures):
                paper_id = futures[future]
                try:
                    md_res, tag = future.result()
                    
                    # 实时回填数据库
                    with sqlite3.connect(DB_PATH, timeout=60) as update_conn:
                        update_conn.execute(
                            "UPDATE articles SET markdown_content=?, is_processed=1 WHERE Paperid=?",
                            (md_res, paper_id)
                        )
                    pbar.set_postfix_str(f"ID:{paper_id} {tag[:20]}")
                except Exception as e:
                    print(f"\n❌ Paper {paper_id} 严重异常: {e}")
                
                pbar.update(1)

    print("\n✅ 处理完毕！")

if __name__ == "__main__":
    main()
