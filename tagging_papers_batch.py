import os
import json
import time
import math
import itertools
import threading
import sqlite3
import pandas as pd
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from openai import OpenAI
from tqdm import tqdm

# ================= 1. 配置路径与环境 =================
BASE_DIR = Path(r"F:\Tutorial_Top5\Top5")
TAGS_DIR = Path(r"F:\Tutorial_Top5\Education")
OUTPUT_DIR = BASE_DIR / "Analysis_Output"
QWEN_OCR_DIR = Path(r"F:\Tutorial_Top5\Qwen OCR")
ENV_PATH = QWEN_OCR_DIR / ".env"
DB_PATH = BASE_DIR / "articles.db"  # 数据库路径

if not TAGS_DIR.exists():
    TAGS_DIR.mkdir(parents=True, exist_ok=True)

# ================= 2. 数据库初始化 =================
def init_db():
    """初始化数据库，创建两张关联表（如果不存在的话）"""
    conn = sqlite3.connect(DB_PATH, timeout=60)
    cursor = conn.cursor()
    
    # 💡【核心修改 1】：为 article_tags 表新增得分(score)和理由(reason)字段
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS article_tags (
            Paperid TEXT,
            tag_category TEXT,
            tag1 TEXT,
            score1 INTEGER,  
            reason1 TEXT,    -- 新增：Tag 1 的判断理由
            tag2 TEXT,
            score2 INTEGER,  
            reason2 TEXT,    -- 新增：Tag 2 的判断理由
            tag3 TEXT,
            score3 INTEGER,  
            reason3 TEXT,    -- 新增：Tag 3 的判断理由
            PRIMARY KEY (Paperid, tag_category)
        )
    ''')
    
    # 2. 为 Task 3 预创建相似度表
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS article_similarities (
            Paperid TEXT PRIMARY KEY,
            global_similar_id_1 TEXT,
            global_similar_id_2 TEXT,
            global_similar_id_3 TEXT,
            global_similar_id_4 TEXT,
            global_similar_id_5 TEXT
        )
    ''')
    
    conn.commit()
    conn.close()

# ================= 3. API Key 加载 =================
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
    """获取下一把 API Key，用于为新文章锁定钥匙"""
    with POOL_LOCK:
        return next(API_KEY_POOL)

# ================= 4. 核心 打标 Logic =================
TAG_SYSTEM_PROMPT_BASE = """你是一名顶尖的计量经济学研究者，专注于经济学期刊论文的评审与方法论分析。你擅长透过细致的分析，识别出论文中的核心“计量模型（包括识别策略）”以及基准回归的“估计方法”。

## Constraints & Rules
1. 严格基于原文：所有提取内容必须直接源自提供的文档。严禁编造、推测或引入外部知识。
2. 匹配定义：将研究中实际使用的方法与"候选方法（tag）"对应的定义进行严格比对。只有当明确使用时才列入。
3. 重要性排序（相关度得分 Score）：
    - 第一梯队（核心识别策略，如DID, IV等）：得分40-100。
    - 第二梯队（核心估计器/数据结构处理，如Fixed Effects等）：得分30-95。
    - 第三梯队（关键推断调整，如Cluster-Robust等）：得分20-90。
    - 第四梯队（基础模型形式，如OLS等）：得分10-85。
    - 第五梯队（诊断与检验，如Hausman Test等）：得分5-80。

## Output Structure
你必须返回一个严格的 JSON 对象，包含一个名为 "results" 的数组。格式如下：
{
  "results": [
    {"tagid": "tagid_value", "tag": "tag_value", "yn": "Yes或No", "score": 85, "reason": "1句话判断原因"}
  ]
}
注意：如果 yn 为 No，则 score 必须输出为 0，reason 输出为 "NA"。
"""

def tag_one_batch(paper_id, system_prompt_with_paper, tags_batch_df, api_key):
    client = OpenAI(
        api_key=api_key,
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1"
    )
    
    tags_md = tags_batch_df[['tagid', 'tag', 'description']].to_markdown(index=False)
    user_prompt = f"【本批次待评估的候选方法 (Tags)】：\n{tags_md}\n\n请严格基于 System 中的论文内容，返回 JSON 评估结果。"
    
    start_time = time.time()
    for attempt in range(3):
        try:
            response = client.chat.completions.create(
                model="qwen-plus",
                messages=[
                    {"role": "system", "content": system_prompt_with_paper}, 
                    {"role": "user", "content": user_prompt}                 
                ],
                response_format={"type": "json_object"},
                extra_headers={"x-dashscope-session-cache": "enable"}, 
                temperature=0.1
            )
            content = response.choices[0].message.content
            
            elapsed = time.time() - start_time
            
            # 安全提取 Token，防止 SDK 版本报错
            usage_dict = response.usage.model_dump() if hasattr(response.usage, "model_dump") else vars(response.usage)
            prompt_tokens = usage_dict.get('prompt_tokens', 0)
            completion_tokens = usage_dict.get('completion_tokens', 0)
            
            cached_tokens = 0
            if 'prompt_tokens_details' in usage_dict and usage_dict['prompt_tokens_details']:
                cached_tokens = usage_dict['prompt_tokens_details'].get('cached_tokens', 0)
            
            tqdm.write(f"🛰️ [Paper {paper_id}] 批次 ({len(tags_batch_df)}个标签) API耗时: {elapsed:.1f}s | "
                       f"输入: {prompt_tokens} (🚀 命中缓存: {cached_tokens}) | 输出: {completion_tokens}")
            
            if "```json" in content:
                content = content.split("```json")[1].split("```")[0]
            elif "```" in content:
                content = content.split("```")[1].split("```")[0]
                
            return json.loads(content.strip())
        except Exception as e:
            time.sleep(2)
            if attempt == 2:
                tqdm.write(f"❌ [Paper {paper_id}] 批次请求失败: {e}")
                return {"results": []}

def process_tag_file(paper_id, paper_text, tag_name, df_tags, paper_api_key):
    output_path = OUTPUT_DIR / str(paper_id) / f"{paper_id}_{tag_name}.json"
    if output_path.exists():
        return

    system_prompt_with_paper = TAG_SYSTEM_PROMPT_BASE + f"\n\n======================\n【论文摘要及核心内容】（提取自原论文）：\n{paper_text}"

    final_results = []
    
    # 💡【黄金甜点区】：50个标签为一批，既省钱又防大模型输出幻觉/偷懒
    batch_size = 100
    num_batches = math.ceil(len(df_tags) / batch_size)
    
    for i in range(num_batches):
        batch_df = df_tags.iloc[i*batch_size : (i+1)*batch_size]
        res = tag_one_batch(paper_id, system_prompt_with_paper, batch_df, paper_api_key)
        if "results" in res:
            final_results.extend(res["results"])
            
    # 筛选与排序
    yes_tags = [r for r in final_results if str(r.get('yn')).strip().lower() in ['yes', 'y']]
    for t in yes_tags:
        try:
            t['score'] = int(t.get('score', 0))
        except:
            t['score'] = 0
    yes_tags.sort(key=lambda x: x.get('score', 0), reverse=True)
    
    # 💡【核心修改 2】：在本地 JSON 文件中同时保存标签名、得分和理由
    final_output = {"id": str(paper_id), "category": tag_name}
    for i in range(1, 4):
        idx = i - 1
        if idx < len(yes_tags):
            final_output[f"tag{i}"] = yes_tags[idx].get('tag', 'null')
            final_output[f"score{i}"] = yes_tags[idx].get('score', 0)
            final_output[f"reason{i}"] = yes_tags[idx].get('reason', 'NA') # 写入判断理由
        else:
            final_output[f"tag{i}"] = "null"
            final_output[f"score{i}"] = 0
            final_output[f"reason{i}"] = "NA" # 空白占位
            
    # 保存 JSON
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(final_output, f, ensure_ascii=False, indent=4)
        
    # 💡【核心修改 3】：同步将 reason 更新到 SQLite 中 (11个参数)
    try:
        conn = sqlite3.connect(DB_PATH, timeout=60)
        cursor = conn.cursor()
        cursor.execute('''
            INSERT OR REPLACE INTO article_tags (
                Paperid, tag_category, 
                tag1, score1, reason1, 
                tag2, score2, reason2, 
                tag3, score3, reason3
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ''', (
            str(paper_id),
            tag_name,
            final_output.get("tag1", "null"),
            final_output.get("score1", 0),
            final_output.get("reason1", "NA"),
            final_output.get("tag2", "null"),
            final_output.get("score2", 0),
            final_output.get("reason2", "NA"),
            final_output.get("tag3", "null"),
            final_output.get("score3", 0),
            final_output.get("reason3", "NA")
        ))
        conn.commit()
    except Exception as e:
        print(f"⚠️ [Paper {paper_id}] 数据库更新失败 ({tag_name}): {e}")
    finally:
        if 'conn' in locals():
            conn.close()

# ================= 5. 主程序流程 =================
def process_single_paper(paper_dir, tag_libs):
    paper_id = paper_dir.name
    summary_file = paper_dir / f"{paper_id}_0.md"
    
    if not summary_file.exists():
        return
        
    with open(summary_file, "r", encoding="utf-8") as f:
        paper_text = f.read()

    # 💡【核心优化】：单篇论文锁定唯一一把 API Key，死死咬住防止缓存踩踏
    paper_api_key = get_next_key()

    for tag_name, df_tags in tag_libs:
        process_tag_file(paper_id, paper_text, tag_name, df_tags, paper_api_key)

def main():
    print("🎯 开始执行【任务 2】：多维标签自动化评估流水线 (完全体: 得分+理由 落库版)...")
    
    init_db()
    
    paper_dirs = [d for d in OUTPUT_DIR.iterdir() if d.is_dir()]
    if not paper_dirs:
        print("📭 未发现待打标的文件夹 (Analysis_Output 为空)。")
        return
        
    tag_libs = []
    tag_files = list(TAGS_DIR.glob("tag_*.xlsx")) + list(TAGS_DIR.glob("tag_*.csv"))
    for tf in tag_files:
        try:
            df = pd.read_excel(tf) if tf.suffix.lower() == ".xlsx" else pd.read_csv(tf)
            tag_libs.append((tf.stem, df))
            print(f"📦 已预加载标签库: {tf.name} ({len(df)} 条标签)")
        except Exception as e:
            print(f"⚠️ 预加载标签库失败 {tf.name}: {e}")

    # 💡 保守安全并发（建议根据你有多少把 API Key，设置等于或小于 Key 的数量）
    MAX_WORKERS = 9
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = [executor.submit(process_single_paper, d, tag_libs) for d in paper_dirs]
        for _ in tqdm(as_completed(futures), total=len(futures), desc="批量打标中"):
            pass
            
    print("\n✅ 打标任务完成！结果、得分与判断理由均已保存至本地 JSON 并同步入库。")

if __name__ == "__main__":
    main()