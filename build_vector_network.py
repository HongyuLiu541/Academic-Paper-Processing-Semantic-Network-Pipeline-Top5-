import sqlite3
import os
import json
import numpy as np
import time
import itertools
import threading
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from openai import OpenAI
from tqdm import tqdm

# ================= 1. 配置路径与环境 =================
BASE_DIR = Path(r"F:\Tutorial_Top5\Top5")
OUTPUT_DIR = BASE_DIR / "Analysis_Output"
QWEN_OCR_DIR = Path(r"F:\Tutorial_Top5\Qwen OCR")
ENV_PATH = QWEN_OCR_DIR / ".env"
DB_PATH = BASE_DIR / "articles.db"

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

# ================= 2. 数据库初始化 =================
def init_db():
    conn = sqlite3.connect(DB_PATH, timeout=60)
    cursor = conn.cursor()
    # 存储原始向量的宽表 (11 个列)
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS article_embeddings (
            Paperid TEXT PRIMARY KEY,
            emb_1 BLOB, emb_2 BLOB, emb_3 BLOB, emb_4 BLOB, emb_5 BLOB, 
            emb_6 BLOB, emb_7 BLOB, emb_8 BLOB, emb_9 BLOB, emb_10 BLOB, emb_11 BLOB
        )
    ''')
    # 全局相似度推荐表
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
    # 【新增】：局部相似度推荐表
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS article_local_similarities (
            Paperid TEXT,
            part_number INTEGER,
            similar_id_1 TEXT,
            similar_id_2 TEXT,
            similar_id_3 TEXT,
            similar_id_4 TEXT,
            similar_id_5 TEXT,
            PRIMARY KEY (Paperid, part_number)
        )
    ''')
    conn.commit()
    conn.close()

# ================= 3. API Key 加载与池管理 =================
def get_next_key():
    with POOL_LOCK:
        return next(API_KEY_POOL)

# ================= 3. Embedding 核心逻辑 =================
def get_embedding(text, api_key):
    client = OpenAI(
        api_key=api_key,
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1"
    )
    for attempt in range(3):
        try:
            response = client.embeddings.create(
                model="text-embedding-v3", 
                input=text,
                encoding_format="float"
            )
            return response.data[0].embedding
        except Exception as e:
            time.sleep(2)
            if attempt == 2:
                print(f"❌ Embedding 彻底失败: {e}")
                return None

# ================= 4. 处理流程 =================
def main():
    print("🌐 开始执行【任务 3】：向量化与相似度网络构建 (矩阵加速版)...")
    init_db()
    paper_dirs = [d for d in OUTPUT_DIR.iterdir() if d.is_dir()]
    if not paper_dirs:
        print("⚠️ 未发现已处理文章。")
        return

    # 【断点续传】：预加载已有的向量库
    print("📂 正在拉取数据库中已存在的向量缓存...")
    existing_embeddings = {}
    try:
        conn = sqlite3.connect(DB_PATH, timeout=60)
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM article_embeddings")
        for row in cursor.fetchall():
            pid = row[0]
            existing_embeddings[pid] = row[1:] 
    except Exception as e:
        print(f"⚠️ 读取本地数据库缓存失败: {e}")
    finally:
        if 'conn' in locals(): conn.close()

    embeddings_store = {n: {} for n in range(1, 12)}
    print(f"📡 正在并行获取 {len(paper_dirs)} 篇文章共 11 个维度的 Embedding...")
    
    def embed_paper_task(paper_dir):
        paper_id = paper_dir.name
        for n in range(1, 12):
            md_file = paper_dir / f"{paper_id}_{n}.md"
            if md_file.exists():
                with open(md_file, "r", encoding="utf-8") as f:
                    content = f.read().strip()
                if content and content != "NA":
                    db_cache = None
                    if paper_id in existing_embeddings:
                        blob_data = existing_embeddings[paper_id][n-1]
                        if blob_data is not None:
                            db_cache = np.frombuffer(blob_data, dtype=np.float32).tolist()
                    
                    if db_cache:
                        embeddings_store[n][paper_id] = db_cache
                    else:
                        emb = get_embedding(content, get_next_key())
                        if emb:
                            embeddings_store[n][paper_id] = emb
                            try:
                                conn = sqlite3.connect(DB_PATH, timeout=60)
                                cursor = conn.cursor()
                                vector_blob = np.array(emb, dtype=np.float32).tobytes()
                                cursor.execute("INSERT OR IGNORE INTO article_embeddings (Paperid) VALUES (?)", (paper_id,))
                                cursor.execute(f"UPDATE article_embeddings SET emb_{n} = ? WHERE Paperid = ?", (vector_blob, paper_id))
                                conn.commit()
                            except Exception as e:
                                print(f"⚠️ [Paper {paper_id}] 向量持久化失败: {e}")
                            finally:
                                if 'conn' in locals(): conn.close()

    with ThreadPoolExecutor(max_workers=10) as executor:
        list(tqdm(executor.map(embed_paper_task, paper_dirs), total=len(paper_dirs), desc="Embedding 进度"))

    # ================= 5. 相似度计算与推荐 (矩阵加速版) =================
    paper_ids = sorted([d.name for d in paper_dirs])
    num_papers = len(paper_ids)
    if num_papers == 0:
        return
        
    global_sim_matrix = np.zeros((num_papers, num_papers), dtype=np.float32)
    local_results = {n: {} for n in range(1, 12)}
    
    print(f"📊 正在通过矩阵运算加速计算 11 个维度的相似度...")
    
    for n in range(1, 12):
        vectors = []
        valid_indices = []
        for i, pid in enumerate(paper_ids):
            if pid in embeddings_store[n]:
                vectors.append(embeddings_store[n][pid])
                valid_indices.append(i)
        
        if not vectors: continue
            
        V = np.array(vectors, dtype=np.float32)
        norms = np.linalg.norm(V, axis=1, keepdims=True)
        norms[norms == 0] = 1e-9
        V_norm = V / norms
        S_part = np.dot(V_norm, V_norm.T)
        
        for i_idx, i_orig in enumerate(valid_indices):
            global_sim_matrix[i_orig, valid_indices] += S_part[i_idx]
            row = S_part[i_idx]
            top_k_indices = np.argsort(row)[::-1]
            self_pid = paper_ids[i_orig]
            tops = []
            for idx_in_part in top_k_indices:
                other_pid = paper_ids[valid_indices[idx_in_part]]
                if other_pid != self_pid:
                    tops.append(other_pid)
                if len(tops) >= 5: break
            while len(tops) < 5: tops.append("null")
            local_results[n][self_pid] = tops

    print(f"💾 正在同步落库并生成各文件夹下的 similarity.json...")
    global_sim_matrix /= 11.0
    
    conn = sqlite3.connect(DB_PATH, timeout=60)
    cursor = conn.cursor()

    for i, current_id in enumerate(tqdm(paper_ids, desc="落库进度")):
        row_scores = global_sim_matrix[i]
        top_k_indices = np.argsort(row_scores)[::-1]
        
        global_tops = []
        for idx in top_k_indices:
            other_pid = paper_ids[idx]
            if other_pid != current_id:
                global_tops.append(other_pid)
            if len(global_tops) >= 5: break
        while len(global_tops) < 5: global_tops.append("null")
        
        local_recs = {}
        for n in range(1, 12):
            tops = local_results[n].get(current_id, ["null"]*5)
            local_recs[f"part_{n}"] = {
                "id": current_id, "number": str(n),
                **{f"similar_id{j+1}": tops[j] for j in range(5)}
            }
            cursor.execute('''
                INSERT OR REPLACE INTO article_local_similarities 
                (Paperid, part_number, similar_id_1, similar_id_2, similar_id_3, similar_id_4, similar_id_5)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            ''', (current_id, n, *tops))

        output_data = {
            "global_recommendation": {
                "id": current_id,
                **{f"similar_id{j+1}": global_tops[j] for j in range(5)}
            },
            "local_recommendations": local_recs
        }

        out_path = OUTPUT_DIR / current_id / f"{current_id}_similarity.json"
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(output_data, f, ensure_ascii=False, indent=2)

        cursor.execute('''
            INSERT OR REPLACE INTO article_similarities 
            (Paperid, global_similar_id_1, global_similar_id_2, global_similar_id_3, global_similar_id_4, global_similar_id_5)
            VALUES (?, ?, ?, ?, ?, ?)
        ''', (current_id, *global_tops))

    conn.commit()
    conn.close()
    print("\n✅ 相似度计算与全量落库完成！")

if __name__ == "__main__":
    main()