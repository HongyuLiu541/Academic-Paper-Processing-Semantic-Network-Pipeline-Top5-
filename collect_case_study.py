import os
import shutil
import sqlite3
import json
import numpy as np
from pathlib import Path

# 配置
BASE_DIR = Path(r"f:\Tutorial_Top5\Top5")
TARGET_ROOT = BASE_DIR / "Pipeline_Full_Implementation_Case"
IDS = ["3079", "106633"]
DB_PATH = BASE_DIR / "articles.db"

def collect():
    print("🚀 Starting collection...")
    if TARGET_ROOT.exists():
        shutil.rmtree(TARGET_ROOT)
    TARGET_ROOT.mkdir(parents=True)

    if not DB_PATH.exists():
        print(f"❌ Database not found at {DB_PATH}")
        return

    conn = sqlite3.connect(DB_PATH)
    
    for pid in IDS:
        print(f"📂 Processing Paper {pid}...")
        pid_dir = TARGET_ROOT / f"Paper_{pid}"
        pid_dir.mkdir()
        
        # 1. 拷贝原文 PDF
        pdf_src = BASE_DIR / "ScihubTop5" / f"{pid}.pdf"
        if pdf_src.exists():
            shutil.copy(pdf_src, pid_dir / f"{pid}_original.pdf")
            print(f"   - PDF copied")
        else:
            print(f"   - ⚠️ PDF not found: {pdf_src}")
            
        # 2. 拷贝所有 MD 分片和 JSON 标签/相似度数据
        analysis_src = BASE_DIR / "Analysis_Output" / pid
        if analysis_src.exists():
            count = 0
            for f in analysis_src.glob("*"):
                if f.suffix in ['.md', '.json']:
                    shutil.copy(f, pid_dir / f.name)
                    count += 1
            print(f"   - {count} md/json files copied")
        else:
            print(f"   - ⚠️ Analysis folder not found: {analysis_src}")
        
        # 3. 导出数据库中的 Embeddings (11个维度)
        cursor = conn.cursor()
        try:
            cursor.execute("SELECT * FROM article_embeddings WHERE Paperid = ?", (pid,))
            emb_row = cursor.fetchone()
            if emb_row:
                embs_dict = {}
                for i in range(1, 12):
                    blob = emb_row[i]
                    if blob:
                        # Convert blob back to list
                        vec = np.frombuffer(blob, dtype=np.float32).tolist()
                        embs_dict[f"dim_{i}"] = vec
                with open(pid_dir / f"{pid}_vector_embeddings.json", "w", encoding="utf-8") as f:
                    json.dump(embs_dict, f, indent=2)
                print(f"   - Embeddings exported to JSON")
            else:
                print(f"   - ⚠️ No embeddings found in DB for {pid}")
        except Exception as e:
             print(f"   - ❌ Error exporting embeddings: {e}")

    conn.close()
    print(f"\n✅ All assets successfully aggregated to: {TARGET_ROOT}")

if __name__ == "__main__":
    collect()
