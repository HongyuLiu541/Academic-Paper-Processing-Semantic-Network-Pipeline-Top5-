import os
from pathlib import Path

BASE_DIR = Path(r"F:\Tutorial_Top5\Top5")
OUTPUT_DIR = BASE_DIR / "Analysis_Output"
ID_FILE = BASE_DIR / "affected_paperids.txt"

if not ID_FILE.exists():
    print("ID file missing.")
    exit()

# 处理可能的 UTF-16 编码
try:
    with open(ID_FILE, "r", encoding="utf-16") as f:
        paper_ids = [line.strip() for line in f if line.strip()]
except Exception:
    with open(ID_FILE, "r", encoding="utf-8", errors="ignore") as f:
        paper_ids = [line.strip() for line in f if line.strip()]

print(f"Cleaning files for {len(paper_ids)} papers...")

count = 0
for pid in paper_ids:
    p_dir = OUTPUT_DIR / pid
    if p_dir.exists():
        # 删除该文章所有的打标结果 JSON
        for tag_file in p_dir.glob("*_tag_*.json"):
            try:
                tag_file.unlink()
                count += 1
            except Exception as e:
                print(f"Error deleting {tag_file}: {e}")

print(f"Done. Deleted {count} files.")
