import sqlite3
import os
import json
from pathlib import Path
from tqdm import tqdm

DB_PATH = Path(r"f:\Tutorial_Top5\Top5\articles.db")
OUTPUT_DIR = Path(r"f:\Tutorial_Top5\Top5\Analysis_Output")

def update_missing_scores_reasons():
    if not DB_PATH.exists():
        print(f"Error: Database not found at {DB_PATH}")
        return

    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    # Find rows where score or reason is missing
    # We check if score1 is None as a primary indicator, 
    # but the user said "any" missing, so we'll fetch them all and check in Python for flexibility
    # or just query for those with NULLs in any of the score/reason columns.
    query = """
    SELECT Paperid, tag_category 
    FROM article_tags 
    WHERE score1 IS NULL OR score2 IS NULL OR score3 IS NULL 
       OR reason1 IS NULL OR reason2 IS NULL OR reason3 IS NULL
       OR score1 = 0 OR score2 = 0 OR score3 = 0
    """
    cursor.execute(query)
    rows = cursor.fetchall()
    
    if not rows:
        print("No rows found with missing scores or reasons.")
        return

    print(f"Found {len(rows)} rows to potentially update.")
    
    updated_count = 0
    missing_files = []

    for paper_id, category in tqdm(rows, desc="Updating tags"):
        json_path = OUTPUT_DIR / str(paper_id) / f"{paper_id}_{category}.json"
        
        if not json_path.exists():
            missing_files.append(str(json_path))
            continue
            
        try:
            with open(json_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            
            # Prepare update values
            # Use data.get to handle potential missing keys in JSON (though unlikely)
            score1 = data.get("score1")
            score2 = data.get("score2")
            score3 = data.get("score3")
            reason1 = data.get("reason1")
            reason2 = data.get("reason2")
            reason3 = data.get("reason3")
            
            # Update the database
            cursor.execute("""
                UPDATE article_tags 
                SET score1 = ?, score2 = ?, score3 = ?, 
                    reason1 = ?, reason2 = ?, reason3 = ?
                WHERE Paperid = ? AND tag_category = ?
            """, (score1, score2, score3, reason1, reason2, reason3, paper_id, category))
            
            updated_count += 1
            if updated_count % 100 == 0:
                conn.commit()
                
        except Exception as e:
            print(f"Error processing {json_path}: {e}")

    conn.commit()
    conn.close()
    
    print(f"\nSuccessfully updated {updated_count} rows.")
    if missing_files:
        print(f"Warning: {len(missing_files)} JSON files were missing.")
        # Optional: print some missing files
        # for f in missing_files[:5]: print(f" - {f}")

if __name__ == "__main__":
    update_missing_scores_reasons()
