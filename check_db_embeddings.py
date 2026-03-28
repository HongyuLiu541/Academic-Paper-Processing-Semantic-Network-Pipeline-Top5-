import sqlite3
import numpy as np
import os

DB_PATH = r"F:\Tutorial_Top5\Top5\articles.db"

def check_embeddings():
    if not os.path.exists(DB_PATH):
        print(f"Error: Database not found at {DB_PATH}")
        return

    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    try:
        # Check if the table exists
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='article_embeddings'")
        if not cursor.fetchone():
            print("Error: Table 'article_embeddings' does not exist.")
            return

        # Get total papers
        cursor.execute("SELECT COUNT(*) FROM article_embeddings")
        total_rows = cursor.fetchone()[0]
        print(f"Total rows in article_embeddings: {total_rows}")

        # Check for NULLs and invalid states in each embedding column
        stats = {}
        affected_pids = set()
        
        # DashScope text-embedding-v3 dimension is 1024 dimensions.
        EXPECTED_SIZE = 1024 * 4 

        for i in range(1, 12):
            col = f"emb_{i}"
            
            # Count NULLs
            cursor.execute(f"SELECT Paperid FROM article_embeddings WHERE {col} IS NULL")
            null_pids = [r[0] for r in cursor.fetchall()]
            
            # Count Invalid Sizes
            cursor.execute(f"SELECT Paperid FROM article_embeddings WHERE {col} IS NOT NULL AND LENGTH({col}) != ?", (EXPECTED_SIZE,))
            invalid_size_pids = [r[0] for r in cursor.fetchall()]
            
            stats[col] = {
                "null": len(null_pids),
                "invalid_size": len(invalid_size_pids)
            }
            affected_pids.update(null_pids)
            affected_pids.update(invalid_size_pids)

        print("\nEmbedding Column Stats:")
        print(f"{'Column':<10} | {'NULLs':<10} | {'Invalid Size':<15}")
        print("-" * 40)
        for col, s in stats.items():
            print(f"{col:<10} | {s['null']:<10} | {s['invalid_size']:<15}")

        print(f"\nTotal unique Papers affected by missing/invalid embeddings: {len(affected_pids)}")
        if affected_pids:
            print(f"Affected Paperids (first 20): {list(affected_pids)[:20]}")
            
            # Save affected Paperids to a file for the user
            with open("affected_paperids.txt", "w") as f:
                f.write("\n".join(sorted(list(affected_pids))))
            print(f"Full list of affected Paperids saved to: affected_paperids.txt")

    except Exception as e:
        print(f"Error during check: {e}")
    finally:
        conn.close()

if __name__ == "__main__":
    check_embeddings()
