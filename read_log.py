# read_log.py
# 使い方: python read_log.py [タイプウェルのログがあるフォルダ]
import os
import sys

LOG_DIR = sys.argv[1] if len(sys.argv) > 1 else "."

for fname in ["DtldKHJY.log", "Past.Log", "PoorKHJY.log", "BptnKHJY.log"]:
    path = os.path.join(LOG_DIR, fname)
    try:
        with open(path, encoding="cp932", errors="ignore") as f:
            content = f.read()
        print(f"\n=== {fname} ===")
        print(content[:300])
    except Exception as e:
        print(f"{fname}: {e}")