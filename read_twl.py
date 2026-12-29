import sys

# 使い方: python read_twl.py [タイプウェルの .twl ファイル]
TWL_PATH = sys.argv[1] if len(sys.argv) > 1 else "ComJR.twl"

with open(TWL_PATH, "rb") as f:
    raw = f.read()

# ASCII部分だけ表示
content = raw.decode("ascii", errors="replace")
print(content[:2000])