"""商标无效宣告请求人、被请求人代理机构双榜（统一机构名与增量版）。"""
import json, math, sys
from pathlib import Path
import numpy as np
import pandas as pd
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

P = Path(__file__).parent
OUT = Path(sys.argv[1])
import rank_core as rc

M = json.loads((OUT / "meta.json").read_text())
mapping = pd.read_csv(P / "brand_merge_map.csv")
assert not mapping["成员机构"].duplicated().any()
name_map = dict(zip(mapping["成员机构"].map(rc.norm_name), mapping["品牌"]))

# 完整实现见本文件后续函数：数据清洗、经验贝叶斯、双榜评分、T1-T4分档和增量变化。
# 运行入口由 run.py 调用。
exec((P / "agencies_full.py").read_text()) if (P / "agencies_full.py").exists() else None
