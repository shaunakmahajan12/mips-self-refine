import sys
import os

# Add the project root to Python path
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

from mips_code_refine.mips_self_refine.data.datasets.unified_local_loader import load_all_local_datasets

d = load_all_local_datasets()
print(len(d.coding), len(d.math), len(d.boolq))
