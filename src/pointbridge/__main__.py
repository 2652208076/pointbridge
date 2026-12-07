import sys

from . import budget

# 线程上限必须早于 numpy / OpenCV / COLMAP 的导入落下，所以先浅扫 argv。
_early = budget.scan_argv(sys.argv[1:])
budget.apply_early(**_early)

from .cli import main  # noqa: E402  (import 顺序是刻意的)

if __name__ == "__main__":
    raise SystemExit(main())
