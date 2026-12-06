import os
import platform
import shutil

from rich import box
from rich.console import Console
from rich.table import Table


def main():
    table = Table(title="내 컴퓨터 리포트", box=box.SIMPLE_HEAVY)
    table.add_column("항목", style="bold cyan")
    table.add_column("값")
    table.add_row("운영체제", f"{platform.system()} {platform.release()}")
    table.add_row("CPU 코어", f"{os.cpu_count()}개")
    table.add_row("파이썬", platform.python_version())
    free_gb = shutil.disk_usage("/").free / 1e9
    table.add_row("저장장치 남은 공간", f"{free_gb:.0f} GB")
    Console(width=60).print(table)


if __name__ == "__main__":
    main()
