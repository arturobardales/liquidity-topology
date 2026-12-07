"""DuckDB connection with the memory, thread and spill settings the scripts share.

Inputs:  an optional spill folder, memory limit such as "40GB" and thread count
Outputs: connect, a DuckDB connection (a setting left as None keeps the engine default)
Usage:   from common import duck, then duck.connect(temp_dir, "40GB", 8)
"""
import duckdb


def connect(temp_dir=None, memory_limit=None, threads=None, preserve_insertion_order=False):
    """Return a DuckDB connection with the given settings.

    Insertion order is not kept unless asked, which lets the engine run faster.
    The progress bar is always off.
    """
    con = duckdb.connect()

    # Resource limits, only when given.
    if memory_limit is not None:
        con.execute(f"SET memory_limit = '{memory_limit}'")
    if threads is not None:
        con.execute(f"SET threads = {threads}")
    if temp_dir is not None:
        con.execute(f"SET temp_directory = '{temp_dir}'")

    # Engine behaviour: row order is dropped for speed unless asked, and no progress bar.
    order = "true" if preserve_insertion_order else "false"
    con.execute(f"SET preserve_insertion_order = {order}")
    con.execute("SET enable_progress_bar = false")

    return con
