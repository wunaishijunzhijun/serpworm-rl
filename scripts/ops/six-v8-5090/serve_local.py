from pathlib import Path
import sys
from tensorboard import program

dashboard = program.TensorBoard()
dashboard.configure(
    logdir=str(Path(sys.argv[1]).resolve()),
    host="127.0.0.1",
    bind_all=False,
    port=16006,
    reload_interval=10.0,
    load_fast="false",
)
dashboard.main()
