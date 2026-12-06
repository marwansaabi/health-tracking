"""The synthetic demo: generate the fictional person into demo/ and build its database."""

import os
import shutil
from typing import Callable

from health_tracking import paths, pipeline, synthetic

SEED = 7


def use() -> None:
    """Point every later path lookup at demo/."""
    os.environ["HEALTH_DATA_DIR"] = str(paths.DEMO_DIR)


def build(seed: int = SEED, log: Callable[[str], None] = print) -> dict[str, int]:
    use()
    if paths.DEMO_DIR.exists():
        shutil.rmtree(paths.DEMO_DIR)  # generated output only, fully rebuilt from the seed
    synthetic.generate(paths.DEMO_DIR, seed=seed)
    return pipeline.update(force=True, log=log)


def ensure(seed: int = SEED) -> None:
    """Use the demo data, building it first if it does not exist yet."""
    use()
    if not paths.db_path().exists():
        build(seed, log=lambda _: None)
