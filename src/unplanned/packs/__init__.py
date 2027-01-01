"""Training packages: load one, check it, and train on it with its own reward definition.

    pack = unplanned.packs.load("P-1234567890")          # the folder of a preview or a delivery
    env = unplanned.packs.make_single(pack)              # one copy, Gymnasium's five values
    vec = unplanned.packs.make(pack, copies=32)          # many copies

``pack.datasheet`` describes the task, and ``pack.reward`` has every term with what it measures.
"""

from .env import DETERMINISM, PackEnv, PackVectorEnv, Price, make, make_single
from .package import CheckPlan, Package, PackageError, load
from .record import Producer, Recorder
from .reward import Limits, Meter, RewardSpec, Signals, Term

__all__ = ["DETERMINISM", "CheckPlan", "Limits", "Meter", "PackEnv", "PackVectorEnv", "Package", "PackageError", "Price", "Producer",
           "Recorder", "RewardSpec", "Signals", "Term", "load", "make", "make_single"]
