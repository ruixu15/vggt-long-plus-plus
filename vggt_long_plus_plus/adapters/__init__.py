from .da3 import DA3Adapter
from .loopmap import LoopMapAdapter
from .pi3 import Pi3Adapter
from .pi4 import Pi4Adapter

ADAPTERS = {
    "pi3": Pi3Adapter,
    "pi4": Pi4Adapter,
    "da3": DA3Adapter,
    "loopmap": LoopMapAdapter,
}
