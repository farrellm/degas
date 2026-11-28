"""Model family registry."""

from degas.families.base import FamilyDescriptor
from degas.families.bluepixel import BluePixel
from degas.families.fibo2 import Fibo2
from degas.families.flux1 import Flux1
from degas.families.flux3 import Flux3
from degas.families.klein import Klein
from degas.families.krea2 import Krea2
from degas.families.ltx2 import Ltx2
from degas.families.minimax import MiniMax
from degas.families.moss import Moss
from degas.families.pan2 import Pan2
from degas.families.qwen21 import Qwen21
from degas.families.sdxl import Sdxl
from degas.families.wan22 import Wan22

FAMILIES: dict[str, FamilyDescriptor] = {
    f.id: f
    for f in (
        Sdxl(),
        Flux1(),
        Qwen21(),
        Klein(),
        Flux3(),
        Krea2(),
        Moss(),
        Fibo2(),
        BluePixel(),
        MiniMax(),
        Wan22(),
        Ltx2(),
        Pan2(),
    )
}
