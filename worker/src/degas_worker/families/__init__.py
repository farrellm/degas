"""Family runners, keyed by family id."""

from collections.abc import Callable

from degas_worker.families.base import FamilyRunner


def _sdxl() -> FamilyRunner:
    from degas_worker.families.sdxl import SdxlRunner  # noqa: PLC0415 - imports diffusers lazily

    return SdxlRunner()


def _flux1() -> FamilyRunner:
    from degas_worker.families.flux1 import Flux1Runner  # noqa: PLC0415 - imports diffusers lazily

    return Flux1Runner()


def _klein() -> FamilyRunner:
    from degas_worker.families.klein import KleinRunner  # noqa: PLC0415 - imports diffusers lazily

    return KleinRunner()


def _flux3() -> FamilyRunner:
    from degas_worker.families.flux3 import Flux3Runner  # noqa: PLC0415 - imports diffusers lazily

    return Flux3Runner()


def _fibo2() -> FamilyRunner:
    from degas_worker.families.fibo2 import Fibo2Runner  # noqa: PLC0415 - imports diffusers lazily

    return Fibo2Runner()


def _bluepixel() -> FamilyRunner:
    from degas_worker.families.bluepixel import BluePixelRunner  # noqa: PLC0415 - diffusers, lazily

    return BluePixelRunner()


def _minimax() -> FamilyRunner:
    from degas_worker.families.minimax import MiniMaxRunner  # noqa: PLC0415 - diffusers, lazily

    return MiniMaxRunner()


def _krea2() -> FamilyRunner:
    from degas_worker.families.krea2 import Krea2Runner  # noqa: PLC0415 - imports diffusers lazily

    return Krea2Runner()


def _moss() -> FamilyRunner:
    from degas_worker.families.moss import MossRunner  # noqa: PLC0415 - imports diffusers lazily

    return MossRunner()


def _ltx2() -> FamilyRunner:
    from degas_worker.families.ltx2 import Ltx2Runner  # noqa: PLC0415 - imports diffusers lazily

    return Ltx2Runner()


def _pan2() -> FamilyRunner:
    from degas_worker.families.pan2 import Pan2Runner  # noqa: PLC0415 - imports diffusers lazily

    return Pan2Runner()


def _qwen21() -> FamilyRunner:
    from degas_worker.families.qwen21 import Qwen21Runner  # noqa: PLC0415 - diffusers, lazily

    return Qwen21Runner()


def _wan22() -> FamilyRunner:
    from degas_worker.families.wan22 import Wan22Runner  # noqa: PLC0415 - imports diffusers lazily

    return Wan22Runner()


RUNNERS: dict[str, Callable[[], FamilyRunner]] = {
    "sdxl": _sdxl,
    "flux1": _flux1,
    "klein": _klein,
    "flux3": _flux3,
    "krea2": _krea2,
    "moss": _moss,
    "fibo2": _fibo2,
    "bluepixel": _bluepixel,
    "minimax": _minimax,
    "qwen21": _qwen21,
    "wan22": _wan22,
    "ltx2": _ltx2,
    "pan2": _pan2,
}
