import os
import pathlib
import shutil
import sys
import time
from typing import List, Tuple

_SENTINEL = pathlib.Path.home() / ".config" / "kelp_coverage" / ".welcomed"

ESC          = '\x1b['
HIDE_CURSOR  = f'{ESC}?25l'
SHOW_CURSOR  = f'{ESC}?25h'
HOME         = f'{ESC}H'
CLEAR_SCREEN = f'{ESC}2J'
RESET        = f'{ESC}0m'
FADE_FRAMES  = 25

Color = Tuple[int, int, int]

BLACK:       Color = (  0,   0,   0)
MBARI_NAVY:  Color = (  0,  48, 102)
MBARI_WHITE: Color = (232, 242, 255)

LOGO: List[str] = [
'████████████████████████████████████████████████████████████████████████',
' █████████████████████████████████████████▓▒░▒▒████████████████████████',
'  █████████████████████████████████████▓▒░  ░░▓███████████████████████',
'   ██████████████████████████████████▒░  o ░░▒███████████████████████',
'    ███████████████████████████▓▒▒▓▒░    ░░▒▓▓██████████████████████',
'     ████████████████████████▓░ ░▓░    ░░░▓▓▒██████████████████████',
'      ██████████████████████▒░░▒▒░   ░░░▒█▒▒██████████████████████',
'       ████████████████████▓░░▓▒   ░░░▒▓▓▓▓████▓█████████████████',
'        ███████████████████░ ▓░   ░░▒▓▒░ ░░░░▒▒▒▒███████████████',
'         █████████████████▒ ▒▒    ░▓▒▒▒▒░░░ ░░▒▓███████████████',
'          ███████████████▓░░▓    ░▓███▓▓▓▓▓▓██████████████████',
'           ██████████████▒ ▓░  ░▒▓███████████████████████████',
'            █████████████░▒▒   ▓█████▓▒░░▒▓█████████████████',
'             ████████████░▓░  ▒████▓░  ░▒▒▒▓███████████████',
'              ███████████░▓   ▓██▓░   ▒██▒ ▓██████████████',
'                  ███████░▒  ▒██▒░  ░▓██▒  ▓██████████',
'                   ██████▓▒ ▒█▓░   ░▓██▒  ▒██████████',
'                    ██████▒░█▒░   ░██▓░  ▒██████████',
'                     █████▒▒░   ░▒██▒  ░▓██████████',
'                      ████▓░▒  ░▓█▓░  ░▓██████████',
'                       ████▓▓▓▓██▓░ ░▓███████████',
'                        ████████▓░ ░▓▓▒░░▓██████',
'                         ███████▒░▒█▓░░▓▓▓█████',
'                          ██████░▒█▒ ▒██░▓████',
'                           █████▒▓░ ▒██░░▓███',
'                            █████▓▒▓██░░▓███',
'                             ███████▓░░▓███',
'                              █████▓░░▓███',
'                               ███▓░▒████',
'                                ██▒▓████',
'                                 ██████',
'                                  ████',
'                                   ██',
]

TITLE: List[str] = [
'███╗   ███╗██████╗  █████╗ ██████╗ ██╗',
'████╗ ████║██╔══██╗██╔══██╗██╔══██╗██║',
'██╔████╔██║██████╔╝███████║██████╔╝██║',
'██║╚██╔╝██║██╔══██╗██╔══██║██╔══██╗██║',
'██║ ╚═╝ ██║██████╔╝██║  ██║██║  ██║██║',
'╚═╝     ╚═╝╚═════╝ ╚═╝  ╚═╝╚═╝  ╚═╝╚═╝',
]


def _mark_seen() -> None:
    assert _SENTINEL.name, "sentinel path must name a file"
    _SENTINEL.parent.mkdir(parents=True, exist_ok=True)
    _SENTINEL.touch()
    assert _SENTINEL.exists()


def rgb(r: int, g: int, b: int) -> str:
    assert all(0 <= v <= 255 for v in (r, g, b)), "color channels must be in [0, 255]"
    assert all(isinstance(v, int) for v in (r, g, b)), "color channels must be ints"
    return f'{ESC}38;2;{r};{g};{b}m'


def bg(r: int, g: int, b: int) -> str:
    assert all(0 <= v <= 255 for v in (r, g, b)), "color channels must be in [0, 255]"
    assert all(isinstance(v, int) for v in (r, g, b)), "color channels must be ints"
    return f'{ESC}48;2;{r};{g};{b}m'


def lerp_color(c1: Color, c2: Color, t: float) -> Color:
    assert 0.0 <= t <= 1.0, "t must be in [0, 1]"
    assert len(c1) == len(c2) == 3, "colors must be RGB triples"
    return (round(c1[0] + (c2[0] - c1[0]) * t),
            round(c1[1] + (c2[1] - c1[1]) * t),
            round(c1[2] + (c2[2] - c1[2]) * t))


def _logo_row(line: str, pad: str, navy: Color, white: Color) -> str:
    assert line, "logo line must be non-empty"
    assert pad.strip() == "", "pad must be whitespace"
    strip_start = len(line) - len(line.lstrip(' '))
    row = pad + line[:strip_start]
    for ch in line[strip_start:]:
        if ch == '█':
            row += rgb(*navy) + bg(*navy) + '█'
        elif ch in ('▓', '▒', '░'):
            row += rgb(*navy) + bg(*white) + ch
        else:
            row += bg(*white) + ' '
    return row + RESET + '\n'


def _build_frame(t: float, start_row: int, logo_pad: str, title_pad: str) -> str:
    assert 0.0 <= t <= 1.0, "t must be in [0, 1]"
    assert start_row >= 1, "start_row must be at least 1"
    navy = lerp_color(BLACK, MBARI_NAVY, t)
    white = lerp_color(BLACK, MBARI_WHITE, t)
    buf = HOME + ("\n" * start_row)
    buf += "".join(_logo_row(line, logo_pad, navy, white) for line in LOGO) + '\n'
    buf += "".join(f"{title_pad}{rgb(*navy)}{line}{RESET}\n" for line in TITLE)
    return buf


def _animate(start_row: int, logo_pad: str, title_pad: str) -> None:
    assert start_row >= 1, "start_row must be at least 1"
    assert FADE_FRAMES > 1
    for frame in range(FADE_FRAMES):
        sys.stdout.write(_build_frame(frame / (FADE_FRAMES - 1), start_row, logo_pad, title_pad))
        sys.stdout.flush()
        time.sleep(0.04)
    time.sleep(0.8)
    for frame in range(FADE_FRAMES):
        sys.stdout.write(_build_frame(1.0 - frame / (FADE_FRAMES - 1), start_row, logo_pad, title_pad))
        sys.stdout.flush()
        time.sleep(0.03)


def play(force: bool = False) -> None:
    assert LOGO and TITLE, "splash art must be non-empty"
    assert FADE_FRAMES > 1, "FADE_FRAMES must allow a fade"
    if not sys.stdout.isatty() or os.environ.get('NO_LAUNCH_SCREEN'):
        return
    if not force and _SENTINEL.exists():
        return
    size = shutil.get_terminal_size(fallback=(80, 24))
    total_height = len(LOGO) + 1 + len(TITLE)
    start_row = max(1, (size.lines - total_height) // 2)
    logo_pad = " " * max(0, (size.columns - max(len(line) for line in LOGO)) // 2)
    title_pad = " " * max(0, (size.columns - max(len(line) for line in TITLE)) // 2)
    try:
        sys.stdout.write(HIDE_CURSOR + CLEAR_SCREEN)
        _animate(start_row, logo_pad, title_pad)
        _mark_seen()
    finally:
        sys.stdout.write(CLEAR_SCREEN + HOME + SHOW_CURSOR + RESET)
        sys.stdout.flush()
