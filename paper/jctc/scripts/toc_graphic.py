#!/usr/bin/env python3
# Copyright (c) anneal developers
"""Draw the table-of-contents graphic as the search step.

One hop draws a move, quenches the proposal, and applies the acceptance
rule. The depth of the quench updates the arm that played, and the next
move is drawn from those weights. The pictures are POV-Ray renders of
committed minima. LJ38 is the working cluster. One surface atom is drawn
out, in orange, and the quench sets that same atom into a new surface
site, still orange. LJ75 is the Marks decahedron the search is driving
toward. The files are:

    tests/fixtures/lj38_fcc.xyz     LJ38 truncated octahedron
    tests/fixtures/lj75_marks.xyz   LJ75 Marks decahedron

The page is 3.25 in by 1.75 in. The TIF is 300 dpi RGB. Lettering is sans
serif at 7 pt or more.

    python3 paper/jctc/scripts/toc_graphic.py
    python3 paper/jctc/scripts/toc_graphic.py figs/toc-graphic.pdf figs/toc-graphic.tif
"""

from __future__ import annotations

import io
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
WIDTH_IN = 3.25
HEIGHT_IN = 1.75
LETTER_PT = 7.0
NAME_PT = 11.0
FLOOR_PT = 6.0
RENDER_PX = 520
SKY = (32, 148, 214)
TEAL_BODY = (0, 158, 152)
ORANGE = (240, 126, 32)
GOLD = (214, 158, 42)
GOLD_LIGHT = (255, 214, 96)
INK = "#3A3A3A"
STROKE = 0.9
HEAD = 7.0

LJ38 = ROOT / "tests/fixtures/lj38_fcc.xyz"
LJ75 = ROOT / "tests/fixtures/lj75_marks.xyz"


def _rgb(color: tuple[int, int, int]) -> str:
    return "<{:.4f}, {:.4f}, {:.4f}>".format(*(channel / 255 for channel in color))


def _vec(point: np.ndarray) -> str:
    return "<{:.5f}, {:.5f}, {:.5f}>".format(*point)


def load_xyz(path: Path, count: int) -> np.ndarray:
    atoms = []
    for line in path.read_text().splitlines()[2:]:
        parts = line.split()
        if len(parts) < 4:
            continue
        atoms.append([float(parts[1]), float(parts[2]), float(parts[3])])
    coords = np.array(atoms, dtype=float)
    if len(coords) != count:
        raise SystemExit(f"toc_graphic: {path} has {len(coords)} atoms, not {count}")
    return coords


def _rot(axis: np.ndarray, theta: float) -> np.ndarray:
    vector = axis / np.linalg.norm(axis)
    x, y, z = vector
    cosine, sine = np.cos(theta), np.sin(theta)
    carry = 1.0 - cosine
    return np.array(
        [
            [cosine + x * x * carry, x * y * carry - z * sine, x * z * carry + y * sine],
            [y * x * carry + z * sine, cosine + y * y * carry, y * z * carry - x * sine],
            [z * x * carry - y * sine, z * y * carry + x * sine, cosine + z * z * carry],
        ]
    )


def _align(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    source = src / np.linalg.norm(src)
    target = dst / np.linalg.norm(dst)
    cross = np.cross(source, target)
    cosine = float(np.dot(source, target))
    if cosine > 1.0 - 1e-10:
        return np.eye(3)
    if cosine < -1.0 + 1e-10:
        helper = np.array([1.0, 0.0, 0.0]) if abs(source[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        helper = helper - source * float(np.dot(helper, source))
        return _rot(helper, np.pi)
    skew = np.array(
        [
            [0.0, -cross[2], cross[1]],
            [cross[2], 0.0, -cross[0]],
            [-cross[1], cross[0], 0.0],
        ]
    )
    return np.eye(3) + skew + skew @ skew * (1.0 / (1.0 + cosine))


def _apply(matrix: np.ndarray, coords: np.ndarray) -> np.ndarray:
    return coords @ matrix.T


def _canonical(axis: np.ndarray) -> np.ndarray:
    vector = axis / np.linalg.norm(axis)
    index = int(np.argmax(np.abs(vector)))
    if vector[index] < 0:
        vector = -vector
    return vector


def _symmetry_axis(coords: np.ndarray, order: int) -> np.ndarray:
    count = len(coords)
    candidates = [coords[index] for index in range(count) if np.linalg.norm(coords[index]) > 1e-8]
    for left in range(count):
        for right in range(left + 1, count):
            total = coords[left] + coords[right]
            if np.linalg.norm(total) > 0.15:
                candidates.append(total)
    found: list[np.ndarray] = []
    best = 1e9
    for candidate in candidates:
        moved = _apply(_rot(candidate, 2.0 * np.pi / order), coords)
        residual = float(np.linalg.norm(moved[:, None, :] - coords[None, :, :], axis=2).min(axis=1).max())
        if residual < best - 1e-8:
            best = residual
            found = [_canonical(candidate)]
        elif residual <= best + 1e-8:
            found.append(_canonical(candidate))
    if best > 0.05 or not found:
        raise SystemExit(f"toc_graphic: no {order}-fold axis (residual {best:.4f})")
    found.sort(key=lambda vector: (round(vector[0], 6), round(vector[1], 6), round(vector[2], 6)))
    return found[0]


def _spin_to(coords: np.ndarray, axis: str) -> np.ndarray:
    """Put the outermost in-plane atom on +Y (top) or +X (right)."""
    radii = np.linalg.norm(coords[:, :2], axis=1)
    index = int(np.argmax(radii))
    if axis == "x":
        angle = np.arctan2(coords[index, 1], coords[index, 0])
    else:
        angle = np.arctan2(coords[index, 0], coords[index, 1])
    return _apply(_rot(np.array([0.0, 0.0, 1.0]), -angle), coords)


def orient(coords: np.ndarray, order: int) -> np.ndarray:
    centered = coords - coords.mean(axis=0)
    axis = _symmetry_axis(centered, order)
    return _spin_to(_apply(_align(axis, np.array([0.0, 0.0, 1.0])), centered), "y")


def surface_index(coords: np.ndarray) -> int:
    return int(np.argmax(np.linalg.norm(coords[:, :2], axis=1)))


def pop_atom(coords: np.ndarray) -> tuple[np.ndarray, int]:
    """One single-atom move: the outermost in-plane atom, shifted within (-1, 1)."""
    moved = coords.copy()
    index = surface_index(moved)
    direction = moved[index, :2]
    direction = direction / np.linalg.norm(direction)
    shift = np.array([0.62 * direction[0], 0.62 * direction[1], 0.08])
    if np.any(np.abs(shift) >= 1.0):
        raise SystemExit("toc_graphic: the move leaves the single-atom interval")
    moved[index] = moved[index] + shift
    return moved, index


def relax_atom(coords: np.ndarray, index: int) -> np.ndarray:
    """Set the moved atom into a neighbouring surface site."""
    settled = coords.copy()
    place = settled[index]
    theta = np.deg2rad(34.0)
    cosine, sine = np.cos(theta), np.sin(theta)
    turned = np.array(
        [cosine * place[0] - sine * place[1], sine * place[0] + cosine * place[1], place[2] * 0.30]
    )
    length = float(np.linalg.norm(turned))
    settled[index] = turned * (float(np.linalg.norm(place)) * 0.97 / length)
    return settled


def _occlusion(coords: np.ndarray) -> np.ndarray:
    distances = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=2)
    nearest = distances.copy()
    np.fill_diagonal(nearest, np.inf)
    contact = float(np.median(nearest.min(axis=1)))
    neighbors = (distances < contact * 1.35).sum(axis=1) - 1
    span = float(neighbors.max() - neighbors.min()) or 1.0
    return (neighbors - neighbors.min()) / span


def _camera(coords: np.ndarray, radius: float, halo: float = 1.0) -> tuple[np.ndarray, float]:
    camera = np.array([0.0, 0.0, 6.2])
    optical = -camera / np.linalg.norm(camera)
    sphere = 0.50 / radius * halo
    widest = 0.0
    for center in coords:
        offset = center - camera
        distance = float(np.linalg.norm(offset))
        if distance <= sphere * 1.05:
            raise SystemExit("toc_graphic: the camera sits inside a sphere")
        center_angle = float(np.arccos(np.clip(np.dot(offset / distance, optical), -1.0, 1.0)))
        limb = float(np.arcsin(min(1.0, sphere / distance)))
        widest = max(widest, center_angle + limb)
    angle = np.degrees(2.0 * widest) * 1.30
    if not 8.0 < angle < 80.0:
        raise SystemExit(f"toc_graphic: camera angle {angle:.1f} is out of range")
    return camera, float(angle)


def _mix(a: tuple[int, int, int], b: tuple[int, int, int], t: float) -> tuple[int, int, int]:
    return tuple(int(round(a[i] + (b[i] - a[i]) * t)) for i in range(3))


def _scene(
    coords: np.ndarray,
    radius: float,
    camera: np.ndarray,
    angle: float,
    highlight: int | None = None,
    gold: bool = False,
) -> str:
    scaled = coords / radius
    sphere = 0.50 / radius
    lines = [
        f"camera {{ location {_vec(camera)} look_at <0, 0, 0> angle {angle:.4f} right <1, 0, 0> up <0, 1, 0> }}",
        "light_source { <3.4, 5.0, 3.6> color rgb <1.00, 1.00, 1.00> area_light <1.15, 0, 0>, <0, 1.05, 0>, 3, 3 adaptive 0 circular }",
        "light_source { <-3.2, 1.6, 2.6> color rgb <0.34, 0.46, 0.52> }",
        "light_source { <-1.8, -0.6, -3.4> color rgb <0.22, 0.40, 0.38> }",
        "background { color rgbt <1, 1, 1, 1> }",
    ]
    height = scaled[:, 1]
    low, high = float(height.min()), float(height.max())
    span_h = high - low or 1.0
    distances = [float(np.linalg.norm(coord - camera)) for coord in scaled]
    near, far = min(distances), max(distances)
    span = far - near or 1.0
    buried = _occlusion(scaled)
    finish = "finish { ambient 0.14 diffuse 0.58 specular 0.82 roughness 0.018 reflection { 0.07 } }"
    for index, (coord, burial, distance) in enumerate(zip(scaled, buried, distances)):
        if gold:
            base = _mix(GOLD, GOLD_LIGHT, (float(coord[1]) - low) / span_h)
        elif highlight is not None and index == highlight:
            base = ORANGE
        else:
            base = _mix(SKY, TEAL_BODY, (float(coord[1]) - low) / span_h)
        shade = 1.0 - 0.22 * float(burial)
        depth = (distance - near) / span
        pigment = tuple(int(round(min(255, channel * shade + (255 - channel) * 0.08 * depth))) for channel in base)
        if gold:
            halo = tuple(channel / 255 for channel in GOLD_LIGHT)
            lines.append(
                f"sphere {{ {_vec(coord)}, {sphere * 1.16:.5f} pigment {{ color rgbt <{halo[0]:.4f}, {halo[1]:.4f}, {halo[2]:.4f}, 0.80> }} "
                "finish { ambient 0.55 diffuse 0.15 specular 0 } no_shadow }"
            )
        lines.append(
            f"sphere {{ {_vec(coord)}, {sphere:.5f} pigment {{ color rgb {_rgb(pigment)} }} {finish} }}"
        )
    return "\n".join(lines) + "\n"


def _render(povray: str, scene: str, work: Path, key: str) -> Image.Image:
    pov = work / f"{key}.pov"
    png = work / f"{key}.png"
    pov.write_text(scene)
    completed = subprocess.run(
        [povray, f"+I{pov}", f"+O{png}", f"+W{RENDER_PX}", f"+H{RENDER_PX}", "-D", "+UA", "+FN", "+A0.1", "+WT1"],
        check=False,
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0 or not png.is_file():
        raise SystemExit(f"toc_graphic: povray failed for {key}\n{completed.stderr[-500:]}")
    return Image.open(png).convert("RGBA")


def _content_box(image: Image.Image, key: str) -> tuple[int, int, int, int]:
    alpha = np.array(image)[..., 3]
    if alpha[0, :].max() or alpha[-1, :].max() or alpha[:, 0].max() or alpha[:, -1].max():
        raise SystemExit(f"toc_graphic: {key} is clipped by the frame")
    rows, cols = np.where(alpha > 12)
    if len(rows) == 0:
        raise SystemExit(f"toc_graphic: {key} rendered empty")
    return int(rows.min()), int(rows.max()), int(cols.min()), int(cols.max())


def _cut(image: Image.Image, box: tuple[int, int, int, int], pad: int) -> Image.Image:
    top, bottom, left, right = box
    return image.crop(
        (
            max(left - pad, 0),
            max(top - pad, 0),
            min(right + pad + 1, image.width),
            min(bottom + pad + 1, image.height),
        )
    )


def render_states(work: Path) -> dict[str, Image.Image]:
    povray = shutil.which("povray")
    if povray is None:
        raise SystemExit("toc_graphic: povray is not installed")
    compact = orient(load_xyz(LJ38, 38), 3)
    radius = float(np.linalg.norm(compact, axis=1).max())
    facing = _spin_to(compact, "x")
    popped, index = pop_atom(facing)
    settled = relax_atom(facing, index)
    camera, angle = _camera(popped, radius)
    raw = {
        "minimum": _render(povray, _scene(facing, radius, camera, angle), work, "minimum"),
        "moved": _render(povray, _scene(popped, radius, camera, angle, highlight=index), work, "moved"),
        "quench": _render(povray, _scene(settled, radius, camera, angle, highlight=index), work, "quench"),
    }
    # One frame for the three LJ38 pictures, taken from the moved atom, so the body stays the same size.
    box = _content_box(raw["moved"], "moved")
    for key in ("minimum", "quench"):
        _content_box(raw[key], key)
    framed = {key: _cut(image, box, 8) for key, image in raw.items()}
    marks = orient(load_xyz(LJ75, 75), 5)
    marks_radius = float(np.linalg.norm(marks, axis=1).max())
    marks_camera, marks_angle = _camera(marks, marks_radius, halo=1.20)
    gold = _render(povray, _scene(marks, marks_radius, marks_camera, marks_angle, gold=True), work, "marks")
    framed["marks"] = _cut(gold, _content_box(gold, "marks"), 8)
    return framed


def _arrow(
    ax,
    start: tuple[float, float],
    end: tuple[float, float],
    color: str,
    rad: float = 0.0,
    shrink_a: float = 0.0,
    shrink_b: float = 0.0,
    width: float = STROKE,
) -> None:
    from matplotlib.patches import FancyArrowPatch

    style = "arc3,rad={:.2f}".format(rad) if rad else "arc3,rad=0.0"
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            connectionstyle=style,
            arrowstyle="-|>",
            mutation_scale=HEAD,
            linewidth=width,
            color=color,
            zorder=4,
            shrinkA=shrink_a,
            shrinkB=shrink_b,
            clip_on=False,
        )
    )


def _wheel(ax, center: tuple[float, float]) -> None:
    from matplotlib.patches import Wedge

    # Four move families. The enlarged wedge is the arm the depth just updated.
    colours = ("#1E88E5", "#00897B", "#80CBC4", "#F07E20")
    radii = (0.125, 0.125, 0.125, 0.175)
    for index, (colour, radius) in enumerate(zip(colours, radii)):
        start = 90 + index * 90
        ax.add_patch(
            Wedge(
                center,
                radius,
                start,
                start + 90,
                facecolor=colour,
                edgecolor="white",
                linewidth=0.6,
                zorder=4,
            )
        )


def _glyph(ax, x: float, y: float, kind: str, color: str) -> None:
    if kind == "check":
        ax.plot(
            [x, x + 0.028, x + 0.072],
            [y, y - 0.022, y + 0.038],
            color=color,
            linewidth=STROKE,
            solid_capstyle="round",
            solid_joinstyle="round",
            zorder=5,
        )
        return
    ax.plot([x, x + 0.055], [y - 0.028, y + 0.028], color=color, linewidth=STROKE, solid_capstyle="round", zorder=5)
    ax.plot([x, x + 0.055], [y + 0.028, y - 0.028], color=color, linewidth=STROKE, solid_capstyle="round", zorder=5)


def _lettering(fig) -> None:
    for artist in fig.findobj(match=lambda item: hasattr(item, "get_fontsize")):
        size = float(artist.get_fontsize())
        if 0 < size < FLOOR_PT:
            raise SystemExit(f"toc_graphic: lettering {size} pt is below {FLOOR_PT}")


def draw(states: dict[str, Image.Image]):
    if str(HERE) not in sys.path:
        sys.path.insert(0, str(HERE))
    os.environ["PYTHONHASHSEED"] = "0"
    os.environ["SOURCE_DATE_EPOCH"] = "0"
    import figstyle
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    figstyle.setup()
    regular = font_manager.FontProperties(family="Liberation Sans", size=LETTER_PT)
    name = font_manager.FontProperties(family="Liberation Sans", size=NAME_PT, weight="bold")
    fig = plt.figure(figsize=(WIDTH_IN, HEIGHT_IN), facecolor="white")
    ax = fig.add_axes((0.0, 0.0, 1.0, 1.0))
    ax.set_xlim(0, WIDTH_IN)
    ax.set_ylim(0, HEIGHT_IN)
    ax.set_axis_off()
    teal = figstyle.TEAL
    slots = {
        "minimum": (0.36, 0.92, 0.46),
        "moved": (1.14, 0.92, 0.46),
        "quench": (1.92, 0.92, 0.46),
        "marks": (2.74, 1.00, 0.64),
    }
    pictures = {
        "minimum": states["minimum"],
        "moved": states["moved"],
        "quench": states["quench"],
        "marks": states["marks"],
    }
    placed = {}
    for key, (cx, cy, height) in slots.items():
        image = pictures[key]
        width = height * image.width / image.height
        left, right = cx - width / 2, cx + width / 2
        bottom, top = cy - height / 2, cy + height / 2
        ax.imshow(
            np.array(image),
            extent=(left, right, bottom, top),
            origin="upper",
            interpolation="lanczos",
            zorder=3,
        )
        placed[key] = (left, right, bottom, top, cx, cy)
    minimum, moved, quench, marks = (placed[key] for key in ("minimum", "moved", "quench", "marks"))
    gap_move = ((minimum[1] + moved[0]) / 2, minimum[5])
    gap_quench = ((moved[1] + quench[0]) / 2, moved[5])
    _arrow(ax, (minimum[1] + 0.02, gap_move[1]), (moved[0] - 0.02, gap_move[1]), teal)
    _arrow(ax, (moved[1] + 0.02, gap_quench[1]), (quench[0] - 0.02, gap_quench[1]), teal)
    _arrow(ax, (quench[1] + 0.04, quench[5]), (marks[0] - 0.03, marks[5]), teal, width=1.6)
    # The return stays in the open band above the clusters, clear of its label.
    _arrow(ax, (quench[4], quench[3] + 0.10), (minimum[4], minimum[3] + 0.14), teal, rad=0.42)
    wheel = (gap_move[0], 0.30)
    _wheel(ax, wheel)
    _arrow(ax, (quench[4], quench[2] + 0.04), (wheel[0] + 0.16, wheel[1] + 0.02), teal, rad=-0.28, shrink_b=3.0)
    _arrow(ax, (wheel[0], wheel[1] + 0.19), (gap_move[0], gap_move[1] - 0.02), teal)
    ax.text(gap_move[0], gap_move[1] + 0.07, "move", fontproperties=regular, color=INK, ha="center", va="bottom", zorder=6)
    ax.text(gap_quench[0], gap_quench[1] + 0.07, "quench", fontproperties=regular, color=INK, ha="center", va="bottom", zorder=6)
    label_x = (minimum[4] + quench[4]) / 2
    label_y = 1.30
    ax.text(label_x, label_y, "accept / reject", fontproperties=regular, color=INK, ha="center", va="center", zorder=6)
    _glyph(ax, label_x - 0.62, label_y, "check", teal)
    _glyph(ax, label_x + 0.52, label_y - 0.01, "cross", "#E07A3D")
    ax.text(wheel[0], 0.06, "depth feedback", fontproperties=regular, color=INK, ha="center", va="center", zorder=6)
    ax.text(marks[4], marks[3] + 0.02, "anneal", fontproperties=name, color=teal, ha="center", va="bottom", zorder=6)
    ax.text(marks[4], marks[2] - 0.02, "global minimum", fontproperties=regular, color=INK, ha="center", va="top", zorder=6)
    _lettering(fig)
    return fig


def write(fig, pdf: Path, tif: Path) -> None:
    import matplotlib.pyplot as plt

    pdf.parent.mkdir(parents=True, exist_ok=True)
    tif.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(pdf, format="pdf", facecolor="white", metadata={"CreationDate": None, "ModDate": None, "Creator": None})
    raw = io.BytesIO()
    fig.savefig(raw, format="png", dpi=300, facecolor="white")
    plt.close(fig)
    raw.seek(0)
    image = Image.open(raw).convert("RGB")
    image.save(tif, format="TIFF", dpi=(300, 300), compression="tiff_lzw")


def main(argv: list[str] | None = None) -> None:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args:
        pdf = HERE.parent / "figs" / "toc-graphic.pdf"
        tif = pdf.with_suffix(".tif")
    elif len(args) == 1:
        pdf = Path(args[0])
        tif = pdf.with_suffix(".tif")
    else:
        pdf = Path(args[0])
        tif = Path(args[1])
    with tempfile.TemporaryDirectory(dir="/tmp") as folder:
        write(draw(render_states(Path(folder))), pdf, tif)


if __name__ == "__main__":
    main()
