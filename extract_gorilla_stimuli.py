#!/usr/bin/env python3
"""Export selected visual anagrams as a flat Gorilla stimulus set."""

# Key command-line arguments:
#   selection_csv: Required CSV with orientation, concept_1, concept_2, and seed.
#       Optional result_dir selects an exact generation run under --results-dir.
#       rotate_cw exports 0/45/90 degrees clockwise; rotate_180 exports 0/90/180.
#   --results-dir: Source results folder (default: results).
#   --output-dir: Export folder to create; must not already exist
#       (default: gorilla_stimuli).
#   --source-image: edited or sample_256 (normally defaults to edited).
#   --size: Expected square edited-image size (default: 256); validates dimensions
#       without resizing. Ignored for sample_256, which always uses 256x256.
#   --random-seed: Integer seed for reproducible block shuffling.
#   --raw-only: Copy one source image per selection without processing or rotation.
#       Defaults to sample_256 unless --source-image explicitly selects edited.
#
# Example: export three orientations from edited 256x256 images.
#   python extract_gorilla_stimuli.py selections.csv \
#       --results-dir results \
#       --output-dir gorilla_three_orientations \
#       --source-image edited \
#       --size 256 \
#       --random-seed 42

from __future__ import annotations

import argparse
import csv
import math
import random
import re
import shutil
import sys
import tempfile
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Iterable, Sequence


REQUIRED_COLUMNS = ("orientation", "concept_1", "concept_2", "seed")
RAW_SOURCE_SIZE = 256
SAFE_FIELD = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")
SAFE_VARIANT = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")


class ExportError(ValueError):
    """Raised when selections or source results cannot be exported safely."""


@dataclass(frozen=True)
class Transform:
    filename_prefix: str
    transformed_view: str
    pil_transpose_name: str
    midpoint_view: str
    midpoint_angle: int


TRANSFORMS = {
    "rotate_180": Transform("r180", "rot180", "ROTATE_180", "rot90cw", 90),
    # Pillow names transpose operations by their counter-clockwise equivalent;
    # ROTATE_270 is therefore a 90-degree clockwise rotation.
    "rotate_cw": Transform("r90cw", "rot90cw", "ROTATE_270", "rot45cw", 45),
}


@dataclass(frozen=True)
class Selection:
    orientation: str
    concept_1: str
    concept_2: str
    seed: str
    row_number: int
    result_dir: str = ""


@dataclass(frozen=True)
class ExportItem:
    selection: Selection
    class_pair: str
    source: Path
    item_id: str
    identity_filename: str
    transformed_filename: str
    result_dir: str = ""
    variant: str = ""

    @property
    def midpoint_filename(self) -> str:
        transform = TRANSFORMS[self.selection.orientation]
        return f"{self.item_id}__{transform.midpoint_view}.png"


def _clean_field(value: str | None, column: str, row_number: int) -> str:
    cleaned = (value or "").strip()
    if not cleaned:
        raise ExportError(f"Row {row_number}: {column} must not be empty.")
    return cleaned


def read_selections(path: Path) -> list[Selection]:
    """Read and validate the selection CSV without coercing seeds to numbers."""
    try:
        csv_file = path.open("r", encoding="utf-8-sig", newline="")
    except OSError as exc:
        raise ExportError(f"Could not open selection CSV {path}: {exc}") from exc

    with csv_file:
        reader = csv.DictReader(csv_file)
        if reader.fieldnames is None:
            raise ExportError(f"Selection CSV {path} has no header row.")

        fieldnames = [name.strip() for name in reader.fieldnames if name is not None]
        reader.fieldnames = fieldnames
        missing = [name for name in REQUIRED_COLUMNS if name not in fieldnames]
        if missing:
            raise ExportError(
                "Selection CSV is missing required column(s): " + ", ".join(missing)
            )

        selections: list[Selection] = []
        seen: dict[tuple[str, tuple[str, str], str, str], int] = {}
        for row_number, row in enumerate(reader, start=2):
            if None in row:
                raise ExportError(f"Row {row_number}: more values than CSV columns.")
            if not any((value or "").strip() for value in row.values()):
                continue

            orientation = _clean_field(row.get("orientation"), "orientation", row_number)
            concept_1 = _clean_field(row.get("concept_1"), "concept_1", row_number)
            concept_2 = _clean_field(row.get("concept_2"), "concept_2", row_number)
            seed = _clean_field(row.get("seed"), "seed", row_number)
            result_dir = (row.get("result_dir") or "").strip()

            if orientation not in TRANSFORMS:
                supported = ", ".join(sorted(TRANSFORMS))
                raise ExportError(
                    f"Row {row_number}: unsupported orientation {orientation!r}; "
                    f"expected one of: {supported}."
                )
            for column, value in (("concept_1", concept_1), ("concept_2", concept_2)):
                if not SAFE_FIELD.fullmatch(value):
                    raise ExportError(
                        f"Row {row_number}: {column}={value!r} must contain only "
                        "letters, numbers, underscores, and hyphens."
                    )
            if not seed.isdigit():
                raise ExportError(f"Row {row_number}: seed={seed!r} must contain only digits.")

            pair_key = tuple(sorted((concept_1, concept_2)))
            key = (orientation, pair_key, seed, result_dir)
            if key in seen:
                raise ExportError(
                    f"Row {row_number}: duplicate selection (first listed on row {seen[key]})."
                )
            seen[key] = row_number
            selections.append(
                Selection(
                    orientation, concept_1, concept_2, seed,
                    row_number=row_number, result_dir=result_dir,
                )
            )

    if not selections:
        raise ExportError(f"Selection CSV {path} contains no selections.")
    return selections


def _result_matches(
    results_dir: Path, selection: Selection
) -> list[tuple[Path, str, bool, str]]:
    prefix = f"{selection.orientation}.pencil_sketch_of."
    suffixes = [(f".{selection.concept_1}_{selection.concept_2}", False)]
    if selection.concept_1 != selection.concept_2:
        suffixes.append((f".{selection.concept_2}_{selection.concept_1}", True))
    matches: list[tuple[Path, str, bool, str]] = []

    if selection.result_dir:
        # Result runs are immediate children of results_dir, just as in legacy lookup.
        if not SAFE_VARIANT.fullmatch(selection.result_dir):
            raise ExportError(
                f"Row {selection.row_number}: result_dir must be a directory name "
                "relative to --results-dir, without path separators."
            )
        candidate = results_dir / selection.result_dir
        if not candidate.is_dir():
            raise ExportError(
                f"Row {selection.row_number}: result directory not found: {candidate}"
            )
        parts = candidate.name.split(".", 3)
        if (
            len(parts) == 4
            and candidate.name.startswith(prefix)
            and SAFE_FIELD.fullmatch(parts[2])
        ):
            for suffix, reversed_pair in suffixes:
                pair = suffix[1:]
                tail = parts[3]
                if tail == pair:
                    return [(candidate, parts[2], reversed_pair, "")]
                # Archived repeat runs use an underscore and a numeric suffix.
                # Require explicit selection so automatic lookup stays unambiguous.
                if tail.startswith(pair + "_"):
                    variant = tail[len(pair) + 1 :]
                    if re.fullmatch(r"[0-9]+", variant):
                        return [(candidate, parts[2], reversed_pair, variant)]
                if tail.startswith(pair + "."):
                    variant = tail[len(pair) + 1 :]
                    if SAFE_VARIANT.fullmatch(variant):
                        return [(candidate, parts[2], reversed_pair, variant)]
        raise ExportError(
            f"Row {selection.row_number}: result_dir {selection.result_dir!r} "
            "does not match the orientation/concepts or expected naming convention."
        )

    try:
        candidates = results_dir.iterdir()
    except OSError as exc:
        raise ExportError(f"Could not read results directory {results_dir}: {exc}") from exc

    for candidate in candidates:
        name = candidate.name
        if not candidate.is_dir() or not name.startswith(prefix):
            continue
        for suffix, reversed_pair in suffixes:
            if not name.endswith(suffix):
                continue
            class_pair = name[len(prefix) : len(name) - len(suffix)]
            if class_pair and SAFE_FIELD.fullmatch(class_pair):
                matches.append((candidate, class_pair, reversed_pair, ""))
            break
    return sorted(matches, key=lambda match: match[0].name)


def _find_edited_source(seed_dir: Path, row_number: int) -> Path:
    if not seed_dir.is_dir():
        raise ExportError(f"Row {row_number}: seed directory not found: {seed_dir}")

    try:
        matches = sorted(
            path
            for path in seed_dir.iterdir()
            if path.is_file()
            and path.suffix.lower() == ".png"
            and path.stem.endswith("edited")
        )
    except OSError as exc:
        raise ExportError(
            f"Row {row_number}: could not read seed directory {seed_dir}: {exc}"
        ) from exc

    if not matches:
        raise ExportError(
            f"Row {row_number}: no PNG whose name ends in 'edited' found in {seed_dir}"
        )
    if len(matches) > 1:
        choices = "\n".join(f"  - {path.name}" for path in matches)
        raise ExportError(
            f"Row {row_number}: multiple edited source images found in {seed_dir}:"
            f"\n{choices}"
        )
    return matches[0]


def _source_image_choice(source_image: str | None, raw_only: bool) -> str:
    """Preserve the historical raw-only default while allowing an explicit source."""
    if source_image is None:
        return "sample_256" if raw_only else "edited"
    if source_image not in ("edited", "sample_256"):
        raise ExportError("Source image must be 'edited' or 'sample_256'.")
    return source_image


def resolve_items(
    selections: Iterable[Selection],
    results_dir: Path,
    size: int,
    raw_only: bool = False,
    source_image: str | None = None,
) -> list[ExportItem]:
    """Resolve selections to source images and preflight every output name."""
    if size <= 0:
        raise ExportError("Image size must be a positive integer.")
    if not results_dir.is_dir():
        raise ExportError(f"Results directory does not exist: {results_dir}")
    source_image = _source_image_choice(source_image, raw_only)

    items: list[ExportItem] = []
    output_names: dict[str, int] = {}
    source_rows: dict[Path, int] = {}
    for selection in selections:
        matches = _result_matches(results_dir, selection)
        pair = f"{selection.concept_1}/{selection.concept_2}"
        if not matches:
            raise ExportError(
                f"Row {selection.row_number}: no result directory found for "
                f"{selection.orientation} and pair {pair}."
            )
        if len(matches) > 1:
            choices = "\n".join(f"  - {path.name}" for path, _, _, _ in matches)
            raise ExportError(
                f"Row {selection.row_number}: multiple result directories match "
                f"{selection.orientation} and pair {pair}:\n{choices}"
            )

        result_dir, class_pair, reversed_pair, variant = matches[0]
        if reversed_pair:
            selection = replace(
                selection,
                concept_1=selection.concept_2,
                concept_2=selection.concept_1,
            )
        seed_dir = result_dir / selection.seed
        source = (
            seed_dir / f"sample_{RAW_SOURCE_SIZE}.png"
            if source_image == "sample_256"
            else _find_edited_source(seed_dir, selection.row_number)
        )
        if not source.is_file():
            raise ExportError(f"Row {selection.row_number}: source image not found: {source}")
        resolved_source = source.resolve()
        if resolved_source in source_rows:
            raise ExportError(
                f"Row {selection.row_number}: duplicate source selection "
                f"(first listed on row {source_rows[resolved_source]})."
            )
        source_rows[resolved_source] = selection.row_number

        transform = TRANSFORMS[selection.orientation]
        class_slug = class_pair.lower().replace("_", "-")
        item_id = (
            f"{transform.filename_prefix}__{class_slug}__"
            f"{selection.concept_1}--{selection.concept_2}__s{selection.seed}"
        )
        if variant:
            item_id += f"__{variant}"
        identity_filename = f"{item_id}__identity-{selection.concept_1}.png"
        transformed_filename = (
            f"{item_id}__{transform.transformed_view}-{selection.concept_2}.png"
        )
        midpoint_filename = f"{item_id}__{transform.midpoint_view}.png"
        for filename in (identity_filename, midpoint_filename, transformed_filename):
            if filename in output_names:
                raise ExportError(
                    f"Row {selection.row_number}: output filename {filename!r} collides "
                    f"with row {output_names[filename]}."
                )
            output_names[filename] = selection.row_number

        items.append(
            ExportItem(
                selection=selection,
                class_pair=class_pair,
                source=source,
                item_id=item_id,
                identity_filename=identity_filename,
                transformed_filename=transformed_filename,
                result_dir=result_dir.name,
                variant=variant,
            )
        )
    return items


def _load_pillow():
    try:
        from PIL import Image
    except ImportError as exc:
        raise ExportError(
            "Pillow is required to validate and rotate images. Install the project's "
            "environment.yml dependencies before running this script."
        ) from exc
    return Image


def validate_sources(items: Iterable[ExportItem], size: int, image_module) -> None:
    for item in items:
        try:
            with image_module.open(item.source) as image:
                image.verify()
            with image_module.open(item.source) as image:
                if image.size != (size, size):
                    raise ExportError(
                        f"Row {item.selection.row_number}: expected a {size}x{size} image, "
                        f"but {item.source} is {image.width}x{image.height}."
                    )
        except ExportError:
            raise
        except (OSError, SyntaxError) as exc:
            raise ExportError(
                f"Row {item.selection.row_number}: invalid source image {item.source}: {exc}"
            ) from exc


def _source_for_manifest(source: Path, results_dir: Path) -> str:
    try:
        return source.relative_to(results_dir.parent).as_posix()
    except ValueError:
        return source.as_posix()


def _manifest_rows(
    item: ExportItem,
    results_dir: Path,
    source_size: int,
    output_size: int,
) -> list[dict[str, str]]:
    selection = item.selection
    common = {
        "item_id": item.item_id,
        "orientation": selection.orientation,
        "class_pair": item.class_pair,
        "concept_1": selection.concept_1,
        "concept_2": selection.concept_2,
        "seed": selection.seed,
        "source_path": _source_for_manifest(item.source, results_dir),
        "source_size": str(source_size),
        "output_size": str(output_size),
        "result_dir": item.result_dir,
        "variant": item.variant,
    }
    transform = TRANSFORMS[selection.orientation]
    return [
        {
            **common,
            "filename": item.identity_filename,
            "view": "identity",
            "target": selection.concept_1,
        },
        {
            **common,
            "filename": item.midpoint_filename,
            "view": transform.midpoint_view,
            "target": "",
        },
        {
            **common,
            "filename": item.transformed_filename,
            "view": transform.transformed_view,
            "target": selection.concept_2,
        },
    ]


def _raw_manifest_row(
    item: ExportItem, results_dir: Path, source_size: int
) -> dict[str, str]:
    selection = item.selection
    return {
        "item_id": item.item_id,
        "filename": f"{item.item_id}__raw.png",
        "orientation": selection.orientation,
        "class_pair": item.class_pair,
        "concept_1": selection.concept_1,
        "concept_2": selection.concept_2,
        "seed": selection.seed,
        "view": "raw",
        "target": selection.concept_1,
        "source_path": _source_for_manifest(item.source, results_dir),
        "source_size": str(source_size),
        "output_size": str(source_size),
        "result_dir": item.result_dir,
        "variant": item.variant,
    }


def _write_readme(
    path: Path,
    selection_count: int,
    source_size: int,
    output_size: int,
) -> None:
    padding = _mask_padding(output_size)
    path.write_text(
        "# Gorilla stimuli\n\n"
        f"This export contains {selection_count * 3} PNG files from "
        f"{selection_count} selected visual anagrams at {output_size}x{output_size} "
        f"pixels. Each {source_size}x{source_size} source was converted to grayscale "
        "and centered without resizing on a smooth background fitted from its "
        "border pixels after foreground-like outliers were rejected. The source edge "
        f"was feathered into that background over {_feather_width(source_size)} pixels.\n\n"
        "Upload every file in `images/` to the Gorilla Stimuli tab. Gorilla uses a "
        "flat stimulus namespace, so spreadsheet cells should contain the exact value "
        "from the `filename` column in `manifest.csv` (without `images/`).\n\n"
        "Each `item_id` has three rows: identity, midpoint, and final views. "
        "Clockwise items use 0, 45, and 90 degrees; 180-degree items use "
        "0, 90, and 180 degrees clockwise. Midpoint rows have an empty `target`. "
        "The 45-degree view uses bicubic interpolation; quarter-turns are exact. "
        f"Every PNG contains the complete source inside a centered circular mask, a "
        f"{padding}-pixel transparent "
        "margin, and transparent pixels outside the circle. `block_1.csv` contains "
        "identity views, `block_2.csv` contains midpoint views, and `block_3.csv` "
        "contains final views, each in shuffled order.\n",
        encoding="utf-8",
    )


def _write_raw_readme(path: Path, selection_count: int, size: int) -> None:
    path.write_text(
        "# Gorilla stimuli (raw)\n\n"
        f"This export contains {selection_count} PNG files from "
        f"{selection_count} selected visual anagrams at {size}x{size} pixels. "
        "Each source PNG was copied byte-for-byte: it was not re-encoded, "
        "resized, recolored, masked, padded, or rotated. Only its filename changed "
        "to provide a unique flat Gorilla stimulus name.\n\n"
        "Upload every file in `images/` to the Gorilla Stimuli tab. Gorilla uses a "
        "flat stimulus namespace, so spreadsheet cells should contain the exact value "
        "from the `filename` column in `manifest.csv` (without `images/`). "
        "`block_1.csv` contains the raw views in shuffled order.\n",
        encoding="utf-8",
    )


def _mask_padding(size: int) -> int:
    return max(4, round(size / 64))


def _padded_canvas_size(width: int, height: int) -> int:
    """Return the smallest centered canvas whose circle contains the full image."""
    required_diameter = math.ceil(math.hypot(width, height)) + 2
    canvas_size = required_diameter
    while (
        (canvas_size - width) % 2
        or (canvas_size - height) % 2
        or canvas_size - 2 * _mask_padding(canvas_size) < required_diameter
    ):
        canvas_size += 1
    return canvas_size


def _load_numpy():
    try:
        import numpy
    except ImportError as exc:
        raise ExportError(
            "NumPy is required to create seamless background padding. Install the "
            "project's environment.yml dependencies before running this script."
        ) from exc
    return numpy


def _surface_terms(x, y, numpy_module):
    return numpy_module.column_stack(
        (
            numpy_module.ones(x.size),
            x,
            y,
            x * y,
            x * x,
            y * y,
        )
    )


def _fit_background_surface(image, canvas_size: int, offset_x: int, offset_y: int):
    """Fit and extrapolate a robust low-frequency background from an L image."""
    numpy = _load_numpy()
    pixels = numpy.asarray(image, dtype=numpy.float64)
    height, width = pixels.shape
    x_scale = max((width - 1) / 2, 1)
    y_scale = max((height - 1) / 2, 1)
    source_y, source_x = numpy.mgrid[0:height, 0:width]
    normalized_x = (source_x - (width - 1) / 2) / x_scale
    normalized_y = (source_y - (height - 1) / 2) / y_scale
    band = max(2, round(min(width, height) / 32))
    border = (
        (source_x < band)
        | (source_x >= width - band)
        | (source_y < band)
        | (source_y >= height - band)
    )
    sample_x = normalized_x[border]
    sample_y = normalized_y[border]
    sample_values = pixels[border]

    if sample_values.size < 6:
        background = numpy.full(
            (canvas_size, canvas_size),
            numpy.median(sample_values),
            dtype=numpy.float64,
        )
        return background

    terms = _surface_terms(sample_x, sample_y, numpy)
    inliers = numpy.ones(sample_values.size, dtype=bool)
    coefficients = numpy.linalg.lstsq(terms, sample_values, rcond=None)[0]
    for _ in range(6):
        residuals = sample_values - terms @ coefficients
        residual_center = numpy.median(residuals[inliers])
        deviation = numpy.abs(residuals - residual_center)
        mad = numpy.median(deviation[inliers])
        cutoff = max(4.0, 2.5 * 1.4826 * mad)
        updated = deviation <= cutoff
        if updated.sum() < 6 or numpy.array_equal(updated, inliers):
            break
        inliers = updated
        coefficients = numpy.linalg.lstsq(
            terms[inliers], sample_values[inliers], rcond=None
        )[0]

    canvas_y, canvas_x = numpy.mgrid[0:canvas_size, 0:canvas_size]
    canvas_x = (canvas_x - offset_x - (width - 1) / 2) / x_scale
    canvas_y = (canvas_y - offset_y - (height - 1) / 2) / y_scale
    background = (
        coefficients[0]
        + coefficients[1] * canvas_x
        + coefficients[2] * canvas_y
        + coefficients[3] * canvas_x * canvas_y
        + coefficients[4] * canvas_x * canvas_x
        + coefficients[5] * canvas_y * canvas_y
    )
    low, high = numpy.percentile(sample_values[inliers], (2, 98))
    allowance = max(3.0, (high - low) * 0.15)
    return numpy.clip(background, low - allowance, high + allowance)


def _feather_width(size: int) -> int:
    return max(2, round(size / 16))


def _feather_mask(width: int, height: int, image_module):
    """Create a cosine mask that preserves the interior and softens the edges."""
    numpy = _load_numpy()
    y, x = numpy.mgrid[0:height, 0:width]
    distance = numpy.minimum.reduce((x, width - 1 - x, y, height - 1 - y))
    progress = numpy.clip(
        distance / _feather_width(min(width, height)),
        0,
        1,
    )
    alpha = numpy.rint((0.5 - 0.5 * numpy.cos(numpy.pi * progress)) * 255)
    return image_module.fromarray(alpha.astype(numpy.uint8), mode="L")


def _pad_for_circular_mask(image, image_module):
    """Blend an image into a robustly extrapolated low-frequency background."""
    numpy = _load_numpy()
    canvas_size = _padded_canvas_size(*image.size)
    offset_x = (canvas_size - image.width) // 2
    offset_y = (canvas_size - image.height) // 2
    background = _fit_background_surface(image, canvas_size, offset_x, offset_y)
    padded = image_module.fromarray(
        numpy.clip(numpy.rint(background), 0, 255).astype(numpy.uint8),
        mode="L",
    )
    padded.paste(
        image,
        (offset_x, offset_y),
        _feather_mask(image.width, image.height, image_module),
    )
    return padded


def _apply_circular_mask(image, image_module):
    """Return an RGBA image with a centered circle and a visible clear margin."""
    from PIL import ImageDraw

    rgba = image.convert("RGBA")
    width, height = rgba.size
    scale = 4
    mask_size = (width * scale, height * scale)
    padding = _mask_padding(min(width, height)) * scale
    mask = image_module.new("L", mask_size, 0)
    image_draw = ImageDraw.Draw(mask)
    image_draw.ellipse(
        (padding, padding, mask_size[0] - 1 - padding, mask_size[1] - 1 - padding),
        fill=255,
    )
    mask = mask.resize(rgba.size, resample=image_module.Resampling.LANCZOS)
    rgba.putalpha(mask)
    return rgba


def _write_block_spreadsheets(
    output_dir: Path, rows: Sequence[dict[str, str]], random_seed: int | None
) -> None:
    """Write one shuffled Gorilla block per orientation within each item."""
    identity = [row["filename"] for row in rows if row["view"] == "identity"]
    midpoint = [
        row["filename"] for row in rows
        if row["view"] == TRANSFORMS[row["orientation"]].midpoint_view
    ]
    transformed = [
        row["filename"] for row in rows
        if row["view"] == TRANSFORMS[row["orientation"]].transformed_view
    ]
    if not identity or not len(identity) == len(midpoint) == len(transformed):
        raise ExportError("Cannot create balanced identity, midpoint, and final blocks.")

    rng = random.Random(random_seed)
    block_1 = identity.copy()
    block_2 = midpoint.copy()
    block_3 = transformed.copy()
    rng.shuffle(block_1)
    rng.shuffle(block_2)
    rng.shuffle(block_3)

    for block_name, filenames in (
        ("block_1.csv", block_1),
        ("block_2.csv", block_2),
        ("block_3.csv", block_3),
    ):
        with (output_dir / block_name).open(
            "w", encoding="utf-8", newline=""
        ) as file:
            writer = csv.writer(file)
            writer.writerow(
                ("randomise_trials", "display", "stimulus", "deg", "Fixation")
            )
            writer.writerows(
                (1, "Trial", filename, 10, "fixation_dot.png")
                for filename in filenames
            )


def _write_raw_block_spreadsheet(
    output_dir: Path, rows: Sequence[dict[str, str]], random_seed: int | None
) -> None:
    """Write a single shuffled Gorilla block containing raw images."""
    filenames = [row["filename"] for row in rows if row["view"] == "raw"]
    if not filenames or len(filenames) != len(rows):
        raise ExportError("Cannot create a raw block from non-raw manifest rows.")

    random.Random(random_seed).shuffle(filenames)
    with (output_dir / "block_1.csv").open(
        "w", encoding="utf-8", newline=""
    ) as file:
        writer = csv.writer(file)
        writer.writerow(
            ("randomise_trials", "display", "stimulus", "deg", "Fixation")
        )
        writer.writerows(
            (1, "Trial", filename, 10, "fixation_dot.png")
            for filename in filenames
        )


def export_items(
    items: Sequence[ExportItem],
    results_dir: Path,
    output_dir: Path,
    source_size: int,
    image_module,
    random_seed: int | None = None,
    raw_only: bool = False,
) -> None:
    """Write a complete export through a staging directory, then rename it into place."""
    if output_dir.exists():
        raise ExportError(
            f"Output path already exists: {output_dir}. Choose a new --output-dir."
        )
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(
        tempfile.mkdtemp(prefix=f".{output_dir.name}.tmp-", dir=output_dir.parent)
    )
    try:
        images_dir = staging / "images"
        images_dir.mkdir()
        rows: list[dict[str, str]] = []
        output_size: int | None = None

        for item in items:
            if raw_only:
                row = _raw_manifest_row(item, results_dir, source_size)
                shutil.copy2(item.source, images_dir / row["filename"])
                rows.append(row)
                output_size = source_size
                continue

            identity_path = images_dir / item.identity_filename
            transformed_path = images_dir / item.transformed_filename
            transform = TRANSFORMS[item.selection.orientation]
            transpose = getattr(image_module.Transpose, transform.pil_transpose_name)
            with image_module.open(item.source) as image:
                processed = image.convert("L")
                if processed.width != processed.height:
                    raise ExportError(
                        f"Row {item.selection.row_number}: processed image is not square: "
                        f"{processed.size}."
                    )
                padded = _pad_for_circular_mask(processed, image_module)
                if output_size is None:
                    output_size = padded.width
                elif padded.size != (output_size, output_size):
                    raise ExportError(
                        f"Row {item.selection.row_number}: inconsistent processed size "
                        f"{padded.size}; expected {(output_size, output_size)}."
                    )
                identity = _apply_circular_mask(padded, image_module)
                identity.save(identity_path, format="PNG")
                # Rotate the padded grayscale canvas before masking so the
                # interpolated view retains the same smooth circular boundary.
                if transform.midpoint_angle == 90:
                    midpoint = identity.transpose(image_module.Transpose.ROTATE_270)
                else:
                    midpoint = _apply_circular_mask(
                        padded.rotate(
                            -transform.midpoint_angle,
                            resample=image_module.Resampling.BICUBIC,
                        ),
                        image_module,
                    )
                midpoint.save(images_dir / item.midpoint_filename, format="PNG")
                identity.transpose(transpose).save(transformed_path, format="PNG")
            rows.extend(
                _manifest_rows(
                    item,
                    results_dir,
                    source_size,
                    output_size,
                )
            )

        if output_size is None:
            raise ExportError("No items were available to export.")
        fieldnames = (
            "item_id",
            "filename",
            "orientation",
            "class_pair",
            "concept_1",
            "concept_2",
            "seed",
            "view",
            "target",
            "source_path",
            "source_size",
            "output_size",
            "result_dir",
            "variant",
        )
        with (staging / "manifest.csv").open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

        if raw_only:
            _write_raw_block_spreadsheet(staging, rows, random_seed)
            _write_raw_readme(staging / "README.md", len(items), source_size)
        else:
            _write_block_spreadsheets(staging, rows, random_seed)
            _write_readme(
                staging / "README.md",
                len(items),
                source_size,
                output_size,
            )
        staging.rename(output_dir)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def run_export(
    selection_csv: Path,
    results_dir: Path,
    output_dir: Path,
    size: int = 256,
    random_seed: int | None = None,
    raw_only: bool = False,
    source_image: str | None = None,
) -> tuple[int, int]:
    selections = read_selections(selection_csv)
    source_image = _source_image_choice(source_image, raw_only)
    source_size = RAW_SOURCE_SIZE if source_image == "sample_256" else size
    items = resolve_items(
        selections, results_dir, source_size,
        raw_only=raw_only, source_image=source_image,
    )
    image_module = None
    if not raw_only or source_image == "edited":
        image_module = _load_pillow()
        validate_sources(items, source_size, image_module)

    export_items(
        items,
        results_dir,
        output_dir,
        source_size,
        image_module,
        random_seed,
        raw_only,
    )
    return len(items), len(items) if raw_only else len(items) * 3


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Export selected visual anagrams into a flat Gorilla stimulus set."
    )
    parser.add_argument(
        "selection_csv",
        type=Path,
        help=(
            "CSV with orientation, concept_1, concept_2, seed, and optional "
            "result_dir (exact child directory name under --results-dir)"
        ),
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path("results"),
        help="source results directory (default: results)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("gorilla_stimuli"),
        help="new export directory to create (default: gorilla_stimuli)",
    )
    parser.add_argument(
        "--size",
        type=int,
        default=256,
        help=(
            "expected edited-image size in pixels (default: 256; ignored when "
            "the source is sample_256, which uses 256x256 images)"
        ),
    )
    parser.add_argument(
        "--random-seed",
        type=int,
        default=None,
        help="seed for reproducible block shuffling (default: random each run)",
    )
    parser.add_argument(
        "--source-image",
        choices=("edited", "sample_256"),
        default=None,
        help=(
            "source PNG to select independently of processing (default: edited, "
            "or sample_256 with --raw-only)"
        ),
    )
    parser.add_argument(
        "--raw-only",
        action="store_true",
        help="copy one source PNG per selection without any image transformation",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        item_count, image_count = run_export(
            args.selection_csv,
            args.results_dir,
            args.output_dir,
            args.size,
            args.random_seed,
            args.raw_only,
            args.source_image,
        )
    except ExportError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except OSError as exc:
        print(f"error: could not create export: {exc}", file=sys.stderr)
        return 1

    print(
        f"Exported {image_count} images from {item_count} selections to {args.output_dir}"
    )
    print(f"Manifest: {args.output_dir / 'manifest.csv'}")
    if args.raw_only:
        print(f"Block spreadsheet: {args.output_dir / 'block_1.csv'}")
    else:
        print(
            f"Block spreadsheets: {args.output_dir / 'block_1.csv'}, "
            f"{args.output_dir / 'block_2.csv'}, {args.output_dir / 'block_3.csv'}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
