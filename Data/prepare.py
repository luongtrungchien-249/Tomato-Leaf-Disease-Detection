"""Build the tomato image datasets and their leakage-audited manifest."""

import csv
import hashlib
import io
import json
import random
import re
import zipfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

import numpy as np
import pyarrow.parquet as pq
from PIL import Image, ImageOps


ROOT = Path(__file__).resolve().parent
CACHE = ROOT / ".cache"
LABELS = (
    "bacterial_spot", "early_blight", "healthy", "late_blight", "leaf_mold",
    "septoria_leaf_spot", "spider_mites", "target_spot", "tomato_mosaic_virus",
    "tomato_yellow_leaf_curl_virus",
)
ALIASES = {
    "spider_mites_two_spotted_spider_mite": "spider_mites",
    "tomato_yellowleaf_curl_virus": "tomato_yellow_leaf_curl_virus",
}
MENDELEY_CLASSES = (
    "early_blight", "black_spot", "healthy", "leaf_mold",
    "bacterial_spot", "target_spot", "late_blight",
)
RAW_FOLDER = "tomatoleafmulticlass (raw data)"
ANNOTATED_FOLDER = "tomatoleafmulticlass (annotated)"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
SIZE = (256, 256)
SPLITS = ("train", "validation", "test")
SEED = 42
LEAF_NAME = re.compile(r"^(.*\bleaf[\s_-]*)(\d+)(?:[.\s_-]\d+)?$", re.IGNORECASE)
DCT_BASIS = np.cos(np.pi / 32 * np.arange(8)[:, None] * (np.arange(32) + 0.5))
DCT_BASIS[0] /= np.sqrt(2)


@dataclass
class Record:
    source: str
    source_item: str
    source_label: str
    label: str
    source_split: str = ""
    leaf_id: str = ""
    leaf_grouped: bool | None = None
    leaf_id_trusted: bool = False
    path: str = ""
    sha256: str = ""
    pixel_sha256: str = ""
    phash: int = 0
    source_name: str = ""
    source_group: str = ""
    split: str = ""
    group_id: str = ""
    duplicate_group_id: str = ""
    exclusion: str = ""


class Groups:
    def __init__(self, size):
        self.parent = list(range(size))

    def find(self, item):
        while self.parent[item] != item:
            self.parent[item] = self.parent[self.parent[item]]
            item = self.parent[item]
        return item

    def merge(self, first, second):
        first, second = sorted((self.find(first), self.find(second)))
        self.parent[second] = first

    def components(self):
        groups = defaultdict(list)
        for index in range(len(self.parent)):
            groups[self.find(index)].append(index)
        return groups


def standard_label(name):
    key = name.strip().casefold().replace(" ", "_").replace("-", "_")
    return ALIASES.get(key, key)


def plantvillage():
    columns = ["host", "class_label", "split", "leaf_id", "leaf_grouped", "image"]
    name = "train-00001-of-00002.parquet"
    path = CACHE / "plantvillage-tomato.parquet"
    parquet = pq.ParquetFile(path if path.is_file() else CACHE / name)
    host_index = parquet.schema.names.index("host")
    row_index = 0
    for group_index in range(parquet.num_row_groups):
        group = parquet.metadata.row_group(group_index)
        stats = group.column(host_index).statistics
        if stats and stats.has_min_max and not stats.min <= "Tomato" <= stats.max:
            row_index += group.num_rows
            continue
        batches = parquet.iter_batches(batch_size=128, row_groups=[group_index], columns=columns)
        for batch in batches:
            for row in batch.to_pylist():
                item = f"{name}:{row_index}"
                row_index += 1
                if row["host"] != "Tomato":
                    continue
                label = standard_label(row["class_label"].split("___", 1)[1])
                if label not in LABELS:
                    raise ValueError(f"Unexpected PlantVillage label: {row['class_label']}")
                trusted = bool(
                    row["leaf_id"] and row["leaf_grouped"] and label != "target_spot"
                )
                filename = row["image"]["path"] or ""
                original_name = Path(filename).stem.split("___", 1)[-1]
                explicit_leaf = LEAF_NAME.fullmatch(original_name)
                source_group = (
                    f"{explicit_leaf[1].casefold()}{int(explicit_leaf[2])}"
                    if explicit_leaf else ""
                )
                yield Record(
                    "plantvillage", item, row["class_label"], label, row["split"],
                    row["leaf_id"], row["leaf_grouped"], trusted,
                    source_name=filename, source_group=source_group,
                ), row["image"]["bytes"]


def mendeley():
    with zipfile.ZipFile(CACHE / "mendeley-v2.zip") as archive:
        paths = [PurePosixPath(name) for name in sorted(archive.namelist())]
        files = {path.as_posix() for path in paths}
        images = [path for path in paths if path.suffix.lower() in IMAGE_EXTENSIONS]
        labels_by_photo = defaultdict(set)
        annotated_hashes = defaultdict(set)
        for path in images:
            is_annotated = ANNOTATED_FOLDER in {part.casefold() for part in path.parts}
            if not is_annotated or path.parent.name.casefold() != "images":
                continue
            annotation = path.parent.parent / "labels" / path.with_suffix(".txt").name
            if annotation.as_posix() not in files:
                continue
            data = archive.read(path.as_posix())
            digest = hashlib.sha256(data).hexdigest()
            photo = path.stem.split(".rf.", 1)[0]
            annotated_hashes[photo].add(digest)
            for line in archive.read(annotation.as_posix()).decode("utf-8-sig").splitlines():
                if not line.strip():
                    continue
                category = int(line.split()[0])
                if not 0 <= category < len(MENDELEY_CLASSES):
                    raise ValueError(f"Unexpected annotation class {category}: {annotation}")
                labels_by_photo[photo].add(MENDELEY_CLASSES[category])
        if not labels_by_photo:
            raise ValueError("No usable Mendeley annotations found")
        raw_photos = defaultdict(list)
        for path in images:
            if RAW_FOLDER not in {part.casefold() for part in path.parts}:
                continue
            raw_photos[path.stem.split(".rf.", 1)[0]].append(path)
        for photo, paths in sorted(raw_photos.items()):
            versions = [(path, archive.read(path.as_posix())) for path in paths]
            matches = {path for path, data in versions
                       if hashlib.sha256(data).hexdigest() in annotated_hashes[photo]}
            labels = labels_by_photo[photo] if matches else set()
            primary = min(matches) if matches else None
            for path, data in versions:
                exclusion = ""
                if len(labels) == 1:
                    label = next(iter(labels))
                    if label == "black_spot":
                        exclusion = "label_outside_model"
                    elif path != primary:
                        exclusion = "source_photo_variant"
                elif labels:
                    label, exclusion = "multiple_labels", "multiple_annotation_classes"
                else:
                    label, exclusion = "unlabeled", "no_matching_annotation"
                yield Record(
                    "mendeley_v2", path.as_posix(), "|".join(sorted(labels)), label,
                    source_name=path.name, source_group=photo, exclusion=exclusion,
                ), data


def normalize(record, data):
    record.sha256 = hashlib.sha256(data).hexdigest()
    with Image.open(io.BytesIO(data)) as original:
        image = ImageOps.exif_transpose(original).convert("RGB")
        dimensions = f"{image.width}x{image.height}:".encode("ascii")
        record.pixel_sha256 = hashlib.sha256(dimensions + image.tobytes()).hexdigest()
        image = ImageOps.pad(image, SIZE, Image.Resampling.LANCZOS, color=(128, 128, 128))
        gray = image.convert("L")
        pixels = np.asarray(gray.resize((32, 32), Image.Resampling.LANCZOS))
        frequency = (DCT_BASIS @ pixels @ DCT_BASIS.T).flatten()
        bits = frequency > np.median(frequency[1:])
        bits[0] = False
        record.phash = int.from_bytes(np.packbits(bits).tobytes(), "big")
        key = hashlib.sha256(record.source_item.encode("utf-8")).hexdigest()[:24]
        relative = Path("images") / record.source / record.label / f"{key}.jpg"
        output = ROOT / relative
        output.parent.mkdir(parents=True, exist_ok=True)
        image.save(output, "JPEG", quality=95, subsampling=0)
        record.path = relative.as_posix()
        return np.asarray(gray.resize((64, 64), Image.Resampling.LANCZOS)).copy()


def window_mean(values):
    """Mean of each complete 7 by 7 window."""
    sums = np.pad(values, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    return (sums[7:, 7:] - sums[:-7, 7:] - sums[7:, :-7] + sums[:-7, :-7]) / 49


def similarity(first, second):
    first, second = first.astype(np.float32), second.astype(np.float32)
    mean_a, mean_b = window_mean(first), window_mean(second)
    square_a, square_b = mean_a ** 2, mean_b ** 2
    product = mean_a * mean_b
    var_a = window_mean(first ** 2) - square_a
    var_b = window_mean(second ** 2) - square_b
    covariance = window_mean(first * second) - product
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    ssim = ((2 * product + c1) * (2 * covariance + c2)
            / ((square_a + square_b + c1) * (var_a + var_b + c2)))
    return float(ssim.mean())


def duplicate_links(records, thumbnails):
    exact_bytes, exact_pixels = {}, {}
    bands = defaultdict(list)
    band_offsets = (0, 13, 26, 39, 52)
    for index, record in enumerate(records):
        previous_bytes = exact_bytes.setdefault(record.sha256, index)
        previous_pixels = exact_pixels.setdefault(record.pixel_sha256, index)
        if previous_bytes != index:
            yield previous_bytes, index, "exact_bytes", "", ""
            continue
        if previous_pixels != index:
            yield previous_pixels, index, "exact_pixels", "", ""
            continue
        candidates = set()
        # A distance of at most four leaves at least one of five bands intact.
        for offset in band_offsets:
            key = offset, (record.phash >> offset) & 8191
            candidates.update(bands[key])
            bands[key].append(index)
        for prior in sorted(candidates):
            distance = (record.phash ^ records[prior].phash).bit_count()
            if distance <= 4:
                score = similarity(thumbnails[prior], thumbnails[index])
                if score >= 0.95:
                    yield prior, index, "near_duplicate", distance, round(score, 6)


def assign_splits(records, duplicates):
    duplicate_groups = duplicates.components()
    internal_groups = Groups(len(records))
    leaf_roots = {}
    filename_roots = {}
    for root, members in duplicate_groups.items():
        internal = [index for index in members if records[index].source == "plantvillage"]
        external = [index for index in members if records[index].source == "mendeley_v2"]
        external_labels = {records[index].label for index in external if not records[index].exclusion}
        retained_external = False
        for index in members:
            records[index].duplicate_group_id = f"duplicate_{root:05d}"
        for index in internal:
            record = records[index]
            internal_groups.merge(internal[0], index)
            if record.leaf_id_trusted:
                prior = leaf_roots.setdefault((record.label, record.leaf_id), index)
                internal_groups.merge(prior, index)
            if record.source_group:
                prior = filename_roots.setdefault((record.label, record.source_group), index)
                internal_groups.merge(prior, index)
        for index in external:
            record = records[index]
            record.group_id = f"external_{root:05d}"
            if record.exclusion:
                continue
            if internal:
                record.exclusion = "duplicate_of_plantvillage"
            elif len(external_labels) > 1:
                record.exclusion = "conflicting_labels"
            elif retained_external:
                record.exclusion = "duplicate_within_external"
            else:
                record.split = "external_test"
                retained_external = True

    by_label = defaultdict(list)
    for root, members in internal_groups.components().items():
        if records[members[0]].source != "plantvillage":
            continue
        labels = {records[index].label for index in members}
        for index in members:
            records[index].group_id = f"internal_{root:05d}"
        if len(labels) > 1:
            for index in members:
                records[index].exclusion = "conflicting_labels"
        else:
            by_label[records[members[0]].label].append(members)

    generator = random.Random(SEED)
    for label in LABELS:
        groups = by_label[label]
        generator.shuffle(groups)
        total = sum(map(len, groups))
        holdout = round(total * 0.15)
        targets = dict(zip(SPLITS, (total - 2 * holdout, holdout, holdout)))
        assigned = Counter()
        for members in sorted(groups, key=len, reverse=True):
            split = max(SPLITS, key=lambda name: targets[name] - assigned[name])
            assigned[split] += len(members)
            for index in members:
                records[index].split = split

    for record in records:
        if record.exclusion:
            record.split = "excluded"
        if not record.split:
            raise ValueError(f"No split assigned to {record.path}")


def write_csv(name, columns, rows):
    target = ROOT / name
    temporary = target.with_suffix(".csv.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(target)


def main():
    if not (CACHE / "mendeley-v2.zip").is_file():
        raise FileNotFoundError("Missing .cache/mendeley-v2.zip")
    records, thumbnails = [], []
    for source in (plantvillage, mendeley):
        for record, data in source():
            thumbnails.append(normalize(record, data))
            records.append(record)
            if len(records) % 2000 == 0:
                print(f"Normalized {len(records):,} images", flush=True)
    counts = Counter(record.source for record in records)
    if counts != {"plantvillage": 18160, "mendeley_v2": 731}:
        raise ValueError(f"Unexpected source counts: {dict(counts)}")
    print(f"Auditing duplicates across {len(records):,} images", flush=True)
    duplicates = Groups(len(records))
    links = list(duplicate_links(records, thumbnails))
    external_photos = {}
    for index, record in enumerate(records):
        if record.source == "mendeley_v2" and record.source_group:
            prior = external_photos.setdefault(record.source_group, index)
            if prior != index:
                links.append((prior, index, "same_mendeley_photo", "", ""))
    for first, second, *_ in links:
        duplicates.merge(first, second)
    assign_splits(records, duplicates)
    classes = {label: index for index, label in enumerate(LABELS)}
    manifest = []
    for record in records:
        row = vars(record).copy()
        row["phash"] = f"{record.phash:016x}"
        row["class_id"] = classes.get(record.label, "")
        manifest.append(row)
    write_csv("manifest.csv", list(manifest[0]), manifest)
    columns = ["image_a", "image_b", "kind", "phash_distance", "ssim"]
    write_csv("duplicate_pairs.csv", columns, (
        dict(zip(columns, (records[first].path, records[second].path, kind, distance, score)))
        for first, second, kind, distance, score in links
    ))
    counts_by_label = Counter((r.source, r.split, r.label) for r in records)
    counts_by_split = Counter((r.source, r.split) for r in records)
    audit = {
        "image_format": "JPEG RGB 256x256",
        "seed": SEED,
        "labels": classes,
        "source_counts": dict(counts),
        "split_counts": {
            source: {split: count for (origin, split), count in counts_by_split.items()
                     if origin == source}
            for source in sorted(counts)
        },
        "class_counts": [
            {"source": source, "split": split, "label": label, "count": count}
            for (source, split, label), count in sorted(counts_by_label.items())
        ],
        "duplicate_links": dict(Counter(link[2] for link in links)),
        "exclusions": dict(Counter(r.exclusion for r in records if r.exclusion)),
        "target_spot_untrusted_leaf_ids": sum(
            r.source == "plantvillage" and r.label == "target_spot" and not r.leaf_id_trusted
            for r in records
        ),
    }
    temporary = ROOT / "audit.json.tmp"
    temporary.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    temporary.replace(ROOT / "audit.json")
    print(json.dumps(audit["split_counts"], indent=2), flush=True)


if __name__ == "__main__":
    main()
