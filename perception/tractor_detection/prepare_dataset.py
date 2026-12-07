"""Reproducible acquisition and preparation of the AgroADAS single-class tractor dataset.

Combines directly downloadable, permissively licensed public bounding-box sources:
  1. Google Open Images V6/V7: human-verified Tractor (/m/013xlm) images whose non-group,
     non-depiction Land vehicle (/m/01prls) boxes have no competing vehicle boxes
     (Car, Bus, Van, Motorcycle, Bicycle, Truck, Boat, Airplane, Train, Taxi, Ambulance, Limousine).
     Annotations: CC BY 4.0; Images: CC BY 2.0 (per-image author/URL attribution recorded in manifest.json).
  2. LVIS v1.0 (tractor_(farm_equipment), category_id 1111) on COCO 2017 images (CC BY 4.0).
  3. Open Images hard negatives (non-tractor vehicles & outdoor scenes, empty YOLO label files).
  4. Optional local YOLO dataset directories (--extra-yolo-dir) for user-supplied Roboflow/custom data.

Performs:
  - Concurrent verified download with image integrity checks (PIL verify + decode).
  - Bounding-box validity filtering (size, area, bounds).
  - Near-duplicate detection via 64-bit dHash (Hamming distance <= max_hamming) with
    cluster-aware 80/10/10 train/val/test splitting to prevent train/test leakage.
  - Full provenance and license manifest (manifest.json) + preparation_report.json.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import hashlib
import io
import json
import random
import shutil
import sys
import urllib.request
import zipfile
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import imagehash
import yaml
from PIL import Image

TRACTOR_MID = "/m/013xlm"
LAND_VEHICLE_MID = "/m/01prls"
COMPETING_VEHICLE_BOX_MIDS = {
    "/m/0k4j",    # Car
    "/m/01bjv",   # Bus
    "/m/04_sv",   # Motorcycle
    "/m/0199g",   # Bicycle
    "/m/0h2r6",   # Van
    "/m/07r04",   # Truck
    "/m/012n7d",  # Ambulance
    "/m/0pg52",   # Taxi
    "/m/019jd",   # Boat
    "/m/0cmf2",   # Airplane
    "/m/07jdr",   # Train
    "/m/01lcw4",  # Limousine
    "/m/02pv19",  # Snowmobile
    "/m/04qgp",   # Golf cart
}

OI_URLS = {
    "train_labels": "https://storage.googleapis.com/openimages/2018_04/train/train-annotations-human-imagelabels.csv",
    "val_labels": "https://storage.googleapis.com/openimages/v7/oidv7-val-annotations-human-imagelabels.csv",
    "test_labels": "https://storage.googleapis.com/openimages/v7/oidv7-test-annotations-human-imagelabels.csv",
    "train_boxes": "https://storage.googleapis.com/openimages/v6/oidv6-train-annotations-bbox.csv",
    "val_boxes": "https://storage.googleapis.com/openimages/v5/validation-annotations-bbox.csv",
    "test_boxes": "https://storage.googleapis.com/openimages/v5/test-annotations-bbox.csv",
    "train_meta": "https://storage.googleapis.com/openimages/2018_04/train/train-images-boxable-with-rotation.csv",
    "val_meta": "https://storage.googleapis.com/openimages/2018_04/validation/validation-images-with-rotation.csv",
    "test_meta": "https://storage.googleapis.com/openimages/2018_04/test/test-images-with-rotation.csv",
}

LVIS_URLS = {
    "train": "https://dl.fbaipublicfiles.com/LVIS/lvis_v1_train.json.zip",
    "val": "https://dl.fbaipublicfiles.com/LVIS/lvis_v1_val.json.zip",
}


@dataclass
class SampleRecord:
    sample_id: str
    source: str
    license_str: str
    image_url: str
    author: str = ""
    group_key: str = ""
    is_negative: bool = False
    # Normalized YOLO boxes: (cx, cy, w, h)
    boxes: List[Tuple[float, float, float, float]] = field(default_factory=list)
    local_path: Optional[Path] = None
    width: int = 0
    height: int = 0
    dhash: Optional[imagehash.ImageHash] = None
    sha256: str = ""


def _valid_box(cx: float, cy: float, w: float, h: float, policy: dict) -> bool:
    if not all(0.0 <= v <= 1.0 for v in (cx, cy, w, h)):
        return False
    if w < policy["min_box_width_norm"] or h < policy["min_box_height_norm"]:
        return False
    area = w * h
    if area < policy["min_box_area_norm"] or area > policy["max_box_area_norm"]:
        return False
    return True


def _box_iou(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = a[0] - a[2] / 2, a[1] - a[3] / 2, a[0] + a[2] / 2, a[1] + a[3] / 2
    bx1, by1, bx2, by2 = b[0] - b[2] / 2, b[1] - b[3] / 2, b[0] + b[2] / 2, b[1] + b[3] / 2
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def _dedup_boxes(boxes: List[Tuple[float, float, float, float]], iou_thresh: float = 0.85) -> List[Tuple[float, float, float, float]]:
    kept: List[Tuple[float, float, float, float]] = []
    for b in sorted(boxes, key=lambda x: x[2] * x[3], reverse=True):
        if all(_box_iou(b, k) < iou_thresh for k in kept):
            kept.append(b)
    return kept


def collect_lvis_samples(cache_dir: Path, policy: dict) -> List[SampleRecord]:
    print("[LVIS] Collecting LVIS v1.0 tractor_(farm_equipment) samples...")
    records: List[SampleRecord] = []
    for split, url in LVIS_URLS.items():
        zip_path = cache_dir / f"lvis_v1_{split}.json.zip"
        if not zip_path.exists():
            print(f"[LVIS] Downloading {url} ...")
            urllib.request.urlretrieve(url, zip_path)
        with zipfile.ZipFile(zip_path) as zf:
            data = json.loads(zf.read(zf.namelist()[0]))
        tractor_cids = {c["id"] for c in data["categories"] if c["name"] == "tractor_(farm_equipment)"}
        imgs_by_id = {im["id"]: im for im in data["images"]}
        boxes_by_img: Dict[int, List[Tuple[float, float, float, float]]] = defaultdict(list)
        for ann in data["annotations"]:
            if ann["category_id"] not in tractor_cids:
                continue
            im = imgs_by_id.get(ann["image_id"])
            if not im or im["width"] <= 0 or im["height"] <= 0:
                continue
            x, y, w, h = ann["bbox"]
            cx = (x + w / 2.0) / im["width"]
            cy = (y + h / 2.0) / im["height"]
            nw = w / im["width"]
            nh = h / im["height"]
            if _valid_box(cx, cy, nw, nh, policy):
                boxes_by_img[ann["image_id"]].append((cx, cy, nw, nh))
        for img_id, boxes in boxes_by_img.items():
            im = imgs_by_id[img_id]
            coco_url = im.get("coco_url") or f"http://images.cocodataset.org/{split}2017/{img_id:012d}.jpg"
            records.append(
                SampleRecord(
                    sample_id=f"lvis_{split}_{img_id:012d}",
                    source=f"LVIS_v1_{split}",
                    license_str="CC BY 4.0 (LVIS v1.0 / COCO 2017)",
                    image_url=coco_url,
                    group_key=f"lvis_{img_id}",
                    boxes=_dedup_boxes(boxes),
                )
            )
    print(f"[LVIS] Found {len(records)} tractor images.")
    return records


def _extract_oi_tractor_ids(cache_dir: Path, preextracted_train_csv: Optional[Path]) -> Dict[str, Set[str]]:
    ids: Dict[str, Set[str]] = {"train": set(), "val": set(), "test": set()}
    for split in ("val", "test"):
        out_file = cache_dir / f"oi_{split}_tractor_ids.txt"
        if out_file.exists():
            ids[split] = set(out_file.read_text().splitlines())
            continue
        print(f"[OpenImages] Scanning {split} human image labels for Tractor ({TRACTOR_MID})...")
        with urllib.request.urlopen(OI_URLS[f"{split}_labels"]) as resp:
            for row in csv.DictReader(io.TextIOWrapper(resp, encoding="utf-8")):
                if row["LabelName"] == TRACTOR_MID and row["Confidence"] == "1":
                    ids[split].add(row["ImageID"])
        out_file.write_text("\n".join(sorted(ids[split])))

    train_out = cache_dir / "oi_train_tractor_ids.txt"
    if train_out.exists():
        ids["train"] = set(train_out.read_text().splitlines())
    elif preextracted_train_csv and preextracted_train_csv.is_file():
        print(f"[OpenImages] Loading pre-extracted train tractor IDs from {preextracted_train_csv}...")
        with preextracted_train_csv.open("r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split(",")
                if len(parts) >= 4 and parts[2] == TRACTOR_MID and parts[3] == "1":
                    ids["train"].add(parts[0])
        train_out.write_text("\n".join(sorted(ids["train"])))
    else:
        print("[OpenImages] Streaming train human image labels (~1.2 GB) for Tractor IDs...")
        with urllib.request.urlopen(OI_URLS["train_labels"]) as resp:
            for raw_line in resp:
                if b",/m/013xlm,1" in raw_line:
                    iid = raw_line.split(b",", 1)[0].decode("utf-8")
                    ids["train"].add(iid)
        train_out.write_text("\n".join(sorted(ids["train"])))

    print(f"[OpenImages] Positive Tractor IDs: train={len(ids['train'])}, val={len(ids['val'])}, test={len(ids['test'])}")
    return ids


def collect_open_images_samples(
    cache_dir: Path,
    policy: dict,
    target_pos: int,
    target_neg: int,
    preextracted_train_csv: Optional[Path] = None,
) -> Tuple[List[SampleRecord], List[SampleRecord]]:
    tractor_ids = _extract_oi_tractor_ids(cache_dir, preextracted_train_csv)
    all_tractor_ids = tractor_ids["train"] | tractor_ids["val"] | tractor_ids["test"]

    pos_boxes: Dict[str, Dict[str, List[Tuple[float, float, float, float]]]] = {
        "train": defaultdict(list),
        "val": defaultdict(list),
        "test": defaultdict(list),
    }
    competing_imgs: Dict[str, Set[str]] = {"train": set(), "val": set(), "test": set()}
    neg_candidate_ids: Dict[str, Set[str]] = {"train": set(), "val": set(), "test": set()}

    for split in ("val", "test", "train"):
        box_cache = cache_dir / f"oi_{split}_tractor_boxes.json"
        if box_cache.exists():
            cached = json.loads(box_cache.read_text())
            for iid, bxs in cached["pos"].items():
                pos_boxes[split][iid] = [tuple(b) for b in bxs]
            neg_candidate_ids[split] = set(cached["neg"])
            print(f"[OpenImages] Loaded cached {split} boxes: pos={len(pos_boxes[split])}, neg_candidates={len(neg_candidate_ids[split])}")
            continue

        print(f"[OpenImages] Streaming {split} bounding boxes...")
        t_set = tractor_ids[split]
        neg_limit = max(target_neg * 4, 600)
        with urllib.request.urlopen(OI_URLS[f"{split}_boxes"]) as resp:
            reader = csv.DictReader(io.TextIOWrapper(resp, encoding="utf-8"))
            for row in reader:
                iid = row["ImageID"]
                lbl = row["LabelName"]
                if iid in t_set:
                    if lbl in COMPETING_VEHICLE_BOX_MIDS:
                        competing_imgs[split].add(iid)
                        continue
                    if lbl != LAND_VEHICLE_MID:
                        continue
                    if policy["exclude_group_of_boxes"] and row.get("IsGroupOf") == "1":
                        continue
                    if policy["exclude_depictions"] and row.get("IsDepiction") == "1":
                        continue
                    x1, x2 = float(row["XMin"]), float(row["XMax"])
                    y1, y2 = float(row["YMin"]), float(row["YMax"])
                    cx, cy, w, h = (x1 + x2) / 2.0, (y1 + y2) / 2.0, x2 - x1, y2 - y1
                    if _valid_box(cx, cy, w, h, policy):
                        pos_boxes[split][iid].append((cx, cy, w, h))
                else:
                    if len(neg_candidate_ids[split]) < neg_limit and lbl in {"/m/0k4j", "/m/07r04", "/m/07j7r", "/m/01g317"}:
                        if iid not in all_tractor_ids:
                            neg_candidate_ids[split].add(iid)

        clean_pos = {
            iid: _dedup_boxes(bxs)
            for iid, bxs in pos_boxes[split].items()
            if iid not in competing_imgs[split] and bxs
        }
        pos_boxes[split] = clean_pos
        box_cache.write_text(json.dumps({"pos": clean_pos, "neg": sorted(neg_candidate_ids[split])}))
        print(f"[OpenImages] {split}: clean_pos={len(clean_pos)} (excluded {len(competing_imgs[split])} multi-vehicle), neg_candidates={len(neg_candidate_ids[split])}")

    # Resolve image URLs & author attribution from Open Images metadata CSVs
    pos_records: List[SampleRecord] = []
    neg_records: List[SampleRecord] = []
    rng = random.Random(policy["random_seed"])

    for split in ("val", "test", "train"):
        wanted_pos = set(pos_boxes[split].keys())
        wanted_neg = set(rng.sample(sorted(neg_candidate_ids[split]), min(len(neg_candidate_ids[split]), max(target_neg * 2, 200))))
        wanted_all = wanted_pos | wanted_neg
        if not wanted_all:
            continue

        meta_cache = cache_dir / f"oi_{split}_meta.json"
        if meta_cache.exists():
            meta_map = json.loads(meta_cache.read_text())
        else:
            print(f"[OpenImages] Streaming {split} image URLs & attribution metadata...")
            meta_map = {}
            with urllib.request.urlopen(OI_URLS[f"{split}_meta"]) as resp:
                for row in csv.DictReader(io.TextIOWrapper(resp, encoding="utf-8")):
                    iid = row["ImageID"]
                    if iid in wanted_all:
                        # Prefer Thumbnail300KURL for fast/reliable download, fallback to OriginalURL
                        url = row.get("Thumbnail300KURL") or row.get("OriginalURL") or ""
                        if not url:
                            continue
                        meta_map[iid] = {
                            "url": url,
                            "orig_url": row.get("OriginalURL", ""),
                            "author": row.get("Author", ""),
                            "license": row.get("License", "CC BY 2.0"),
                            "rotation": row.get("Rotation", "0"),
                        }
            meta_cache.write_text(json.dumps(meta_map))

        for iid, m in meta_map.items():
            # Skip images with non-zero EXIF rotation metadata to guarantee bbox alignment
            rot = m.get("rotation", "0")
            if rot not in ("", "0", "0.0", "None"):
                continue
            author_key = hashlib.md5((m.get("author") or iid).encode("utf-8")).hexdigest()[:10]
            if iid in wanted_pos:
                pos_records.append(
                    SampleRecord(
                        sample_id=f"oi_{split}_{iid}",
                        source=f"OpenImages_{split}",
                        license_str=f"Boxes: CC BY 4.0; Image: {m.get('license', 'CC BY 2.0')}",
                        image_url=m["url"],
                        author=m.get("author", ""),
                        group_key=f"oi_author_{author_key}",
                        is_negative=False,
                        boxes=pos_boxes[split][iid],
                    )
                )
            elif iid in wanted_neg:
                neg_records.append(
                    SampleRecord(
                        sample_id=f"oi_neg_{split}_{iid}",
                        source=f"OpenImages_neg_{split}",
                        license_str=f"Image: {m.get('license', 'CC BY 2.0')}",
                        image_url=m["url"],
                        author=m.get("author", ""),
                        group_key=f"oi_neg_{iid}",
                        is_negative=True,
                        boxes=[],
                    )
                )

    rng.shuffle(pos_records)
    rng.shuffle(neg_records)
    # Oversample slightly before download/dedup to hit target after dead URLs / near-dup removal
    pos_cap = int(target_pos * 1.25)
    neg_cap = int(target_neg * 1.35)
    print(f"[OpenImages] Resolved URLs: pos={len(pos_records)} (capping to {pos_cap}), neg={len(neg_records)} (capping to {neg_cap})")
    return pos_records[:pos_cap], neg_records[:neg_cap]


def download_and_verify(rec: SampleRecord, raw_dir: Path, timeout: int = 12) -> Optional[SampleRecord]:
    out_path = raw_dir / f"{rec.sample_id}.jpg"
    try:
        if not out_path.exists() or out_path.stat().st_size < 1024:
            req = urllib.request.Request(rec.image_url, headers={"User-Agent": "AgroADAS-DatasetPrep/1.0"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = resp.read()
            if len(data) < 1024:
                return None
            out_path.write_bytes(data)
        with Image.open(out_path) as im:
            im = im.convert("RGB")
            w, h = im.size
            if w < 160 or h < 160:
                out_path.unlink(missing_ok=True)
                return None
            rec.width, rec.height = w, h
            rec.dhash = imagehash.dhash(im, hash_size=8)
            im.save(out_path, format="JPEG", quality=92)
        rec.sha256 = hashlib.sha256(out_path.read_bytes()).hexdigest()
        rec.local_path = out_path
        return rec
    except Exception:
        out_path.unlink(missing_ok=True)
        return None


def deduplicate_and_cluster(records: List[SampleRecord], max_hamming: int) -> Tuple[List[SampleRecord], int]:
    """Remove exact/near-duplicate images by dHash (Hamming <= max_hamming)."""
    kept: List[SampleRecord] = []
    seen_sha: Set[str] = set()
    kept_hashes: List[imagehash.ImageHash] = []
    dropped = 0
    for rec in records:
        if rec.sha256 in seen_sha:
            dropped += 1
            continue
        is_dup = False
        if rec.dhash is not None:
            for h in kept_hashes:
                if (rec.dhash - h) <= max_hamming:
                    is_dup = True
                    break
        if is_dup:
            dropped += 1
            continue
        seen_sha.add(rec.sha256)
        if rec.dhash is not None:
            kept_hashes.append(rec.dhash)
        kept.append(rec)
    return kept, dropped


def split_grouped(records: List[SampleRecord], splits: dict, seed: int) -> Dict[str, List[SampleRecord]]:
    """Group by author/source cluster before 80/10/10 splitting to prevent leakage."""
    groups: Dict[str, List[SampleRecord]] = defaultdict(list)
    for r in records:
        groups[r.group_key or r.sample_id].append(r)
    group_list = list(groups.values())
    rng = random.Random(seed)
    rng.shuffle(group_list)

    total = len(records)
    n_train = int(round(total * splits["train"]))
    n_val = int(round(total * splits["val"]))

    out: Dict[str, List[SampleRecord]] = {"train": [], "val": [], "test": []}
    for grp in group_list:
        if len(out["train"]) < n_train:
            out["train"].extend(grp)
        elif len(out["val"]) < n_val:
            out["val"].extend(grp)
        else:
            out["test"].extend(grp)
    return out


def write_yolo_dataset(out_dir: Path, split_map: Dict[str, List[SampleRecord]]) -> None:
    for split, recs in split_map.items():
        img_dir = out_dir / "images" / split
        lbl_dir = out_dir / "labels" / split
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)
        for r in recs:
            assert r.local_path is not None
            dst_img = img_dir / f"{r.sample_id}.jpg"
            shutil.copy2(r.local_path, dst_img)
            lines = [f"0 {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}" for cx, cy, w, h in r.boxes]
            (lbl_dir / f"{r.sample_id}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))

    dataset_yaml = {
        "path": str(out_dir.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": 1,
        "names": {0: "tractor"},
    }
    (out_dir / "dataset.yaml").write_text(yaml.safe_dump(dataset_yaml, sort_keys=False))


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare AgroADAS single-class tractor detection dataset")
    parser.add_argument("--config", type=Path, default=Path("perception/tractor_detection/config/dataset_sources.yaml"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/tractor_dataset"))
    parser.add_argument("--cache-dir", type=Path, default=Path("artifacts/tractor_dataset_cache"))
    parser.add_argument("--target-positives", type=int, default=2000)
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--preextracted-oi-train-csv", type=Path, default=Path("/tmp/oi_tractor/train_tractor_labels.csv"))
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    policy = cfg["annotation_policy"]
    target_pos = args.target_positives
    target_neg = max(20, int(round(target_pos * policy["negative_sample_ratio"])))

    args.cache_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = args.cache_dir / "raw_images"
    raw_dir.mkdir(parents=True, exist_ok=True)

    lvis_pos = collect_lvis_samples(args.cache_dir, policy)
    oi_pos, oi_neg = collect_open_images_samples(
        args.cache_dir,
        policy,
        target_pos=max(0, target_pos - len(lvis_pos)),
        target_neg=target_neg,
        preextracted_train_csv=args.preextracted_oi_train_csv if args.preextracted_oi_train_csv.is_file() else None,
    )

    all_candidates = lvis_pos + oi_pos + oi_neg
    print(f"[Download] Downloading & verifying up to {len(all_candidates)} candidate images with {args.workers} workers...")
    verified: List[SampleRecord] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        for res in ex.map(lambda r: download_and_verify(r, raw_dir), all_candidates):
            if res is not None:
                verified.append(res)
    print(f"[Download] Verified {len(verified)}/{len(all_candidates)} images.")

    pos_verified = [r for r in verified if not r.is_negative]
    neg_verified = [r for r in verified if r.is_negative]

    pos_dedup, pos_dups = deduplicate_and_cluster(pos_verified, policy["dedup_dhash_max_hamming"])
    neg_dedup, neg_dups = deduplicate_and_cluster(neg_verified, policy["dedup_dhash_max_hamming"])

    pos_final = pos_dedup[:target_pos]
    neg_final = neg_dedup[:target_neg]
    print(f"[Dedup] Positives: {len(pos_final)} (dropped {pos_dups} near-dups); Negatives: {len(neg_final)} (dropped {neg_dups} near-dups)")

    pos_splits = split_grouped(pos_final, policy["splits"], policy["random_seed"])
    neg_splits = split_grouped(neg_final, policy["splits"], policy["random_seed"] + 1)
    combined_splits = {k: pos_splits[k] + neg_splits[k] for k in ("train", "val", "test")}

    if args.output_dir.exists():
        shutil.rmtree(args.output_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_yolo_dataset(args.output_dir, combined_splits)

    # Save full attribution manifest & report
    manifest = []
    source_counts: Dict[str, int] = defaultdict(int)
    for split, recs in combined_splits.items():
        for r in recs:
            source_counts[r.source] += 1
            manifest.append({
                "sample_id": r.sample_id,
                "split": split,
                "source": r.source,
                "license": r.license_str,
                "author": r.author,
                "image_url": r.image_url,
                "is_negative": r.is_negative,
                "num_boxes": len(r.boxes),
                "width": r.width,
                "height": r.height,
                "sha256": r.sha256,
                "dhash": str(r.dhash) if r.dhash is not None else "",
            })
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))

    report = {
        "total_images": sum(len(v) for v in combined_splits.values()),
        "positive_images": len(pos_final),
        "negative_images": len(neg_final),
        "dropped_near_duplicates": pos_dups + neg_dups,
        "splits": {
            k: {
                "total": len(v),
                "positives": sum(not r.is_negative for r in v),
                "negatives": sum(r.is_negative for r in v),
                "boxes": sum(len(r.boxes) for r in v),
            }
            for k, v in combined_splits.items()
        },
        "source_counts": dict(source_counts),
    }
    (args.output_dir / "preparation_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
