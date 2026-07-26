from pathlib import Path
from ultralytics import YOLO
import zipfile
import shutil
import random
import yaml
import traceback
import time
import sys

# ==========================================================
# ROOT
# ==========================================================

ROOT = Path(
    r"D:\UNI\OTH PhD\2026\4. Computer Vision\Cybercraft Archive Gruppe Coding 3\Cybercraft Archive Gruppe Coding\Step1 Labeling"
)

# ==========================================================
# DATASET SOURCES  (image_dir, label_dir, friendly_name)
# Add or remove entries here to include/exclude categories
# ==========================================================

SOURCES = [
    (
        ROOT / "BilderAkku_u_Bit",
        ROOT / "BilderAkku_u_Bit_Lables",
        "Bit"
    ),
    (
        ROOT / "BilderAkku_u_Bohrer",
        ROOT / "BilderAkku_u_Bohrer_Lables",
        "Bohrer"
    ),
    (
        ROOT / "M" / "PHOTOS",       # <-- NEW: M category images
        ROOT / "M" / "labels",       # <-- NEW: M category labels
        "M"
    ),
]

# ==========================================================
# SETTINGS
# ==========================================================

TRAIN_SPLIT    = 0.9          # 90% train / 10% val
RANDOM_SEED    = 42           # reproducible shuffles
DATASET_NAME   = "YOLO_READY_DATASET"
MODEL_NAME     = "Cybercraft_Akku_Bit_Bohrer_M_Model"
MODEL_PT       = ROOT / "yolov8n.pt"
EPOCHS         = 100
IMG_SIZE       = 640
BATCH_SIZE     = 8
DEVICE         = "cpu"        # change to 0 for GPU

IMG_EXT = {
    ".jpg", ".jpeg", ".png", ".bmp",
    ".JPG", ".JPEG", ".PNG", ".BMP",
}

# ==========================================================
# HELPERS
# ==========================================================

def section(title: str) -> None:
    print()
    print("=" * 80)
    print(f"  {title}")
    print("=" * 80)


def info(msg: str) -> None:
    print(f"  [INFO]  {msg}")


def warn(msg: str) -> None:
    print(f"  [WARN]  {msg}")


def ok(msg: str) -> None:
    print(f"  [ OK ]  {msg}")


def fail(msg: str) -> None:
    print(f"  [FAIL]  {msg}")


def check_folder(path: Path) -> bool:
    """Return True if folder exists, print result."""
    if path.exists():
        ok(f"Found   -> {path}")
        return True
    fail(f"Missing -> {path}")
    return False


def extract_zips(folder: Path) -> None:
    """Recursively extract any .zip files found in folder."""
    for zip_file in folder.rglob("*.zip"):
        extract_to = zip_file.parent / zip_file.stem
        if extract_to.exists():
            info(f"Already extracted: {zip_file.name}")
            continue
        info(f"Extracting: {zip_file.name}")
        with zipfile.ZipFile(zip_file, "r") as z:
            z.extractall(extract_to)
        ok(f"Extracted to: {extract_to.name}")


def collect_images(img_dir: Path) -> list[Path]:
    """Return all image files found recursively in img_dir."""
    found = []
    for ext in IMG_EXT:
        found.extend(img_dir.rglob(f"*{ext}"))
    return list(set(found))


def match_labels(
    image_files: list[Path],
    lbl_dir: Path,
) -> list[tuple[Path, Path]]:
    """Return (image, label) pairs where a matching .txt exists."""
    pairs = []
    for img in image_files:
        matches = list(lbl_dir.rglob(img.stem + ".txt"))
        if matches:
            pairs.append((img, matches[0]))
    return pairs


def safe_copy(
    data: list[tuple[Path, Path]],
    img_folder: Path,
    lbl_folder: Path,
    prefix: str,
) -> int:
    """
    Copy image+label pairs with collision-safe unique filenames.
    Returns the number of files copied.
    """
    copied = 0
    for idx, (img, lbl) in enumerate(data):
        unique = f"{prefix}_{idx:06d}_{img.parent.name}_{img.stem}"
        img_dst = img_folder / (unique + img.suffix.lower())
        lbl_dst = lbl_folder / (unique + ".txt")
        shutil.copy2(img, img_dst)
        shutil.copy2(lbl, lbl_dst)
        copied += 1
    return copied


def verify_counts(
    img_folder: Path,
    lbl_folder: Path,
    split_name: str,
) -> None:
    """Raise if image / label counts don't match."""
    n_img = len(list(img_folder.glob("*.*")))
    n_lbl = len(list(lbl_folder.glob("*.txt")))
    info(f"{split_name:5s} images : {n_img}")
    info(f"{split_name:5s} labels : {n_lbl}")
    if n_img != n_lbl:
        raise RuntimeError(
            f"{split_name} count mismatch: "
            f"{n_img} images vs {n_lbl} labels"
        )
    ok(f"{split_name} counts match ({n_img})")


def detect_classes(samples: list[tuple[Path, Path]]) -> dict[int, str]:
    """
    Scan all label files and return a {class_id: name} dict.
    Class names stay as 'class_N' unless you edit CLASS_NAMES below.
    """
    CLASS_NAMES = {
        # 0: "Akku",
        # 1: "Bit",
        # 2: "Bohrer",
        # 3: "M",
        # Fill in your real class names here if you know them.
    }

    ids: set[int] = set()
    for _, lbl in samples:
        try:
            with open(lbl, "r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        ids.add(int(line.split()[0]))
        except Exception as exc:
            warn(f"Could not read label {lbl.name}: {exc}")

    names: dict[int, str] = {}
    for c in sorted(ids):
        names[c] = CLASS_NAMES.get(c, f"class_{c}")
    return names


# ==========================================================
# MAIN
# ==========================================================

def main() -> None:

    t_start = time.time()

    section("CYBERCRAFT YOLO TRAINING PIPELINE")
    info(f"ROOT : {ROOT}")
    info(f"Model: {MODEL_PT.name}")

    # ======================================================
    # 1. CHECK ALL SOURCE FOLDERS
    # ======================================================

    section("1 / 7  CHECKING FOLDERS")

    all_folders: list[Path] = []
    for img_dir, lbl_dir, name in SOURCES:
        all_folders.extend([img_dir, lbl_dir])

    missing = [f for f in all_folders if not check_folder(f)]
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} folder(s) not found. "
            "Fix paths in SOURCES before continuing."
        )

    # ======================================================
    # 2. EXTRACT ZIP FILES
    # ======================================================

    section("2 / 7  EXTRACTING ZIP FILES")

    for folder in all_folders:
        extract_zips(folder)

    ok("ZIP extraction complete")

    # ======================================================
    # 3. COLLECT & MATCH SAMPLES
    # ======================================================

    section("3 / 7  SCANNING DATASET")

    all_samples: list[tuple[Path, Path]] = []

    for img_dir, lbl_dir, name in SOURCES:
        info(f"--- Source: {name} ---")
        images = collect_images(img_dir)
        info(f"Images found : {len(images)}")
        pairs  = match_labels(images, lbl_dir)
        info(f"Matched pairs: {len(pairs)}")
        unmatched = len(images) - len(pairs)
        if unmatched:
            warn(f"{unmatched} images have NO matching label (skipped)")
        all_samples.extend(pairs)

    info(f"")
    info(f"TOTAL MATCHED SAMPLES = {len(all_samples)}")

    if not all_samples:
        raise RuntimeError(
            "NO TRAINING DATA FOUND. "
            "Check that images and labels are in the right folders."
        )

    # ======================================================
    # 4. SPLIT TRAIN / VAL
    # ======================================================

    section("4 / 7  SPLITTING TRAIN / VAL")

    random.seed(RANDOM_SEED)
    random.shuffle(all_samples)

    split_idx  = int(len(all_samples) * TRAIN_SPLIT)
    train_data = all_samples[:split_idx]
    val_data   = all_samples[split_idx:]

    info(f"Train  : {len(train_data)} samples ({TRAIN_SPLIT*100:.0f}%)")
    info(f"Val    : {len(val_data)} samples ({(1-TRAIN_SPLIT)*100:.0f}%)")

    if not val_data:
        raise RuntimeError(
            "Validation set is empty. "
            "Add more samples or reduce TRAIN_SPLIT."
        )

    # ======================================================
    # 5. BUILD DATASET FOLDER STRUCTURE
    # ======================================================

    section("5 / 7  BUILDING DATASET")

    DATASET  = ROOT / DATASET_NAME
    TRAIN_IMG = DATASET / "images" / "train"
    VAL_IMG   = DATASET / "images" / "val"
    TRAIN_LBL = DATASET / "labels" / "train"
    VAL_LBL   = DATASET / "labels" / "val"

    if DATASET.exists():
        info("Removing old dataset folder...")
        shutil.rmtree(DATASET)

    for d in [TRAIN_IMG, VAL_IMG, TRAIN_LBL, VAL_LBL]:
        d.mkdir(parents=True)

    info("Copying train split...")
    n_train = safe_copy(train_data, TRAIN_IMG, TRAIN_LBL, "train")
    info(f"Copied {n_train} train pairs")

    info("Copying val split...")
    n_val = safe_copy(val_data, VAL_IMG, VAL_LBL, "val")
    info(f"Copied {n_val} val pairs")

    print()
    verify_counts(TRAIN_IMG, TRAIN_LBL, "Train")
    verify_counts(VAL_IMG,   VAL_LBL,   "Val")

    # ======================================================
    # 6. BUILD YAML
    # ======================================================

    section("6 / 7  CREATING YAML")

    names = detect_classes(all_samples)
    info(f"Detected classes: {names}")

    yaml_content = {
        "path"  : str(DATASET),
        "train" : "images/train",
        "val"   : "images/val",
        "nc"    : len(names),
        "names" : names,
    }

    yaml_file = DATASET / "data.yaml"
    with open(yaml_file, "w", encoding="utf-8") as f:
        yaml.dump(yaml_content, f, sort_keys=False, allow_unicode=True)

    ok(f"YAML written -> {yaml_file}")

    # Print YAML to console for a quick sanity check
    print()
    with open(yaml_file, "r", encoding="utf-8") as f:
        print(f.read())

    # ======================================================
    # 7. TRAIN
    # ======================================================

    section("7 / 7  TRAINING")

    if not MODEL_PT.exists():
        raise FileNotFoundError(
            f"Model weights not found: {MODEL_PT}\n"
            "Download yolov8n.pt from https://github.com/ultralytics/assets/releases"
        )

    info(f"Loading model : {MODEL_PT}")
    model = YOLO(str(MODEL_PT))

    info(f"Epochs        : {EPOCHS}")
    info(f"Image size    : {IMG_SIZE}")
    info(f"Batch size    : {BATCH_SIZE}")
    info(f"Device        : {DEVICE}")
    info(f"Output name   : {MODEL_NAME}")
    print()

    results = model.train(
        data      = str(yaml_file),
        epochs    = EPOCHS,
        imgsz     = IMG_SIZE,
        batch     = BATCH_SIZE,
        workers   = 0,
        cache     = False,
        device    = DEVICE,
        project   = str(ROOT / "training_results"),
        name      = MODEL_NAME,
        exist_ok  = True,           # overwrite previous run safely
        verbose   = True,
    )

    elapsed = time.time() - t_start
    section("TRAINING COMPLETE")
    ok(f"Total time : {elapsed/60:.1f} min")
    ok(f"Results    : {ROOT / 'training_results' / MODEL_NAME}")


# ==========================================================
# ENTRY POINT
# ==========================================================

if __name__ == "__main__":
    try:
        main()
    except Exception:
        print()
        print("=" * 80)
        print("  FATAL ERROR")
        print("=" * 80)
        traceback.print_exc()
        sys.exit(1)
    finally:
        input("\nPress Enter to exit...")