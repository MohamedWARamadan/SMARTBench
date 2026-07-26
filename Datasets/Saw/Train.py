from pathlib import Path
from ultralytics import YOLO
import zipfile
import shutil
import random
import yaml
import traceback

# ==========================================================
# ROOT - SAW FOLDER
# ==========================================================

ROOT = Path(
    r"D:\UNI\OTH PhD\2026\4. Computer Vision\Cybercraft Archive Gruppe Coding 3\Cybercraft Archive Gruppe Coding\Step1 Labeling\SAW"
)

# ==========================================================
# SAW DATA FOLDERS
# ==========================================================

SAW_IMAGES = ROOT / "BilderSäge"
SAW_LABELS = ROOT / "BilderSäge_Lables"

IMAGE_DIRS = [SAW_IMAGES]
LABEL_DIRS = [SAW_LABELS]

ALLOWED_DIRS = [
    SAW_IMAGES,
    SAW_LABELS
]

# ==========================================================
# MAIN
# ==========================================================

try:
    print("=" * 80)
    print("STARTING SAW TRAINING")
    print("=" * 80)

    # ======================================================
    # CHECK FOLDERS
    # ======================================================

    for folder in ALLOWED_DIRS:
        print("Checking:", folder)

        if not folder.exists():
            raise Exception(f"Folder not found:\n{folder}")

    # ======================================================
    # EXTRACT ZIP FILES IF FOUND
    # ======================================================

    print("\nExtracting ZIP files if found...\n")

    for folder in ALLOWED_DIRS:
        for zip_file in folder.rglob("*.zip"):

            extract_to = zip_file.parent / zip_file.stem

            if extract_to.exists():
                print("Already extracted:", zip_file.name)
                continue

            print("Extracting:", zip_file.name)

            with zipfile.ZipFile(zip_file, "r") as z:
                z.extractall(extract_to)

    # ======================================================
    # COLLECT DATA
    # ======================================================

    IMG_EXT = [
        ".jpg", ".jpeg", ".png", ".bmp",
        ".JPG", ".JPEG", ".PNG", ".BMP"
    ]

    samples = []

    print("\nScanning SAW dataset...\n")

    for img_dir, lbl_dir in zip(IMAGE_DIRS, LABEL_DIRS):

        print("IMAGE DIR :", img_dir)
        print("LABEL DIR :", lbl_dir)

        image_files = []

        for ext in IMG_EXT:
            image_files.extend(list(img_dir.rglob(f"*{ext}")))

        image_files = list(set(image_files))

        print("Images found =", len(image_files))

        matched = 0
        not_matched = 0

        for img in image_files:

            labels = list(lbl_dir.rglob(img.stem + ".txt"))

            if len(labels) > 0:
                samples.append((img, labels[0]))
                matched += 1
            else:
                not_matched += 1

        print("Matched labels =", matched)
        print("Missing labels =", not_matched)

    print("\nTOTAL SAMPLES =", len(samples))

    if len(samples) == 0:
        raise Exception("NO TRAINING DATA FOUND. Check image names and label names.")

    # ======================================================
    # SHUFFLE AND SPLIT
    # ======================================================

    random.shuffle(samples)

    split = int(len(samples) * 0.9)

    train_data = samples[:split]
    val_data = samples[split:]

    print("\nTrain =", len(train_data))
    print("Val   =", len(val_data))

    # ======================================================
    # CREATE YOLO DATASET
    # ======================================================

    DATASET = ROOT / "YOLO_READY_SAW"

    if DATASET.exists():
        shutil.rmtree(DATASET)

    TRAIN_IMG = DATASET / "images" / "train"
    VAL_IMG = DATASET / "images" / "val"

    TRAIN_LBL = DATASET / "labels" / "train"
    VAL_LBL = DATASET / "labels" / "val"

    TRAIN_IMG.mkdir(parents=True, exist_ok=True)
    VAL_IMG.mkdir(parents=True, exist_ok=True)

    TRAIN_LBL.mkdir(parents=True, exist_ok=True)
    VAL_LBL.mkdir(parents=True, exist_ok=True)

    # ======================================================
    # SAFE COPY FUNCTION
    # ======================================================

    def safe_copy_dataset(data, img_folder, lbl_folder, prefix):

        for idx, (img, lbl) in enumerate(data):

            unique_name = f"{prefix}_{idx:06d}_{img.parent.name}_{img.stem}"

            img_dst = img_folder / (unique_name + img.suffix.lower())
            lbl_dst = lbl_folder / (unique_name + ".txt")

            shutil.copy2(img, img_dst)
            shutil.copy2(lbl, lbl_dst)

    print("\nCopying Train...")
    safe_copy_dataset(train_data, TRAIN_IMG, TRAIN_LBL, "train")

    print("Copying Validation...")
    safe_copy_dataset(val_data, VAL_IMG, VAL_LBL, "val")

    # ======================================================
    # VERIFY DATASET
    # ======================================================

    train_imgs = len(list(TRAIN_IMG.glob("*.*")))
    train_lbls = len(list(TRAIN_LBL.glob("*.txt")))

    val_imgs = len(list(VAL_IMG.glob("*.*")))
    val_lbls = len(list(VAL_LBL.glob("*.txt")))

    print("\n======================")
    print("TRAIN IMAGES =", train_imgs)
    print("TRAIN LABELS =", train_lbls)
    print("VAL IMAGES   =", val_imgs)
    print("VAL LABELS   =", val_lbls)
    print("======================")

    if train_imgs != train_lbls:
        raise Exception("Train mismatch: images and labels are not equal")

    if val_imgs != val_lbls:
        raise Exception("Val mismatch: images and labels are not equal")

    # ======================================================
    # DETECT CLASSES FROM LABEL FILES
    # ======================================================

    classes = set()

    for _, lbl in samples:

        with open(lbl, "r", encoding="utf-8", errors="ignore") as f:

            for line in f:

                line = line.strip()

                if len(line) == 0:
                    continue

                cls = int(line.split()[0])
                classes.add(cls)

    classes = sorted(list(classes))

    print("\nClasses detected =", classes)

    names = {}

    for c in classes:
        names[c] = f"saw_class_{c}"

    # ======================================================
    # CREATE YAML FILE
    # ======================================================

    yaml_file = DATASET / "data.yaml"

    yaml_content = {
        "path": str(DATASET),
        "train": "images/train",
        "val": "images/val",
        "names": names
    }

    with open(yaml_file, "w", encoding="utf-8") as f:
        yaml.dump(yaml_content, f, sort_keys=False, allow_unicode=True)

    print("\nYAML CREATED:")
    print(yaml_file)

    # ======================================================
    # YOLO MODEL
    # ======================================================

    MODEL_PATH = ROOT / "yolov8n.pt"

    print("\nMODEL PATH:")
    print(MODEL_PATH)

    if not MODEL_PATH.exists():
        raise Exception(
            "yolov8n.pt not found.\n"
            "Put yolov8n.pt inside this folder:\n"
            f"{ROOT}"
        )

    model = YOLO(str(MODEL_PATH))

    # ======================================================
    # TRAIN
    # ======================================================

    model.train(
        data=str(yaml_file),
        epochs=100,
        imgsz=640,
        batch=8,
        workers=0,
        cache=False,
        device="cpu",
        project=str(ROOT / "training_results"),
        name="Cybercraft_SAW_Model"
    )

    print("\nTRAINING FINISHED SUCCESSFULLY")

except Exception:

    print("\n")
    print("=" * 80)
    print("ERROR")
    print("=" * 80)

    traceback.print_exc()

input("\nPress Enter to exit...")