"""Training, evaluasi, dan inferensi YOLOv8 Nano untuk dataset rambu."""

from datetime import datetime, timezone
from pathlib import Path
from shutil import copy2


def _photo_augmentations(probability: float = 0.10):
    """Pilih maksimal satu augmentasi foto ringan per gambar training."""
    if not 0.0 <= probability <= 1.0:
        raise ValueError("Probabilitas augmentasi harus berada pada rentang 0 sampai 1.")

    try:
        import albumentations as A
    except ImportError as exc:
        raise RuntimeError(
            "Augmentasi foto memerlukan Albumentations >=1.4.22. "
            "Pasang pada kernel analitika-perkotaan dengan: "
            "python -m pip install 'albumentations>=1.4.22,<3'"
        ) from exc

    try:
        choices = [
            A.GaussNoise(std_range=(0.01, 0.03), p=1.0),
            A.Blur(blur_limit=3, p=1.0),
            A.RandomBrightnessContrast(
                brightness_limit=0.10,
                contrast_limit=0.10,
                p=1.0,
            ),
        ]
        return [A.OneOf(choices, p=probability)]
    except TypeError as exc:
        raise RuntimeError(
            "Versi Albumentations tidak mendukung parameter augmentasi ini. "
            "Gunakan Albumentations >=1.4.22."
        ) from exc


def _load_yolo():
    """Muat YOLO dan jelaskan cara memasang paket pada kernel yang aktif."""
    try:
        from ultralytics import YOLO
    except ModuleNotFoundError as exc:
        if exc.name != "ultralytics":
            raise
        raise RuntimeError(
            "Paket Ultralytics tidak terlihat pada kernel aktif. "
            "Pasang dengan `%pip install ultralytics==8.3.245`, "
            "lalu restart kernel dan jalankan ulang notebook."
        ) from exc
    return YOLO


def gpu_summary() -> str:
    """Periksa CUDA dan tampilkan informasi kernel yang dipakai."""
    import torch
    import ultralytics

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA tidak tersedia. Pilih kernel Colab dengan GPU lalu jalankan ulang.")

    gpu = torch.cuda.get_device_properties(0)
    return (
        f"GPU: {gpu.name} | VRAM: {gpu.total_memory / 2**30:.1f} GiB\n"
        f"PyTorch: {torch.__version__} | Ultralytics: {ultralytics.__version__}"
    )


def train_yolov8n(
    data_yaml: Path,
    *,
    runs_root: Path,
    smoke: bool = False,
    device: str | int = 0,
    epochs: int = 50,
    imgsz: int = 640,
    batch: int = 16,
    workers: int = 2,
    seed: int = 42,
    photo_aug_probability: float = 0.10,
) -> Path:
    """Latih model dari bobot bawaan dan kembalikan path best.pt."""
    YOLO = _load_yolo()

    mode = "smoke" if smoke else "full"
    run_name = f"yolov8n_{mode}_{datetime.now(timezone.utc):%Y%m%d_%H%M%S_%f}"
    model = YOLO("yolov8n.pt")
    model.train(
        data=str(data_yaml),
        device=device,
        epochs=1 if smoke else epochs,
        imgsz=imgsz,
        batch=batch,
        workers=workers,
        amp=device != "cpu",
        cache=False,
        seed=seed,
        deterministic=True,
        patience=15,
        fliplr=0.0,
        flipud=0.0,
        hsv_v=0.25,
        augmentations=_photo_augmentations(photo_aug_probability),
        close_mosaic=0 if smoke else 10,
        fraction=0.05 if smoke else 1.0,
        project=str(runs_root),
        name=run_name,
        plots=not smoke,
    )

    run_dir = Path(model.trainer.save_dir)
    best_weights = run_dir / "weights" / "best.pt"
    if not best_weights.is_file():
        raise FileNotFoundError(f"Checkpoint terbaik tidak ditemukan di {best_weights}")

    copy2(data_yaml.parent / "split_manifest.csv", run_dir / "split_manifest.csv")
    return best_weights


def evaluate_test(
    weights: Path,
    data_yaml: Path,
    *,
    device: str | int = 0,
    imgsz: int = 640,
    batch: int = 16,
    workers: int = 2,
) -> dict[str, float]:
    """Evaluasi checkpoint pada split test dan simpan grafik di folder run."""
    YOLO = _load_yolo()

    metrics = YOLO(str(weights)).val(
        data=str(data_yaml), split="test", device=device,
        imgsz=imgsz, batch=batch, workers=workers,
        project=str(weights.parents[1]), name="test", plots=True,
    )
    return {
        "Precision": metrics.box.mp,
        "Recall": metrics.box.mr,
        "mAP50": metrics.box.map50,
        "mAP50-95": metrics.box.map,
    }


def predict_image(
    weights: Path,
    image_path: Path,
    *,
    device: str | int = 0,
    imgsz: int = 640,
    confidence: float = 0.25,
):
    """Kembalikan gambar RGB dengan bounding box prediksi."""
    from PIL import Image
    YOLO = _load_yolo()

    prediction, = YOLO(str(weights)).predict(
        str(image_path), device=device, imgsz=imgsz, conf=confidence, verbose=False,
    )
    overlay = Image.fromarray(prediction.plot()[:, :, ::-1])
    overlay.thumbnail((640, 640))
    return overlay
