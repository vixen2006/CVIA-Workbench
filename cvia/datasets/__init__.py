"""Dataset adapters: COCO and YOLO submissions -> format-neutral :class:`cvia.core.dataset_model.Dataset`,
plus safe ingestion of uploaded ZIP archives."""

from cvia.datasets.loader import detect_format, load_collection, load_image_folder  # noqa: F401
from cvia.datasets.upload import DatasetUploadError, ingest_image_zip, ingest_zip  # noqa: F401
