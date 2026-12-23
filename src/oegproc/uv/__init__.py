"""Single-UV atlas chart partitioning and runtime O(2) 3D seam correspondence."""
from .partition import Partition, partition, repeat_rasterize
from .seam_surface import edge_samples

__all__ = ["Partition", "partition", "repeat_rasterize", "edge_samples"]
