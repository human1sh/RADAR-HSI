"""Space -> Air -> Sea Interdiction Tasking & Multi-Sensor Fusion package."""
from .asset_router import (
    AssetProfile,
    lawnmower_baseline,
    load_generic_assets,
    plan_air_scout_route,
    plan_sea_handoff,
    score_voi,
)
from .corridor_context import annotate_corridors, haversine_km, load_corridors
from .env_context import assess_environment
from .store import FusionStore
from .tasking_packet import (
    MAX_PACKET_BYTES,
    build_tasking_packet,
    compute_drift_ellipse,
    to_cot_xml,
)

__all__ = [
    "AssetProfile",
    "FusionStore",
    "MAX_PACKET_BYTES",
    "annotate_corridors",
    "assess_environment",
    "build_tasking_packet",
    "compute_drift_ellipse",
    "haversine_km",
    "lawnmower_baseline",
    "load_corridors",
    "load_generic_assets",
    "plan_air_scout_route",
    "plan_sea_handoff",
    "score_voi",
    "to_cot_xml",
]
