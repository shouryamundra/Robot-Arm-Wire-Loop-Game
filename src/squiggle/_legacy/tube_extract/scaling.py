"""Scale the length settings of a method's config to the donut's size (see Donut.scale)."""
from dataclasses import replace


def scaled(cfg, scale: float, *length_fields: str):
    """A copy of the config dataclass with the named fields (lengths in metres, or tuples of lengths) multiplied by `scale`.
    Settings that describe the sensor (noise, plane fit tolerance) or counts and angles are deliberately not scaled."""
    if scale == 1.0:
        return cfg
    out = {}
    for name in length_fields:
        value = getattr(cfg, name)
        out[name] = tuple(v * scale for v in value) if isinstance(value, tuple) else value * scale
    return replace(cfg, **out)
