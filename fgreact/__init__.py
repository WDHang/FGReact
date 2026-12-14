"""Functional-group reaction representations."""

__version__ = "0.1.0"


def __getattr__(name):
    if name == "FGReact":
        from .inference import FGReact
        return FGReact
    if name == "load_pretrained_model":
        from .inference import load_pretrained_model
        return load_pretrained_model
    if name == "fragment_reaction":
        from .fragmentation import fragment_reaction
        return fragment_reaction
    raise AttributeError(name)
