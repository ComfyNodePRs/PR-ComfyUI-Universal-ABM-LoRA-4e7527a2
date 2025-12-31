from .nodes import LoadUniversalABMLora

NODE_CLASS_MAPPINGS = {
    "LoadUniversalABMLora": LoadUniversalABMLora
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "LoadUniversalABMLora": "Load Universal ABM LoRA (EffiLoRA)"
}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]