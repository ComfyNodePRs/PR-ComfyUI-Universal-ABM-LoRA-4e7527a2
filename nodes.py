import os
import copy
import torch
import folder_paths
from safetensors.torch import load_file, safe_open
from .null_universal_network import NullUniversalNetwork

class NullUniversalLoRALoader:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "model": ("MODEL",),
                "clip": ("CLIP",),
                "lora_name": (folder_paths.get_filename_list("loras"),),
                "strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 10.0, "step": 0.01}),
                "basis_file_path": ("STRING", {"default": "universal_lora_64_all.safetensors", "multiline": False}),
            }
        }

    RETURN_TYPES = ("MODEL", "CLIP")
    FUNCTION = "load_lora"
    CATEGORY = "loaders"

    def load_lora(self, model, clip, lora_name, strength, basis_file_path):
        lora_path = folder_paths.get_full_path("loras", lora_name)
        if not lora_path:
            raise FileNotFoundError(f"LoRA file not found: {lora_name}")

        # Check Basis Path
        if not os.path.exists(basis_file_path):
            # Try finding in loras folder if relative path provided
            potential_path = folder_paths.get_full_path("loras", basis_file_path)
            if potential_path and os.path.exists(potential_path):
                basis_file_path = potential_path
            else:
                 # Try finding in models folder
                potential_path = os.path.join(folder_paths.models_dir, basis_file_path)
                if os.path.exists(potential_path):
                    basis_file_path = potential_path
                else:
                    raise FileNotFoundError(f"Basis file not found: {basis_file_path}. Please provide full path or place in loras/models folder.")

        print(f"[NullUniversalLoRA] Loading LoRA: {lora_name}")
        print(f"[NullUniversalLoRA] Basis: {basis_file_path}")

        # Load Metadata
        metadata = {}
        with safe_open(lora_path, framework="pt", device="cpu") as f:
            metadata = f.metadata()
        
        if metadata is None: metadata = {}
        
        # Parse Settings from Metadata or Defaults
        network_dim = int(metadata.get("network_dim", 32))
        use_dora = metadata.get("use_dora", "false").lower() == "true"
        enable_effilora = metadata.get("effilora", "false").lower() == "true"
        num_experts = int(metadata.get("num_experts", 4))
        
        print(f"[NullUniversalLoRA] Detected Settings: Dim={network_dim}, DoRA={use_dora}, EffiLoRA={enable_effilora}, Experts={num_experts}")

        # Clone Model (Shallow Copy of Wrapper)
        # We use a wrapper to apply the LoRA dynamically during inference, so we don't need to deepcopy the UNet.
        new_model = model.clone()
        
        # Initialize Network
        # Target the shared diffusion_model (UNet)
        unet = new_model.model.diffusion_model
        
        network = NullUniversalNetwork(
            unet,
            multiplier=strength,
            use_dora=use_dora,
            enable_effilora=enable_effilora,
            num_experts=num_experts
        )

        # Load Weights and Basis
        network.load_basis_and_init(
            basis_path=basis_file_path,
            weights_path=lora_path,
            total_rank=network_dim,
            storage_dtype=torch.float16 if torch.cuda.is_available() else torch.float32 
        )

        # Attach network reference to model to prevent GC
        new_model.null_universal_network = network

        # Define Wrapper to Apply/Restore LoRA during Inference
        def unet_wrapper(apply_model, kwargs):
            # Apply patches (Method Overriding)
            network.apply_to()
            try:
                # Execute original model
                input_x = kwargs["input"]
                timestep = kwargs["timestep"]
                c = kwargs["c"]
                return apply_model(input_x, timestep, **c)
            finally:
                # Restore patches (Revert Method Overriding)
                # This ensures the model remains clean for other nodes/runs
                network.restore()

        new_model.set_model_unet_function_wrapper(unet_wrapper)

        return (new_model, clip)

NODE_CLASS_MAPPINGS = {
    "NullUniversalLoRALoader": NullUniversalLoRALoader
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "NullUniversalLoRALoader": "Null Universal LoRA Loader"
}
