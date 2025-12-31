import torch
import torch.nn as nn
import torch.nn.functional as F
import os
import folder_paths
import comfy.sd
import comfy.utils
from safetensors.torch import load_file
import logging
import re

logger = logging.getLogger(__name__)

# ==========================================
# Helper Functions
# ==========================================

def compute_null_space_basis(weight, rank, device="cpu"):
    """
    Null-Space SVD Calculation with robust error handling.
    """
    is_conv = weight.dim() == 4
    if is_conv:
        out_ch, in_ch, k1, k2 = weight.shape
        w_flat = weight.reshape(out_ch, -1)
    else:
        w_flat = weight
        out_ch, in_ch = w_flat.shape

    # 1. Check for non-finite values (NaN/Inf)
    if not torch.isfinite(w_flat).all():
        # print(f"Warning: Non-finite values detected in weight. SVD skipped.")
        return torch.zeros(out_ch, rank, device=device), torch.zeros(rank, in_ch, device=device)

    # 2. Try SVD with fallbacks
    # Attempt list: (dtype, driver)
    # 'gesvd' is generally more stable than 'gesdd' (default) for ill-conditioned matrices
    attempts = [
        (torch.float32, 'gesdd'), # Default, fast
        (torch.float64, 'gesdd'), # Higher precision
        (torch.float32, 'gesvd'), # More stable driver
        (torch.float64, 'gesvd'), # Maximum stability
    ]

    for dtype, driver in attempts:
        try:
            # Move to CPU for stability (SVD on GPU can be flaky for some driver versions)
            # We use the requested device context if it's CPU, otherwise forcing CPU is safer for SVD
            w_calc = w_flat.to("cpu", dtype=dtype)
            
            try:
                U, S, Vh = torch.linalg.svd(w_calc, full_matrices=False, driver=driver)
            except TypeError:
                # Older pytorch might not support driver arg
                U, S, Vh = torch.linalg.svd(w_calc, full_matrices=False)
            
            # Success
            actual_rank = min(rank, U.shape[1], Vh.shape[0])
            u_null = U[:, -actual_rank:].to(device=device, dtype=torch.float32)
            v_null = Vh[-actual_rank:, :].to(device=device, dtype=torch.float32)
            
            # Handle Conv reshape if needed for V_null? 
            # No, logic below expects [Rank, In] for V and [Out, Rank] for U
            return u_null, v_null

        except Exception:
            continue

    # 3. Fallback: Return Zeros (Disable Null Space for this layer)
    print(f"Warning: SVD failed to converge for layer shape {weight.shape}. Null Space effect disabled for this layer.")
    return torch.zeros(out_ch, rank, device=device), torch.zeros(rank, in_ch, device=device)

def normalize_key(key):
    """
    Normalize keys for robust matching.
    """
    # 0. Remove .weight suffix if present
    if key.endswith(".weight"):
        key = key[:-7]

    # 1. Standardize separators
    k = key.replace("_", ".")
    
    # 2. Remove common prefixes
    prefixes = [
        "lora.unet.", "unet.", "lora.te1.", "te1.", "lora.te2.", "te2.", 
        "lora.te.", "te.", "diffusion.model.", "lora.attribute.",
        "text.model.", "conditioner.embedders.0.transformer.", "conditioner.embedders.1.model."
    ]
    
    for p in prefixes:
        if k.startswith(p):
            k = k[len(p):]
            break
            
    return k

def clean_lycoris_suffix(key):
    """
    Remove LyCORIS/LoHa suffixes to find the target layer name.
    """
    # Patterns to strip
    patterns = [
        r"\.hada\.w1\.a$", r"\.hada\.w1\.b$", r"\.hada\.w2\.a$", r"\.hada\.w2\.b$",
        r"\.lokr\.w1$", r"\.lokr\.w2$", r"\.lokr\.w1\.a$", r"\.lokr\.w1\.b$",
        r"\.lora\.down$", r"\.lora\.up$", r"\.lora\.linear\.down$", r"\.lora\.linear\.up$",
        r"\.alpha\.down$", r"\.alpha\.up$"
    ]
    
    k = key
    for p in patterns:
        k = re.sub(p, "", k)
    return k

# ==========================================
# Inference Module
# ==========================================

class NullUniversalModule(nn.Module):
    def __init__(
        self, 
        lora_name, 
        org_module_shape, 
        mean_down, basis_down, 
        mean_up, basis_up,
        total_rank=32,
        loaded_null_down=None,
        loaded_null_up=None,
        loaded_scale=None,
        storage_dtype=torch.float32,
        use_dora=False,
        shared_alpha_down=None, 
        num_experts=1,
        org_weight_tensor=None
    ):
        super().__init__()
        self.lora_name = lora_name
        self.use_dora = use_dora
        self.num_experts = num_experts
        
        # Rank adjustment
        requested_r_half = total_rank // 2
        input_rank_down = basis_down.shape[1]
        input_rank_up = basis_up.shape[1]
        self.r_half = min(requested_r_half, input_rank_down, input_rank_up)
        if self.r_half < 1: self.r_half = 1

        # Prepare Fused Basis
        if mean_down.dim() == 1:
            mean_down_reshaped = mean_down.unsqueeze(0)
        else:
            mean_down_reshaped = mean_down.view(1, -1)
            
        basis_down_t = basis_down[:, :self.r_half].t() 
        fused_down = torch.cat([basis_down_t, mean_down_reshaped], dim=0)
        
        self.register_buffer("fused_down", fused_down.to(storage_dtype))
        self.register_buffer("mean_up", mean_up.to(storage_dtype))
        self.register_buffer("basis_up", basis_up[:, :self.r_half].to(storage_dtype))     

        # Architecture Inference
        if len(org_module_shape) == 4:
            self.is_conv = True
            self.out_dim, self.in_dim, k1, k2 = org_module_shape
            self.k_size = (k1, k2)
            self.stride = (1,1); self.padding = (0,0); self.dilation = (1,1); self.groups = 1
        else:
            self.is_conv = False
            self.out_dim, self.in_dim = org_module_shape
            self.k_size = (1, 1)

        # Trainable Parameters
        if shared_alpha_down is not None:
            self.alpha_down = shared_alpha_down
            self.is_alpha_down_shared = True
        else:
            self.alpha_down = nn.Parameter(torch.zeros(self.r_half, self.r_half))
            self.is_alpha_down_shared = False

        self.alpha_up = nn.Parameter(torch.zeros(self.num_experts, self.r_half, self.r_half))

        if self.num_experts > 1:
            self.gate = nn.Linear(self.in_dim, self.num_experts)
        else:
            self.gate = None
        
        # Scale / DoRA
        if self.use_dora:
            self.m = nn.Parameter(torch.ones(self.out_dim)) if loaded_scale is None else nn.Parameter(loaded_scale)
            self.s = None 
        else:
            self.s = nn.Parameter(torch.ones(self.r_half * 2)) if loaded_scale is None else nn.Parameter(loaded_scale)

        # Null Space
        if loaded_null_down is not None and loaded_null_up is not None:
            # Check shapes to handle potential swaps
            # null_down should be [Rank, In], null_up should be [Out, Rank]
            # If swapped in file:
            expected_in = self.in_dim if not self.is_conv else (self.in_dim * self.k_size[0] * self.k_size[1])
            expected_out = self.out_dim
            
            # Logic: If loaded_null_down matches Out dimension, it's likely U (null_up).
            if loaded_null_down.shape[0] == expected_out and loaded_null_up.shape[1] == expected_in:
                 # It seems they are swapped or named inversely in some versions
                 loaded_null_down, loaded_null_up = loaded_null_up, loaded_null_down

            self.register_buffer("null_down", loaded_null_down[:self.r_half, :].to(storage_dtype)) 
            self.register_buffer("null_up", loaded_null_up[:, :self.r_half].to(storage_dtype))     
        elif org_weight_tensor is not None:
            # On-the-fly SVD with robust fallback
            u_null, v_null = compute_null_space_basis(org_weight_tensor, self.r_half, device=org_weight_tensor.device)
            # U is [Out, Rank], V is [Rank, In] (actually Vh [Rank, In])
            # We map U -> null_up, V -> null_down based on forward logic:
            # x_null = x @ null_down.T @ null_up.T ? No, linear is x @ weight.T
            # F.linear(x, frozen_down) -> x @ frozen_down.T. 
            # If frozen_down is [Rank, In], output is [Batch, Rank]. Correct.
            self.register_buffer("null_down", v_null.to(storage_dtype)) 
            self.register_buffer("null_up", u_null.to(storage_dtype))   
        else:
            # Fallback
            self.register_buffer("null_down", torch.zeros(self.r_half, self.in_dim, dtype=storage_dtype))
            self.register_buffer("null_up", torch.zeros(self.out_dim, self.r_half, dtype=storage_dtype))

    def forward(self, x):
        dtype = x.dtype
        device = x.device
        
        # 1. Null Path
        frozen_down = self.null_down.to(device=device, dtype=dtype) 
        frozen_up = self.null_up.to(device=device, dtype=dtype)

        if self.is_conv:
             fd = frozen_down.view(self.r_half, self.in_dim, *self.k_size)
             fu = frozen_up.view(self.out_dim, self.r_half, 1, 1)
             x_null = F.conv2d(x, fd, stride=self.stride, padding=self.padding, dilation=self.dilation, groups=self.groups)
             x_null = F.conv2d(x_null, fu)
        else:
             x_null = F.linear(x, frozen_down) 
             x_null = F.linear(x_null, frozen_up)

        # 2. Universal + Alpha
        w_fused = self.fused_down.to(device=device, dtype=dtype)
        a_down = self.alpha_down[:self.r_half, :self.r_half].to(device=device, dtype=dtype)

        if self.is_conv:
            h_fused = F.conv2d(x, w_fused.view(self.r_half + 1, self.in_dim, *self.k_size), stride=self.stride, padding=self.padding, dilation=self.dilation, groups=self.groups)
            h_in = h_fused[:, :self.r_half, ...]
            bias_down = h_fused[:, self.r_half:, ...]
            x_down = F.conv2d(h_in, a_down.view(self.r_half, self.r_half, 1, 1))
            x_down = x_down.add_(bias_down)
        else:
            h_fused = F.linear(x, w_fused)
            if x.dim() == 2:
                h_in = h_fused[:, :self.r_half]
                bias_down = h_fused[:, self.r_half:]
            else:
                h_in = h_fused[:, :, :self.r_half]
                bias_down = h_fused[:, :, self.r_half:]
            x_down = F.linear(h_in, a_down)
            x_down = x_down.add_(bias_down)

        # 3. MoE Mixing
        a_up_experts = self.alpha_up.to(device=device, dtype=dtype)
        
        if self.num_experts > 1:
            if self.is_conv:
                gate_input = x.mean(dim=(2, 3))
            else:
                gate_input = x.mean(dim=1) if x.dim() == 3 else x
            
            gate_logits = self.gate(gate_input.to(dtype=dtype))
            gate_scores = F.softmax(gate_logits, dim=-1)
            
            if self.is_conv:
                x_up_mixed = torch.zeros_like(x_down)
                for i in range(self.num_experts):
                    score = gate_scores[:, i]
                    if score.max() < 1e-4: continue
                    score_view = score.view(-1, 1, 1, 1)
                    out_i = F.conv2d(x_down, a_up_experts[i].view(self.r_half, self.r_half, 1, 1))
                    x_up_mixed.add_(out_i * score_view)
            else:
                if x_down.dim() == 2:
                    combined_alpha = torch.einsum('be, eij -> bij', gate_scores, a_up_experts)
                    x_up_mixed = torch.bmm(x_down.unsqueeze(1), combined_alpha.transpose(1, 2)).squeeze(1)
                else:
                    combined_alpha = torch.einsum('be, eij -> bij', gate_scores, a_up_experts)
                    x_up_mixed = torch.bmm(x_down, combined_alpha.transpose(1, 2))
        else:
            a_up = a_up_experts[0]
            if self.is_conv:
                x_up_mixed = F.conv2d(x_down, a_up.view(self.r_half, self.r_half, 1, 1))
            else:
                x_up_mixed = F.linear(x_down, a_up)

        # 4. Final Up Projection
        b_up = self.basis_up.to(device=device, dtype=dtype)
        m_up = self.mean_up.to(device=device, dtype=dtype)
        
        if self.is_conv:
             x_train = F.conv2d(x_up_mixed, b_up.view(self.out_dim, self.r_half, 1, 1))
             x_down_sum = x_down.sum(dim=1, keepdim=True)
             bias_up_correction = F.conv2d(x_down_sum, m_up.view(self.out_dim, 1, 1, 1))
             x_train = x_train.add_(bias_up_correction)
        else:
             x_train = F.linear(x_up_mixed, b_up)
             x_down_sum = x_down.sum(dim=-1, keepdim=True)
             bias_up_correction = F.linear(x_down_sum, m_up.view(-1, 1))
             x_train = x_train.add_(bias_up_correction)

        # 5. Combine & DoRA
        if self.use_dora:
            x_null.add_(x_train)
            lx = x_null 
            m = self.m.to(device=device, dtype=dtype)
            if self.is_conv:
                lx = lx * m.view(1, -1, 1, 1)
            else:
                lx = lx * m 
        else:
            s = self.s.to(device=device, dtype=dtype)
            if s.numel() > 1:
                if self.is_conv: s = s[:self.r_half*2].view(-1)
                s_scalar = s.mean()
                x_train = x_train * s_scalar
            else:
                x_train = x_train * s

            x_null.add_(x_train)
            lx = x_null
            
        return lx

# ==========================================
# Main Node Logic
# ==========================================

class LoadUniversalABMLora:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "model": ("MODEL",),
                "clip": ("CLIP",),
                "lora_name": (folder_paths.get_filename_list("loras"), ),
                "basis_file": (folder_paths.get_filename_list("loras"), ),
                "strength_model": ("FLOAT", {"default": 1.0, "min": -10.0, "max": 10.0, "step": 0.01}),
                "strength_clip": ("FLOAT", {"default": 1.0, "min": -10.0, "max": 10.0, "step": 0.01}),
            },
            "optional": {
                 "force_cpu_svd": ("BOOLEAN", {"default": False, "label": "Force CPU for SVD (VRAM saver)"})
            }
        }

    RETURN_TYPES = ("MODEL", "CLIP")
    FUNCTION = "load_lora"
    CATEGORY = "loaders"

    def load_lora(self, model, clip, lora_name, basis_file, strength_model, strength_clip, force_cpu_svd=False):
        lora_path = folder_paths.get_full_path("loras", lora_name)
        basis_path = folder_paths.get_full_path("loras", basis_file)
        
        lora_sd = load_file(lora_path)
        basis_sd = load_file(basis_path)
        
        # Determine config
        use_dora = any(k.endswith(".m") for k in lora_sd.keys())
        enable_effilora = any("expert_mask" in k or "gate.weight" in k for k in lora_sd.keys())
        
        # Rank inference
        try:
            sample_key = next(k for k in basis_sd.keys() if "basis" in k)
            rank = basis_sd[sample_key].shape[1] * 2 
        except StopIteration:
            print("ERROR: Basis file does not contain keys ending with '.basis'.")
            rank = 64
        
        num_experts = 1
        if enable_effilora:
            for k, v in lora_sd.items():
                if "alpha_up" in k and v.dim() == 3:
                    num_experts = v.shape[0]
                    break
        
        print(f"[Universal ABM LoRA] Loading: {lora_name}")
        print(f"  Configuration: Rank={rank}, DoRA={use_dora}, EffiLoRA={enable_effilora} (Experts={num_experts})")
        
        model_lora, clip_lora = model.clone(), clip.clone()
        
        # 1. Process Model (UNet)
        self.patch_model_generic(
            model_lora, 
            lora_sd, basis_sd, 
            strength_model, 
            rank, use_dora, num_experts, enable_effilora, 
            force_cpu_svd, is_clip=False
        )

        # 2. Process CLIP
        self.patch_model_generic(
            clip_lora, 
            lora_sd, basis_sd, 
            strength_clip, 
            rank, use_dora, num_experts, enable_effilora, 
            force_cpu_svd, is_clip=True
        )

        return (model_lora, clip_lora)

    def patch_model_generic(self, comfy_model, lora_sd, basis_sd, strength, rank, use_dora, num_experts, enable_effilora, force_cpu_svd, is_clip):
        if strength == 0: return

        # 0. Identify Patcher and Root Module correctly
        if is_clip:
            patcher = comfy_model.patcher 
            root = comfy_model.patcher.model
        else:
            patcher = comfy_model 
            root = comfy_model.model.diffusion_model

        # 1. Map Basis Keys (Normalized & Cleaned) -> Data
        normalized_lora_map = {}
        
        for k in basis_sd.keys():
            if ".basis" not in k and ".mean" not in k: continue
            
            layer_key = k.replace(".basis", "").replace(".mean", "")
            
            # Normalize (strip .weight, prefixes)
            norm_key_temp = normalize_key(layer_key)
            
            # Strip LyCORIS suffix
            core_key = clean_lycoris_suffix(norm_key_temp)
            
            is_basis = ".basis" in k
            is_mean = ".mean" in k
            
            # Direction Logic
            is_down = "lora_down" in k or "lora.down" in k or "hada.w1.a" in k or "lokr.w1" in k
            is_up = "lora_up" in k or "lora.up" in k or "hada.w1.b" in k or "lokr.w2" in k
            
            if core_key not in normalized_lora_map: normalized_lora_map[core_key] = {'orig': layer_key}
            
            target_dict = normalized_lora_map[core_key]
            
            if is_basis:
                if is_down: target_dict["down_basis"] = basis_sd[k]
                if is_up: target_dict["up_basis"] = basis_sd[k]
            if is_mean:
                if is_down: target_dict["down_mean"] = basis_sd[k]
                if is_up: target_dict["up_mean"] = basis_sd[k]

        # 2. Iterate Comfy Modules
        patched_count = 0
        
        for name, module in root.named_modules():
            if len(list(module.children())) > 0: continue 
            
            norm_name = normalize_key(name)
            
            match_data = None
            if norm_name in normalized_lora_map:
                match_data = normalized_lora_map[norm_name]
            
            if not match_data:
                for k in normalized_lora_map:
                    if norm_name.endswith(k):
                         match_data = normalized_lora_map[k]
                         break
            
            if not match_data: continue
            if "down_basis" not in match_data or "up_basis" not in match_data: continue

            # Extract weights
            try:
                mean_d = match_data.get("down_mean", torch.zeros_like(match_data["down_basis"][:, 0])) 
                basis_d = match_data["down_basis"]
                mean_u = match_data.get("up_mean", torch.zeros_like(match_data["up_basis"][0, :]))
                basis_u = match_data["up_basis"]
                
                orig_key_full = match_data['orig']
                
                candidates_down = [orig_key_full.replace(".weight", "")]
                if "w1.b" in candidates_down[0]: candidates_down.append(candidates_down[0].replace("w1.b", "w1.a"))
                if "w2" in candidates_down[0]: candidates_down.append(candidates_down[0].replace("w2", "w1"))
                
                candidates_up = [orig_key_full.replace(".weight", "")]
                if "w1.a" in candidates_up[0]: candidates_up.append(candidates_up[0].replace("w1.a", "w1.b"))
                
                def find_w(candidates, suffix):
                    for c in candidates:
                        k = f"{c}.{suffix}"
                        if k in lora_sd: return lora_sd[k]
                        k_mod = f"modules_dict.{c}.{suffix}"
                        if k_mod in lora_sd: return lora_sd[k_mod]
                    return None

                alpha_down = find_w(candidates_down, "alpha_down")
                alpha_up = find_w(candidates_up, "alpha_up")
                gate_w = find_w(candidates_down, "gate.weight")
                gate_b = find_w(candidates_down, "gate.bias")
                null_d = find_w(candidates_down, "null_down")
                null_u = find_w(candidates_up, "null_up")
                scale = find_w(candidates_down, "m") if use_dora else find_w(candidates_down, "s")
                
                if null_d is None: null_d = find_w(candidates_up, "null_down")
                if null_u is None: null_u = find_w(candidates_down, "null_up")

                org_weight = None
                if hasattr(module, "weight"):
                    org_weight = module.weight
                    if hasattr(module, "original_weight"): org_weight = module.original_weight
                if org_weight is None: continue

                svd_device = "cpu" if force_cpu_svd else org_weight.device
                
                current_shared = None
                if enable_effilora:
                     if "shared_alpha_down" in lora_sd: current_shared = nn.Parameter(lora_sd["shared_alpha_down"])
                     elif "alpha_down" in lora_sd: current_shared = nn.Parameter(lora_sd["alpha_down"])

                lora_module = NullUniversalModule(
                    match_data['orig'], 
                    org_weight.shape,
                    mean_d, basis_d, mean_u, basis_u,
                    total_rank=rank,
                    loaded_null_down=null_d,
                    loaded_null_up=null_u,
                    loaded_scale=scale,
                    use_dora=use_dora,
                    shared_alpha_down=current_shared,
                    num_experts=num_experts,
                    org_weight_tensor=org_weight.to(svd_device) if (null_d is None) else None
                )
                
                if not enable_effilora and alpha_down is not None:
                    lora_module.alpha_down.data.copy_(alpha_down)
                
                if alpha_up is not None:
                    if alpha_up.dim() == 2 and lora_module.alpha_up.dim() == 3:
                        lora_module.alpha_up.data[0].copy_(alpha_up)
                    else:
                        lora_module.alpha_up.data.copy_(alpha_up)
                
                if lora_module.gate is not None and gate_w is not None:
                    lora_module.gate.weight.data.copy_(gate_w)
                    if gate_b is not None: lora_module.gate.bias.data.copy_(gate_b)

                lora_module.to(org_weight.device, dtype=org_weight.dtype)

                def patch_forward(org_fun, hidden_states, *args, **kwargs):
                    out = org_fun(hidden_states, *args, **kwargs)
                    lora_out = lora_module(hidden_states)
                    return out + lora_out * strength
                
                # Correct arguments for set_model_patch_replace
                patcher.set_model_patch_replace(module, patch_forward, name, strength, 0)
                patched_count += 1
                
            except Exception as e:
                print(f"Error patching {name}: {e}")
                continue

        print(f"Successfully patched {patched_count} modules in {'CLIP' if is_clip else 'UNet'}.")
        if patched_count == 0:
            print("WARNING: No modules patched!")
            print("Debug - First 3 Normalized LoRA Keys:", list(normalized_lora_map.keys())[:3])