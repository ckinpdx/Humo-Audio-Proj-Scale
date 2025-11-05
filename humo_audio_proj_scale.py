"""
HuMo Audio Projection Weight Scaler

Scales the AudioProjModel weights directly instead of using runtime hooks.
This modifies the model's audio projection layers to amplify audio influence.
"""

import torch


class HuMoAudioProjWeightScale:
    """
    Scale AudioProjModel weights to amplify audio signal.
    
    Instead of runtime hooks, this permanently modifies the model's
    audio projection weights. More efficient and works with torch.compile.
    
    Targets the three projection layers:
    - audio_proj_glob_1: First compression layer
    - audio_proj_glob_2: Transform layer  
    - audio_proj_glob_3: Final expansion to context tokens
    """
    
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("WANVIDEOMODEL",),
                "layer1_scale": ("FLOAT", {
                    "default": 1.0,
                    "min": 0.0,
                    "max": 999999.0,
                    "step": 0.1,
                    "tooltip": "Scale audio_proj_glob_1 weights (compression layer)"
                }),
                "layer2_scale": ("FLOAT", {
                    "default": 1.0,
                    "min": 0.0,
                    "max": 999999.0,
                    "step": 0.1,
                    "tooltip": "Scale audio_proj_glob_2 weights (transform layer)"
                }),
                "layer3_scale": ("FLOAT", {
                    "default": 1.0,
                    "min": 0.0,
                    "max": 999999.0,
                    "step": 0.1,
                    "tooltip": "Scale audio_proj_glob_3 weights (output layer)"
                }),
                "scale_bias": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "Also scale bias terms (usually not needed)"
                }),
            }
        }
    
    RETURN_TYPES = ("WANVIDEOMODEL",)
    RETURN_NAMES = ("model",)
    FUNCTION = "scale_weights"
    CATEGORY = "HuMo Audio/Motion"
    DESCRIPTION = "Scale AudioProjModel weights to amplify audio influence. Works with torch.compile."
    
    def scale_weights(self, model, layer1_scale, layer2_scale, layer3_scale, scale_bias):
        """Scale the AudioProjModel weights"""
        
        # Check if this is a Humo model
        diffusion_model = model.model.diffusion_model
        
        if not hasattr(diffusion_model, 'audio_proj'):
            print("⚠️  Model does not have audio_proj (not a Humo model?)")
            print("   Returning model unchanged.")
            return (model,)
        
        audio_proj = diffusion_model.audio_proj
        
        # Backup original weights on first use
        if not hasattr(audio_proj, '_original_weights_backup'):
            print("💾 Backing up original AudioProjModel weights...")
            audio_proj._original_weights_backup = {}
            
            for layer_name in ['audio_proj_glob_1', 'audio_proj_glob_2', 'audio_proj_glob_3']:
                if hasattr(audio_proj, layer_name):
                    layer = getattr(audio_proj, layer_name).layer
                    backup = {}
                    if hasattr(layer, 'weight'):
                        backup['weight'] = layer.weight.data.clone()
                    if hasattr(layer, 'bias') and layer.bias is not None:
                        backup['bias'] = layer.bias.data.clone()
                    audio_proj._original_weights_backup[layer_name] = backup
            print("✓ Backup complete\n")
        
        print(f"\n{'='*70}")
        print(f"🎵 HuMo Audio Projection Weight Scaler")
        print(f"{'='*70}")
        
        # Track what we modify
        modifications = []
        
        # Scale layer 1 (compression) - always from backup
        if hasattr(audio_proj, 'audio_proj_glob_1'):
            layer = audio_proj.audio_proj_glob_1.layer
            backup = audio_proj._original_weights_backup['audio_proj_glob_1']
            
            if 'weight' in backup:
                layer.weight.data = backup['weight'].clone() * layer1_scale
                modifications.append(f"Layer 1 weight: {layer1_scale}x")
            
            if scale_bias and 'bias' in backup:
                layer.bias.data = backup['bias'].clone() * layer1_scale
                modifications.append(f"Layer 1 bias: {layer1_scale}x")
        
        # Scale layer 2 (transform) - always from backup
        if hasattr(audio_proj, 'audio_proj_glob_2'):
            layer = audio_proj.audio_proj_glob_2.layer
            backup = audio_proj._original_weights_backup['audio_proj_glob_2']
            
            if 'weight' in backup:
                layer.weight.data = backup['weight'].clone() * layer2_scale
                modifications.append(f"Layer 2 weight: {layer2_scale}x")
            
            if scale_bias and 'bias' in backup:
                layer.bias.data = backup['bias'].clone() * layer2_scale
                modifications.append(f"Layer 2 bias: {layer2_scale}x")
        
        # Scale layer 3 (output expansion) - always from backup
        if hasattr(audio_proj, 'audio_proj_glob_3'):
            layer = audio_proj.audio_proj_glob_3.layer
            backup = audio_proj._original_weights_backup['audio_proj_glob_3']
            
            if 'weight' in backup:
                layer.weight.data = backup['weight'].clone() * layer3_scale
                modifications.append(f"Layer 3 weight: {layer3_scale}x")
            
            if scale_bias and 'bias' in backup:
                layer.bias.data = backup['bias'].clone() * layer3_scale
                modifications.append(f"Layer 3 bias: {layer3_scale}x")
        
        if modifications:
            print("\n✅ Applied weight scaling (from original backup):")
            for mod in modifications:
                print(f"   • {mod}")
            print(f"\n💡 TIP: Adjust values and re-run - always scales from backup")
            print(f"   Set all to 1.0 to restore original weights")
        else:
            print("\n⚠️  No scaling applied (all scales = 1.0)")
        
        print(f"{'='*70}\n")
        
        return (model,)


class HuMoAudioProjWeightReset:
    """
    Reset AudioProjModel weights by reloading the model.
    
    Since weight scaling is permanent, this provides a way to reset
    without manually restarting ComfyUI.
    """
    
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("WANVIDEOMODEL",),
            }
        }
    
    RETURN_TYPES = ("WANVIDEOMODEL",)
    RETURN_NAMES = ("model",)
    FUNCTION = "reset_weights"
    CATEGORY = "HuMo Audio/Motion"
    DESCRIPTION = "Triggers model reload to reset scaled weights"
    
    def reset_weights(self, model):
        """Signal that weights should be reset"""
        print("\n⚠️  To reset AudioProjModel weights:")
        print("   1. Disconnect this node")
        print("   2. Reload the WanVideo model")
        print("   3. Reconnect your workflow")
        print("\n   (There's no way to 'undo' weight scaling without reload)\n")
        return (model,)


# Node registration
NODE_CLASS_MAPPINGS = {
    "HuMoAudioProjWeightScale": HuMoAudioProjWeightScale,
    "HuMoAudioProjWeightReset": HuMoAudioProjWeightReset,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "HuMoAudioProjWeightScale": "HuMo Audio Proj Weight Scale",
    "HuMoAudioProjWeightReset": "HuMo Audio Proj Reset (Info)",
}
