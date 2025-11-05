# HuMo Audio Projection Weight Scale

ComfyUI experimental custom node for scaling HuMo's AudioProjModel weights to enhance audio-driven body motion.

## What it does

HuMo naturally has some audio-driven motion, but it's primarily designed for lip-sync. This node modifies the audio projection weights directly in the model to amplify audio's influence on body motion - not just facial movement.

Instead of using runtime hooks, this scales the actual model weights, which means:
- ✅ Works with torch.compile
- ✅ No runtime overhead
- ✅ No memory spike
- ✅ Easy to test different values (auto-backup/restore)

## Installation

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/ckinpdx/ComfyUI-HuMo-AudioProjScale
```
Restart ComfyUI.

## Usage

Place this node between your WanVideo Model Loader and the rest of your workflow:

```
WanVideo Model Loader → HuMo Audio Proj Weight Scale → HuMo Embeds → ...
```

### Parameters

**layer1_scale** (default: 1.0)
- Scales the compression layer (6400 → 512 dims)
- Controls how audio features are compressed

**layer2_scale** (default: 1.0)
- Scales the transform layer (512 → 512 dims)
- Controls audio feature refinement

**layer3_scale** (default: 1.0)
- Scales the output expansion layer (512 → 24,576 dims)
- Most directly affects final audio influence
- **Start here** - usually the most effective layer

**scale_bias** (default: False)
- Also scales bias terms in addition to weights
- Usually not needed

### How scaling works

- **1.0** = no change (neutral)
- **< 1.0** = reduce audio influence
- **> 1.0** = amplify audio influence

The node automatically backs up original weights on first use, so you can test different values without reloading the model. Just set everything back to 1.0 to restore originals.


## Known limitations

- Only works with Humo models (not regular Wan models)
- Weight changes persist until you reset (set all to 1.0) or reload the model
- Very high scale values (>50) may cause artifacts or instability

## Requirements

- ComfyUI
- Kijai's ComfyUI-WanVideoWrapper
- HuMo model weights

No additional Python dependencies needed.

## Credits

Created while experimenting with audio-driven motion in HuMo. Thanks to the ComfyUI and Wan/HuMo communities for the foundation.

## License

MIT
