import torch
import gc

model_names = [
    'dinov2_vits14',
    'dinov2_vitb14',
    'dinov2_vitl14',
    'dinov2_vitg14',
    'dinov2_vits14_reg',
    'dinov2_vitb14_reg',
    'dinov2_vitl14_reg',
    'dinov2_vitg14_reg',
    'dinov2_vits14_lc',
    'dinov2_vitb14_lc',
    'dinov2_vitl14_lc',
    'dinov2_vitg14_lc',
    'dinov2_vits14_reg_lc',
    'dinov2_vitb14_reg_lc',
    'dinov2_vitl14_reg_lc',
    'dinov2_vitg14_reg_lc'
]

input_tensor = torch.randn(1, 3, 224, 224)

results = {}

for model_name in model_names:
    model = torch.hub.load('facebookresearch/dinov2', model_name)
    output_tensor = model(input_tensor)
    results[model_name] = output_tensor.size()

    del model
    torch.cuda.empty_cache()
    gc.collect()

for model_name, size in results.items():
    print(f"{model_name}: {size}")