import torch
import torch.nn.functional as F
from torchvision.transforms.functional import gaussian_blur

PROBE_STYLES = ('dim', 'motion', 'warm', 'grain')

def perturb(x, style, generator):
    if style == 'clean':
        return x
    if style in ('dim', 'dark'):
        return x * (0.70 if style == 'dim' else 0.35)
    if style == 'motion':
        return F.avg_pool2d(F.pad(x, (2, 2, 0, 0), mode='reflect'), (1, 5), stride=1)
    if style == 'defocus':
        return gaussian_blur(x, [9, 9], [2.2, 2.2])
    if style in ('warm', 'cold'):
        rgb = (1.2, 0.9, 0.8) if style == 'warm' else (0.48, 0.82, 1.35)
        return (x * x.new_tensor(rgb).view(1, 3, 1, 1)).clamp(0, 1)
    if style in ('noise', 'grain'):
        noise = torch.randn(x.shape, device=x.device, generator=generator)
        return (x + noise * (0.06 if style == 'grain' else 0.18)).clamp(0, 1)
    if style == 'contrast':
        return (x - 0.5) * 0.23 + 0.5
    raise ValueError(style)



