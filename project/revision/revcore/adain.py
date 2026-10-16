"""Arbitrary style transfer by adaptive instance normalisation (Huang & Belongie 2017).

Architecture of the public pytorch-AdaIN release (encoder = VGG-19 up to relu4_1 with the
"normalised" weights, mirrored nearest-neighbour decoder), re-implemented here so the state
dicts `vgg_normalised.pth` and `decoder.pth` load with strict key / shape checks. Used by the
R01b style-asset check (S01) and by the cue-conflict scorer (S08).

Input convention of the released encoder: RGB in [0,1] (no ImageNet normalisation); output
of the decoder is an RGB tensor that the caller clamps to [0,1].
"""
import torch
import torch.nn as nn

VGG_URL = 'https://github.com/naoto0804/pytorch-AdaIN/releases/download/v0.0.0/vgg_normalised.pth'
DECODER_URL = 'https://github.com/naoto0804/pytorch-AdaIN/releases/download/v0.0.0/decoder.pth'


def _pad():
    return nn.ReflectionPad2d((1, 1, 1, 1))


def build_decoder():
    return nn.Sequential(
        _pad(), nn.Conv2d(512, 256, (3, 3)), nn.ReLU(), nn.Upsample(scale_factor=2, mode='nearest'),
        _pad(), nn.Conv2d(256, 256, (3, 3)), nn.ReLU(),
        _pad(), nn.Conv2d(256, 256, (3, 3)), nn.ReLU(),
        _pad(), nn.Conv2d(256, 256, (3, 3)), nn.ReLU(),
        _pad(), nn.Conv2d(256, 128, (3, 3)), nn.ReLU(), nn.Upsample(scale_factor=2, mode='nearest'),
        _pad(), nn.Conv2d(128, 128, (3, 3)), nn.ReLU(),
        _pad(), nn.Conv2d(128, 64, (3, 3)), nn.ReLU(), nn.Upsample(scale_factor=2, mode='nearest'),
        _pad(), nn.Conv2d(64, 64, (3, 3)), nn.ReLU(),
        _pad(), nn.Conv2d(64, 3, (3, 3)))


def build_vgg():
    """Full normalised VGG-19 feature stack (the released file holds all 44 layers); the
    encoder uses the first 31 (up to relu4_1)."""
    def block(cin, cout):
        return [_pad(), nn.Conv2d(cin, cout, (3, 3)), nn.ReLU()]
    pool = lambda: nn.MaxPool2d((2, 2), (2, 2), (0, 0), ceil_mode=True)  # noqa: E731
    layers = [nn.Conv2d(3, 3, (1, 1))]
    layers += block(3, 64) + block(64, 64) + [pool()]
    layers += block(64, 128) + block(128, 128) + [pool()]
    layers += block(128, 256) + block(256, 256) + block(256, 256) + block(256, 256) + [pool()]
    layers += block(256, 512) + block(512, 512) + block(512, 512) + block(512, 512) + [pool()]
    layers += block(512, 512) + block(512, 512) + block(512, 512) + block(512, 512)
    return nn.Sequential(*layers)


def load_models(vgg_path, decoder_path, device='cpu'):
    """Return (encoder, decoder) in eval mode; raises on any key / shape mismatch."""
    vgg = build_vgg()
    vgg.load_state_dict(torch.load(vgg_path, map_location='cpu', weights_only=True), strict=True)
    encoder = nn.Sequential(*list(vgg.children())[:31])
    decoder = build_decoder()
    decoder.load_state_dict(torch.load(decoder_path, map_location='cpu', weights_only=True), strict=True)
    for m in (encoder, decoder):
        m.eval()
        for p in m.parameters():
            p.requires_grad_(False)
    return encoder.to(device), decoder.to(device)


def calc_mean_std(feat, eps=1e-5):
    n, c = feat.shape[:2]
    var = feat.reshape(n, c, -1).var(dim=2) + eps
    return var.sqrt().reshape(n, c, 1, 1), feat.reshape(n, c, -1).mean(dim=2).reshape(n, c, 1, 1)


def adaptive_instance_normalization(content_feat, style_feat):
    s_std, s_mean = calc_mean_std(style_feat)
    c_std, c_mean = calc_mean_std(content_feat)
    return (content_feat - c_mean) / c_std * s_std + s_mean


@torch.no_grad()
def stylize(encoder, decoder, content, style, alpha=1.0):
    """content, style: float [B,3,H,W] in [0,1]; returns the stylised batch clamped to [0,1]."""
    assert 0.0 <= alpha <= 1.0
    c, s = encoder(content), encoder(style)
    t = adaptive_instance_normalization(c, s)
    t = alpha * t + (1 - alpha) * c
    return decoder(t).clamp(0, 1)
