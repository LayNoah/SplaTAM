import torch
from gsplat import rasterization


class GSCamera:
    """Lightweight camera holder for gsplat rasterization.

    Stores the world-to-camera matrix and pinhole intrinsics directly, which is
    all gsplat needs. Replaces the projection-matrix based settings object that
    the previous CUDA rasterizer required.
    """

    def __init__(self, w, h, K, viewmat, near, far, bg):
        self.image_width = int(w)
        self.image_height = int(h)
        self.K = K              # [1, 3, 3]
        self.viewmat = viewmat  # [1, 4, 4] world-to-camera
        self.near = float(near)
        self.far = float(far)
        self.bg = bg            # [3]


def setup_camera(w, h, k, w2c, near=0.01, far=100, bg=(0.0, 0.0, 0.0)):
    k = torch.tensor(k).cuda().float()
    w2c = torch.tensor(w2c).cuda().float()
    K = k.reshape(1, 3, 3)
    viewmat = w2c.reshape(1, 4, 4)
    bg = torch.tensor(bg, dtype=torch.float32, device="cuda")
    return GSCamera(w, h, K, viewmat, near, far, bg)


def render_gaussians(cam, means, quats, scales, opacities, colors):
    """Rasterize Gaussians with gsplat.

    `colors` is treated as precomputed per-Gaussian values (sh_degree=None) and is
    alpha-composited channel-by-channel. SplaTAM relies on this to render either
    RGB or its packed [depth, silhouette, depth^2] signal through the same path.

    Returns:
        color: [C, H, W]   composited input channels
        radii: [N]         per-Gaussian screen-space radius (0 if not rendered)
        depth: [1, H, W]   expected (alpha-normalized) depth
        info:  dict        gsplat metadata; info['means2d'] has retained grad
    """
    renders, _, info = rasterization(
        means=means,
        quats=quats,
        scales=scales,
        opacities=opacities,
        colors=colors,
        viewmats=cam.viewmat,
        Ks=cam.K,
        width=cam.image_width,
        height=cam.image_height,
        near_plane=cam.near,
        far_plane=cam.far,
        sh_degree=None,
        render_mode="RGB+ED",
        backgrounds=cam.bg.reshape(1, -1),
        packed=False,
        absgrad=False,
    )
    # gsplat returns screen-space means in pixel units; expose the image dimensions
    # so densification can rescale gradients back to NDC (see accumulate_mean2d_gradient).
    info["width"] = cam.image_width
    info["height"] = cam.image_height

    # Retain grad on screen-space means so densification can read it after backward.
    # Skipped automatically under torch.no_grad() / when nothing upstream needs grad.
    if info["means2d"].requires_grad:
        info["means2d"].retain_grad()

    n_channels = colors.shape[-1]
    color = renders[0, ..., :n_channels].permute(2, 0, 1)        # [C, H, W]
    depth = renders[0, ..., n_channels:n_channels + 1].permute(2, 0, 1)  # [1, H, W]

    radii = info["radii"].squeeze(0)            # [N, 2]
    if radii.dim() > 1:
        radii = radii.amax(dim=-1)              # [N]
    return color, radii, depth, info
