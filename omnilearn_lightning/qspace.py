import math

import torch


def sample_qspace(nevents, nparticles, seed=-1, device=None, dtype=torch.float32):
    if device is None:
        device = torch.device("cpu")

    gen = torch.Generator(device=device)
    if seed < 0:
        gen.seed()
    else:
        gen.manual_seed(seed)

    r = torch.rand((4, nevents, nparticles), device=device, dtype=dtype, generator=gen)

    c = 2.0 * r[0] - 1.0  # cos(theta)
    phi = 2.0 * math.pi * r[1]

    E = -torch.log(r[2] * r[3])  # (nevents, nparticles)
    sin_theta = torch.sqrt(torch.clamp(1.0 - c**2, min=0))
    px = E * sin_theta * torch.cos(phi)
    py = E * sin_theta * torch.sin(phi)
    pz = E * c

    qs = torch.empty((nevents, nparticles, 3), device=device, dtype=dtype)
    qs[..., 0] = px
    qs[..., 1] = py
    qs[..., 2] = pz
    return qs


def qspace_score(qs):
    q = torch.linalg.norm(qs, dim=2)
    return -(1 + 1 / q[:, :, None]) / q[:, :, None] * qs


def get_b_x_from_qs(qs, energy=1.0):
    Qs = qs.sum(dim=1)  # (nevents, 3)
    Q0s = torch.sum(torch.linalg.norm(qs, dim=2), dim=1)  # (nevents,)

    Ms2 = Q0s**2 - torch.linalg.norm(Qs, dim=1) ** 2
    Ms = torch.sqrt(Ms2)

    bs = -Qs / Ms[:, None]
    xs = energy / Ms
    return bs, xs


def Hmu(inputvecs, bs, xs):
    gammas = torch.sqrt(1 + torch.linalg.norm(bs, axis=1) ** 2)
    As = 1 / (1 + gammas)
    bdotvecs = torch.einsum("ac,abc->ab", bs, inputvecs)
    outputvecs = (
        inputvecs
        + bs[:, None, :] * torch.linalg.norm(inputvecs, dim=2)[:, :, None]
        + As[:, None, None] * bdotvecs[:, :, None] * bs[:, None, :]
    )
    return outputvecs


def qs_to_ps(qs, energy=1.0):
    bs, xs = get_b_x_from_qs(qs, energy=energy)
    return Hmu(qs, bs, xs) * xs[:, None, None]


def ps_to_qs(ps, bs, xs):
    return Hmu(ps, -bs, xs) / xs[:, None, None]


def fluff_in_q_space(Nmult, pspace_sample, seed=-1):
    nevents = pspace_sample.shape[0]
    nparticles = pspace_sample.shape[1]
    device = pspace_sample.device
    dtype = pspace_sample.dtype

    gen = torch.Generator(device=device)
    if seed < 0:
        gen.seed()
    else:
        gen.manual_seed(seed)

    boost_seed = int(torch.randint(0, 2**31, (1,), generator=gen).item())
    bs, xs = get_b_x_from_qs(
        sample_qspace(
            nevents=Nmult,
            nparticles=nparticles,
            seed=boost_seed,
            device=device,
            dtype=dtype,
        )
    )
    qs_list = []
    for i in range(Nmult):
        qs_list.append(ps_to_qs(pspace_sample, bs[None, i, :], xs[None, i]))
    qs = torch.stack(qs_list, dim=0).reshape(-1, *pspace_sample.shape[1:])
    perm = torch.randperm(qs.shape[0], device=device, generator=gen)
    return qs[perm]
