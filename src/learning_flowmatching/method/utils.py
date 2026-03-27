# t should be always not larger than r
def sample_t_r(batch_size: int, device: torch.device, flow_ratio: float) -> tuple[Tensor, Tensor]:
    # samples = np.random.rand(batch_size, 2).astype(np.float32)
    samples = torch.rand(batch_size, 2, device=device)

    # t_np = np.maximum(samples[:, 0], samples[:, 1])
    t = torch.min(samples[:, 0], samples[:, 1])
    # r_np = np.minimum(samples[:, 0], samples[:, 1])
    r = torch.max(samples[:, 0], samples[:, 1])

    # some samples use r=t (instantaneous case)
    num_selected = int(flow_ratio * batch_size)
    if num_selected > 0:
        indices = np.random.permutation(batch_size)[:num_selected]
        r[indices] = t[indices]

    # t = torch.tensor(t_np, device=device)
    # r = torch.tensor(r_np, device=device)

    return t, r
