"""not-MIWAE (Ipsen, Mattei and Frellsen, ICLR 2021) in PyTorch, for continuous items
and for mixed continuous and binary items.

Re-implementation following the authors' TensorFlow code (github.com/nbip/notMIWAE,
commit ed90ac3): z ~ N(0, I); encoder and decoder with two hidden tanh layers; the
encoder sees the data with zeros at the missing entries; importance-weighted bound
(equation (7) of the paper) with the missing entries drawn from the decoder by the
reparameterisation trick; Adam with learning rate 0.001.

Two adaptations:
 1. Mixed item types. The decoder has a Gaussian output (mean, sd) for each continuous
    item and a Bernoulli output (logit) for each binary item. Both output types are in
    the authors' code, which uses one type for all items.
 2. Missingness model 'driver'. P(item j observed | y) = sigmoid(c_j + w_j * y_d) for a
    chosen continuous item d. This is the authors' 'linear' model, logit = c + W y, with
    every column of W except column d fixed at zero.
The authors' 'selfmasking', 'selfmasking_known' and 'linear' models are also available
when all items are continuous (they are used to check this code against the paper).
With binary items only the 'driver' model (or no missingness model) is allowed: the
binary items then do not enter the missingness model, so no relaxation is needed.

mask = None gives MIWAE, the version that assumes ignorable missingness."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

LOG2PI = math.log(2 * math.pi)


class NotMIWAE(nn.Module):
    def __init__(self, n_cont, n_bin=0, mask=None, driver=None, n_latent=None, n_hidden=128):
        super().__init__()
        p = n_cont + n_bin
        self.n_cont, self.n_bin, self.p = n_cont, n_bin, p
        self.d = n_latent if n_latent is not None else p - 1
        self.mask, self.driver = mask, driver
        if mask not in (None, "driver", "selfmasking", "selfmasking_known", "linear"):
            raise ValueError(f"unknown missingness model {mask}")
        if mask == "driver" and not (driver is not None and 0 <= driver < n_cont):
            raise ValueError("the driver must be a continuous item")
        if mask in ("selfmasking", "selfmasking_known", "linear") and n_bin > 0:
            raise ValueError("with binary items use mask='driver' or mask=None")
        self.enc = nn.Sequential(nn.Linear(p, n_hidden), nn.Tanh(), nn.Linear(n_hidden, n_hidden), nn.Tanh())
        self.enc_mu = nn.Linear(n_hidden, self.d)
        self.enc_logvar = nn.Linear(n_hidden, self.d)
        self.dec = nn.Sequential(nn.Linear(self.d, n_hidden), nn.Tanh(), nn.Linear(n_hidden, n_hidden), nn.Tanh())
        self.dec_mu = nn.Linear(n_hidden, n_cont)
        self.dec_std = nn.Linear(n_hidden, n_cont)
        if n_bin > 0:
            self.dec_logit = nn.Linear(n_hidden, n_bin)
        if mask == "driver":
            self.mask_c = nn.Parameter(torch.zeros(p))
            self.mask_w = nn.Parameter(torch.zeros(p))
        elif mask in ("selfmasking", "selfmasking_known"):
            self.mask_W = nn.Parameter(torch.empty(p).uniform_(-0.5, 0.5))
            self.mask_b = nn.Parameter(torch.empty(p).uniform_(-0.5, 0.5))
        elif mask == "linear":
            self.mask_lin = nn.Linear(p, p)

    def mask_logits(self, x_mixed):
        """Logits of P(observed) for each item; x_mixed has draws at the missing entries."""
        if self.mask == "driver":
            return self.mask_c + self.mask_w * x_mixed[..., self.driver].unsqueeze(-1)
        if self.mask == "selfmasking":
            return -self.mask_W * (x_mixed - self.mask_b)
        if self.mask == "selfmasking_known":
            return -F.softplus(self.mask_W) * (x_mixed - self.mask_b)
        return self.mask_lin(x_mixed)

    def log_weights(self, x, s, K):
        """x: (n, p) with zeros at the missing entries; s: (n, p), 1 = observed.
        Returns the log importance weights (K, n), equation (8), and decoder outputs."""
        nc = self.n_cont
        h = self.enc(x)
        q_mu, q_logvar = self.enc_mu(h), self.enc_logvar(h).clamp(-10, 10)
        q_std = (0.5 * q_logvar).exp()
        z = q_mu + q_std * torch.randn(K, *q_mu.shape, device=x.device, dtype=x.dtype)
        g = self.dec(z)
        mu, std = self.dec_mu(g), F.softplus(self.dec_std(g)) + 1e-6
        log_px = ((-0.5 * ((x[:, :nc] - mu) / std) ** 2 - std.log() - 0.5 * LOG2PI) * s[:, :nc]).sum(-1)
        logit = None
        if self.n_bin > 0:
            logit = self.dec_logit(g)
            lb = -F.binary_cross_entropy_with_logits(logit, x[:, nc:].expand_as(logit), reduction="none")
            log_px = log_px + (lb * s[:, nc:]).sum(-1)
        log_pz = (-0.5 * z**2 - 0.5 * LOG2PI).sum(-1)
        log_qz = (-0.5 * ((z - q_mu) / q_std) ** 2 - 0.5 * q_logvar - 0.5 * LOG2PI).sum(-1)
        xc_draw = mu + std * torch.randn_like(mu)  # reparameterised draws of the continuous items
        log_ps = 0.0
        if self.mask is not None:
            xc_mixed = s[:, :nc] * x[:, :nc] + (1 - s[:, :nc]) * xc_draw
            # binary items never enter the missingness model, so they are not needed here
            x_mixed = xc_mixed if self.n_bin == 0 else torch.cat([xc_mixed, torch.zeros_like(logit)], -1)
            ml = self.mask_logits(x_mixed)
            log_ps = -F.binary_cross_entropy_with_logits(ml, s.expand_as(ml), reduction="none").sum(-1)
        return log_px + log_ps + log_pz - log_qz, (mu, std, logit, xc_draw)

    def bound(self, x, s, K):
        lw, _ = self.log_weights(x, s, K)
        return (torch.logsumexp(lw, 0) - math.log(K)).mean()


def fit(model, x, s, n_iter=100_000, batch_size=16, K=20, lr=1e-3, seed=0, log_every=0):
    gen = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    n = x.shape[0]
    perm, pos, trace = torch.randperm(n, generator=gen), 0, []
    for it in range(1, n_iter + 1):
        if pos + batch_size > n:
            perm, pos = torch.randperm(n, generator=gen), 0
        idx = perm[pos : pos + batch_size]
        pos += batch_size
        loss = -model.bound(x[idx], s[idx], K)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if log_every and it % log_every == 0:
            trace.append((it, -loss.item()))
    return trace


@torch.no_grad()
def impute(model, x, s, L=10_000, M=20, chunk=50, seed=0):
    """Self-normalised importance sampling with L draws per row (Section 3 and Appendix B
    of the paper). Returns
      x_dec:  (n, p) missing entries replaced by the weighted decoder means, equation (17);
              this is what the authors' script utils.not_imputationRMSE computes;
      x_draw: (n, p) the same, except that items entering the missingness model use the
              weighted draws, equation (15) (for those items (17) is not exact);
      x_mi:   (M, n, p) M completed datasets by sampling importance resampling."""
    torch.manual_seed(seed)
    n, p = x.shape
    nc = model.n_cont
    x_dec, x_draw = x.clone(), x.clone()
    x_mi = x.unsqueeze(0).repeat(M, 1, 1)
    for start in range(0, n, chunk):
        sl = slice(start, min(start + chunk, n))
        xb_, sb_ = x[sl], s[sl]
        lw, (mu, std, logit, xc_draw) = model.log_weights(xb_, sb_, L)
        w = torch.softmax(lw, 0).unsqueeze(-1)  # (L, m, 1)
        dec_mean, draws = (w * mu).sum(0), xc_draw
        draw_mean = dec_mean.clone()
        if model.mask == "driver":
            draw_mean[:, model.driver] = (w[..., 0] * xc_draw[..., model.driver]).sum(0)
        elif model.mask is not None:
            draw_mean = (w * xc_draw).sum(0)
        if model.n_bin > 0:
            pb = (w * torch.sigmoid(logit)).sum(0)
            dec_mean, draw_mean = torch.cat([dec_mean, pb], -1), torch.cat([draw_mean, pb], -1)
            draws = torch.cat([xc_draw, torch.bernoulli(torch.sigmoid(logit))], -1)
        x_dec[sl] = sb_ * xb_ + (1 - sb_) * dec_mean
        x_draw[sl] = sb_ * xb_ + (1 - sb_) * draw_mean
        pick = torch.multinomial(w[..., 0].T, M, replacement=True)  # (m, M)
        chosen = draws[pick.T, torch.arange(draws.shape[1]).unsqueeze(0)]  # (M, m, p)
        x_mi[:, sl] = sb_ * xb_ + (1 - sb_) * chosen
    return x_dec, x_draw, x_mi


def rubin(x_mi):
    """Rubin's rules for the item means from M completed datasets (M, n, p)."""
    M, n, _ = x_mi.shape
    est = x_mi.mean(1)
    within = (x_mi.var(1) / n).mean(0)
    between = est.var(0)
    return est.mean(0), within + (1 + 1 / M) * between
