import torch
from torch import Tensor, nn
from torch.nn import functional as F

__all__ = ["APEXNet"]


def _conv(cin: int, cout: int, kernel: int = 3) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(cin, cout, kernel, padding=kernel // 2, bias=False),
        nn.GroupNorm(8, cout),
        nn.GELU(),
    )


def _block(cin: int, cout: int) -> nn.Sequential:
    return nn.Sequential(_conv(cin, cout), _conv(cout, cout))


def _concat(x: Tensor, skip: Tensor) -> Tensor:
    h, w = skip.shape[-2:]
    return torch.cat((x[..., :h, :w], skip), dim=1)


class PeakDownsample(nn.Module):
    def __init__(self, cin: int, cout: int):
        super().__init__()
        self.structure = nn.Sequential(
            nn.Conv2d(cin, cout, 3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, cout),
        )
        self.peak = nn.Sequential(
            nn.MaxPool2d(2, ceil_mode=True),
            nn.Conv2d(cin, cout, 1, bias=False),
            nn.GroupNorm(8, cout),
        )
        self.alpha_logit = nn.Parameter(torch.zeros(()))

    def forward(self, x: Tensor) -> Tensor:
        return F.gelu(self.structure(x) + self.alpha_logit.sigmoid() * self.peak(x))


class PeakStructureEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.stage1 = _block(1, 48)
        self.stage2 = nn.Sequential(PeakDownsample(48, 96), _block(96, 96))
        self.stage3 = nn.Sequential(PeakDownsample(96, 192), _block(192, 192))

    def forward(self, history: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        batch, steps, h, w = history.shape
        e1 = self.stage1(history.reshape(batch * steps, 1, h, w))
        e2 = self.stage2(e1)
        e3 = self.stage3(e2)
        return tuple(x.unflatten(0, (batch, steps)) for x in (e1, e2, e3))


class ProposalContext(nn.Module):
    def __init__(self, local: nn.Conv2d):
        super().__init__()
        self.local = local
        self.dilated = nn.Conv2d(320, 320, 3, padding=3, dilation=3, groups=320, bias=False)
        self.fusion = _conv(640, 320, 1)
        self.update = nn.Sequential(nn.Conv2d(320, 640, 1), nn.GELU(), nn.Conv2d(640, 320, 1))

    def forward(self, x: Tensor) -> Tensor:
        x = x + self.fusion(torch.cat((self.local(x), self.dilated(x)), dim=1))
        return x + self.update(x)


def _time_projection(steps: int, leads: int) -> nn.Linear:
    layer = nn.Linear(steps, leads)
    nn.init.xavier_uniform_(layer.weight)
    nn.init.zeros_(layer.bias)
    return layer


class HighRecallCandidateGenerator(nn.Module):
    def __init__(self, steps: int, leads: int):
        super().__init__()
        self.packing = _conv(steps * 192, 320, 1)
        self.context = nn.Sequential(
            ProposalContext(nn.Conv2d(320, 320, 3, padding=1, bias=False)),
            ProposalContext(nn.Conv2d(320, 320, 5, padding=2, groups=320, bias=False)),
        )
        self.future_projection = nn.Conv2d(320, leads * 192, 1)
        self.skip2 = _time_projection(steps, leads)
        self.skip1 = _time_projection(steps, leads)
        self.up2 = nn.ConvTranspose2d(192, 96, 2, stride=2)
        self.merge2 = _block(192, 96)
        self.up1 = nn.ConvTranspose2d(96, 48, 2, stride=2)
        self.merge1 = _block(96, 48)
        self.head = nn.Conv2d(48, 1, 1)

    def forward(self, e3: Tensor) -> Tensor:
        packed = self.packing(e3.flatten(1, 2))
        return self.future_projection(self.context(packed)).unflatten(1, (-1, 192))

    @staticmethod
    def _skip(x: Tensor, layer: nn.Linear, lead: int) -> Tensor:
        return torch.einsum("btchw,t->bchw", x, layer.weight[lead]) + layer.bias[lead]

    def decode(self, proposal: Tensor, e1: Tensor, e2: Tensor, lead: int) -> Tensor:
        s2 = self._skip(e2, self.skip2, lead)
        s1 = self._skip(e1, self.skip1, lead)
        d2 = self.merge2(_concat(self.up2(proposal), s2))
        d1 = self.merge1(_concat(self.up1(d2), s1))
        return self.head(d1)


class TransitionEvidenceExtractor(nn.Module):
    def __init__(self, channels: int, features: int, steps: int, leads: int):
        super().__init__()
        self.project = _conv(2 * channels, features, 1)
        self.temporal = _time_projection(steps - 1, leads)

    def forward(self, x: Tensor) -> Tensor:
        batch, steps = x.shape[:2]
        result = self.temporal.bias.view(1, -1, 1, 1, 1)
        for start in range(0, steps - 1, 4):
            end = min(start + 4, steps - 1)
            delta = x[:, start + 1:end + 1] - x[:, start:end]
            pair = torch.cat((delta, delta.abs()), dim=2)
            encoded = self.project(pair.flatten(0, 1)).unflatten(0, (batch, end - start))
            weights = self.temporal.weight[:, start:end]
            result = result + torch.einsum("btchw,kt->bkchw", encoded, weights)
        return result


class SelectiveSuppressionRefiner(nn.Module):
    def __init__(self):
        super().__init__()
        self.coarse = _block(192, 192)
        self.up2 = nn.ConvTranspose2d(192, 96, 2, stride=2)
        self.merge2 = _block(96 + 64, 96)
        self.up1 = nn.ConvTranspose2d(96, 48, 2, stride=2)
        self.merge1 = _block(48 + 32, 48)
        self.magnitude_head = nn.Conv2d(48, 1, 1)
        self.confidence_head = nn.Conv2d(48, 1, 1)

    def forward(self, proposal: Tensor, r1: Tensor, r2: Tensor) -> Tensor:
        coarse = self.coarse(proposal)
        medium = self.merge2(_concat(self.up2(coarse), r2))
        fine = self.merge1(_concat(self.up1(medium), r1))
        magnitude = F.softplus(self.magnitude_head(fine))
        confidence = self.confidence_head(fine).sigmoid()
        return confidence * magnitude


class APEXNet(nn.Module):
    def __init__(self, input_steps: int = 24, output_steps: int = 8):
        super().__init__()
        if input_steps < 2 or output_steps < 1:
            raise ValueError(input_steps, output_steps)
        self.input_steps = input_steps
        self.output_steps = output_steps
        self.encoder = PeakStructureEncoder()
        self.candidates = HighRecallCandidateGenerator(input_steps, output_steps)
        self.transition1 = TransitionEvidenceExtractor(48, 32, input_steps, output_steps)
        self.transition2 = TransitionEvidenceExtractor(96, 64, input_steps, output_steps)
        self.suppression = SelectiveSuppressionRefiner()
        for layer in self.modules():
            if isinstance(layer, (nn.Conv2d, nn.ConvTranspose2d)):
                nn.init.kaiming_normal_(layer.weight, mode="fan_out", nonlinearity="relu")
                if layer.bias is not None:
                    nn.init.zeros_(layer.bias)
        nn.init.constant_(self.suppression.confidence_head.bias, -2.0)

    def forward(self, x: Tensor, *, return_fields: bool = False):
        if x.ndim != 4 or x.shape[1] != self.input_steps:
            raise ValueError(x.shape)
        e1, e2, e3 = self.encoder(x)
        proposals = self.candidates(e3)
        r1 = self.transition1(e1)
        r2 = self.transition2(e2)
        candidates, drops = [], []
        for k in range(self.output_steps):
            proposal = proposals[:, k]
            candidates.append(self.candidates.decode(proposal, e1, e2, k))
            drops.append(self.suppression(proposal, r1[:, k], r2[:, k]))

        a = torch.cat(candidates, dim=1)
        delta = torch.cat(drops, dim=1)
        z = a - delta
        return (a, delta, z) if return_fields else z
