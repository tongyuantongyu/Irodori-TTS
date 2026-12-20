"""Calibrate NVFP4 × MXFP8 emulation on v5 Small or the DACVAE decoder."""

import argparse
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from safetensors.torch import save_file
from triton.language.extra.cuda import libdevice

from irodori_tts.opt_inference.weights import decoder_layers

from .calibrate_mxfp8 import collect, error, nvfp4, prompts
from .calibration import calibration_output, calibration_runtime, fingerprint
from .emulation import Emulated, mx


@triton.jit
def _local_hessian(W, Peak, H, Grid, Q, rows, K: tl.constexpr, BLOCK: tl.constexpr):
    # Each program reuses one 16-channel second moment across output rows.
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    j = tl.program_id(1)
    k = tl.arange(0, 16)
    idx = i[:, None] * K + j * 16 + k[None, :]
    w = tl.load(W + idx, i[:, None] < rows, 0.0).to(tl.float32)
    h = tl.load(H + j * 256 + k[:, None] * 16 + k[None, :])
    unit = tl.maximum(tl.load(Peak).to(tl.float32), 1.0e-8) / (448.0 * 6.0)
    best = tl.full((BLOCK,), float("inf"), tl.float32)
    result = tl.full((BLOCK, 16), 0.0, tl.float32)
    for code in range(126):
        scale = tl.load(Grid + code).to(tl.float32) * unit
        a = tl.abs(w) / scale
        level = tl.where(
            a < 2.0,
            libdevice.rint(2.0 * a) * 0.5,
            tl.where(a <= 4.0, libdevice.rint(a), tl.minimum(6.0, libdevice.rint(0.5 * a) * 2.0)),
        )
        candidate = tl.where(w < 0.0, -level, level) * scale
        delta = (candidate - w).to(tl.float16)
        loss = tl.sum(tl.dot(delta, h) * delta.to(tl.float32), 1)
        result = tl.where((loss < best)[:, None], candidate, result)
        best = tl.minimum(best, loss)
    tl.store(Q + idx, result, i[:, None] < rows)


def _gram(x):
    k = x.size(-1)
    groups = x.reshape(-1, k // 16, 16).transpose(0, 1)
    z = groups / groups.abs().amax((1, 2), keepdim=True).clamp_min(1.0e-5)
    gram = z.transpose(1, 2) @ z
    gram.diagonal(dim1=1, dim2=2).add_(gram.diagonal(dim1=1, dim2=2).mean(1, True) * 0.01 + 1.0e-4)
    return gram


def _sweep(w, peak, gram, grid):
    n, k = w.shape
    q = torch.empty_like(w)
    _local_hessian[(triton.cdiv(n, 64), k // 16)](w, peak, gram, grid, q, n, k, 64)
    return q


def _grid(w):
    return torch.arange(1, 127, dtype=torch.uint8, device=w.device).view(torch.float8_e4m3fn).half()


def local_hessian(w, x):
    """Search every positive finite E4M3 scale for each E2M1 block."""
    assert w.size(1) % 16 == 0 and x.size(-1) == w.size(-1) and w.is_contiguous()
    return _sweep(w, w.abs().max(), _gram(x), _grid(w))


def refine(w, x, smooth, q, peak):
    """Block coordinate descent on the error of the complete W4A8 projection."""
    xq = mx(x, smooth)
    length = xq.norm(dim=0).clamp_min(1.0e-4)
    z = xq / length
    gram = z.T @ z
    gram.diagonal().add_(0.1)
    scaled = w * smooth
    grid, local = _grid(w), _gram(xq)
    # Include the activation rounding residual in the output error gradient.
    cross = ((x / smooth - xq) / length).T @ z
    offset = (scaled * length) @ cross
    result = q.clone()
    diff = (scaled - result) * length
    for j in range(0, w.size(1), 16):
        idx = slice(j, j + 16)
        grad = diff @ gram[:, idx].contiguous() + offset[:, idx]
        target = result[:, idx] + 0.75 * grad / length[idx]
        proposal = _sweep(target.contiguous(), peak, local[j // 16], grid)
        delta = (proposal - result[:, idx]) * length[idx]
        change = (delta * (delta @ gram[idx, idx] - 2 * grad)).sum(1, True)
        result[:, idx] = torch.where(change < 0, proposal, result[:, idx])
        diff[:, idx] = (scaled[:, idx] - result[:, idx]) * length[idx]
    return result


def basis(y):
    """Reorthogonalized Gram-Schmidt for a small FP16 basis."""
    cols = []
    for v in y.T:
        if cols:
            u = torch.stack(cols)
            for _ in range(2):
                v = v - (u @ v) @ u
        cols.append(v / v.norm().clamp_min(1.0e-5))
    return torch.stack(cols).T.contiguous()


def correction(residual, x, rank=32):
    # Approximate the dominant left singular vectors of residual @ x.T.
    # The side branch projects the weight error onto this output subspace.
    y = F.linear(x, residual)
    y = y / y.abs().amax().clamp_min(1.0e-5)
    probe = torch.randn(len(x), rank, dtype=x.dtype, device=x.device)
    left = basis(y.T @ probe)
    for _ in range(2):
        left = basis(y.T @ basis(y @ left))
    return left, left.T @ residual


def scales(w, x):
    rms = x.norm(dim=0).clamp_min(1.0e-4)
    rms = (rms / rms.mean()).clamp(0.01, 100)
    mag = w.norm(dim=0).clamp_min(1.0e-4)
    mag = (mag / mag.mean()).clamp(0.01, 100)
    ratio = (rms / mag).clamp(0.0625, 16.0)
    return (torch.ones_like(rms), ratio.sqrt(), ratio)


def fit(w, x, valid, *, corrected):
    ref = F.linear(valid, w)
    best = None
    for s in scales(w, x):
        q = local_hessian((w * s).contiguous(), mx(x, s))
        score = error(F.linear(mx(valid, s), q), ref).item()
        if best is None or score < best[0]:
            best = score, q, s
    score, q, s = best
    peak = (w * s).abs().max()
    updated = refine(w, x, s, q, peak)
    use_update = error(F.linear(mx(valid, s), updated), ref).item() < score
    result = {"weight": updated if use_update else q, "smooth": s}
    if corrected:
        left, right = correction(w - q / s, x)
        # Fit the main branch to the residual left by the FP16 correction.
        adjusted = refine(w - left @ right, x, s, q, peak)
        original = Emulated(q, s, left, right)(valid)
        candidate = Emulated(adjusted, s, left, right)(valid)
        if error(candidate, ref) < error(original, ref):
            q = adjusted
        result.update(corrected=q, left=left, right=right)
    return result


def calibrate(checkpoint, layers, *, component="model", output=None):
    state = {}
    scores = []
    for key, w, x, valid, held in layers:
        fitted = fit(w, x, valid, corrected=component == "model")
        if not all(t.isfinite().all() for t in fitted.values()):
            raise ArithmeticError(f"Non-finite W4A8 tensors at {key}")
        for name, t in fitted.items():
            state[f"{key}.{name}"] = t.contiguous().cpu()
        expected = F.linear(held, w)
        activation = mx(held)
        score = [
            error(F.linear(activation, nvfp4(w)[0]), expected).item(),
            error(Emulated(fitted["weight"], fitted["smooth"])(held), expected).item(),
        ]
        if component == "model":
            corrected = Emulated(
                fitted["corrected"], fitted["smooth"], fitted["left"], fitted["right"]
            )
            score.append(error(corrected(held), expected).item())
        scores.append(score)
        print(component, key, [round(v, 5) for v in score], flush=True)
    if not state:
        raise ValueError(f"No {component} layers were observed")
    print(
        component,
        "mean held-out relative L2",
        [sum(v) / len(v) for v in zip(*scores, strict=True)],
        flush=True,
    )
    path = calibration_output(component, "w4a8", output)
    save_file(
        state,
        path,
        metadata={
            "checkpoint": fingerprint(checkpoint),
            "format": f"w4a8-{component}-v1",
        },
    )
    print("Saved", path, flush=True)


def calibration_setup(description, *, allow_decoder=False, recipes=()):
    parser = argparse.ArgumentParser(description=description)
    if recipes:
        parser.add_argument(
            "--recipe",
            choices=("auto", *recipes),
            default="auto",
            help="Force one input transform for ablation or let validation choose per layer.",
        )
    if allow_decoder:
        parser.add_argument(
            "--decoder",
            action="store_true",
            help="Fit only the DACVAE decoder residual convolutions.",
        )
    parser.add_argument("--checkpoint", default="../Irodori-TTS-v5-Small/model.safetensors")
    parser.add_argument("--codec-repo", default="../Semantic-DACVAE-Japanese-32dim/weights.pth")
    parser.add_argument("--output", type=Path, help="Destination for the calibration file")
    parser.add_argument("--ref-wav", help="Condition half the calibration prompts on this audio.")
    args = parser.parse_args()
    torch.manual_seed(322)
    rt = calibration_runtime(args.checkpoint, args.codec_repo)
    requests = prompts(
        [
            "朝、カーテンを開けると、白い雪が静かに降り続いていました。",
            "[playful, teasing]あれ、もう忘れちゃったの？[pause]昨日話したばっかりだよ。",
            "駅を出て右に曲がり、二つ目の信号を渡ってください。",
            "[gentle, reassuring]大丈夫だよ。[soft inhalation]ちょっと休んでから、また始めよう。",
            "九月二十五日の午後三時に、会議室でお会いしましょう。",
            "[excited]すごい！こんなにきれいな景色、初めて見た！",
            "静かな図書館の窓から、小さな公園が見えました。そこには誰もいません。",
            "[soft, tired]今日はちょっと疲れたから、早めに寝ようかな。",
            "こちらのボタンを押すと、画面が切り替わります。",
            "ねえ、週末はどこに行こうか？水族館もいいよね。",
            "緑の丘を越えた先に、小さな港町がありました。",
            "もうすぐ春ですね。桜の花が咲くのを、楽しみにしています。",
        ],
        301,
    )
    for i, req in enumerate(requests):
        requests[i] = replace(
            req, ref_wav=args.ref_wav if i % 4 in (1, 2) else None, seconds=(5, 4, 9, 6)[i % 4]
        )
    return args, rt, (requests[:8], requests[8:10], requests[10:])


def decoder_inputs(rt, requests):
    samples = {}

    def record(layer, args):
        x = args[0].transpose(1, 2)
        step = max(1, x.size(1) // 768)
        samples.setdefault(layer, []).append(x[0, ::step][:768].clone())

    with ExitStack() as hooks:
        for _, layer in decoder_layers(rt.codec.model.decoder):
            hooks.enter_context(layer.register_forward_pre_hook(record))
        for req in requests:
            rt.synthesize(req)
    return {layer: torch.cat(rows) for layer, rows in samples.items()}


@torch.inference_mode()
def main():
    args, rt, splits = calibration_setup(__doc__, allow_decoder=True)
    if args.decoder:
        print("Collecting FP16 decoder activations", flush=True)
        train, valid, test = (decoder_inputs(rt, split) for split in splits)
        calibrate(
            args.codec_repo,
            (
                (
                    key,
                    layer.weight.permute(0, 2, 3, 1).reshape(-1, layer.weight.size(1)),
                    train[layer],
                    valid[layer],
                    test[layer],
                )
                for key, layer in decoder_layers(rt.codec.model.decoder)
            ),
            component="codec",
            output=args.output,
        )
        return
    print("Collecting FP16 diffusion activations", flush=True)
    train, valid, test = (collect(rt, split) for split in splits)
    calibrate(
        args.checkpoint,
        (
            (f"{i}.{j}", w, train[id(w)], valid[id(w)], test[id(w)])
            for i, layer in enumerate(rt.model.inference_plan.weights)
            for j, w in enumerate(layer)
        ),
        output=args.output,
    )


if __name__ == "__main__":
    main()
