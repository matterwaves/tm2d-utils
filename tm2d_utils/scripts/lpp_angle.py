"""Measure the laser phase plate (LPP) angle, tm2d's CTFParams.lpp_angle, from the power spectra of micrographs.

    python -m tm2d_utils.scripts.lpp_angle <image.mrc | micrographs.star> [...] [--out lpp_angle.pdf] [--pixel A]

A RELION STAR file stands for the micrographs it lists (rlnMicrographName, relative to --project).

The laser crosses the back focal plane along a line through the unscattered beam. In focus (and near focus) the power
spectrum shows a dark stripe through the origin. Its direction is lpp_angle.

Method:
  1. calculate and scale power spectra of images, then average over them;
  2. divide by the radial average, so that the stripe shows against 1;
  3. look between s_min and s_max for the stripe feature;
  4. find the angle of the darkest strip, refined with a parabola. With several images, the spread of the per-image
     angles gives standard error of the mean.
Ideally, use in-focus images (defocus within ~100 A of zero).

Images are read with mrcfile as data[row, col], as tm2d receives them; s_x runs along columns, s_y along rows,
and the angle is measured from +s_x toward +s_y, as lpp_angle is in tm2d's CTF.

The figure (PDF) shows the flattened spectrum with the measured direction, the same spectrum rotated so that the
stripe should lie horizontal, and the strip profile against angle. The numbers go to a STAR file beside the figure:
data_lpp_angle (tmLppAngle, tmLppAngleError, ...) and data_micrographs (rlnMicrographName, tmLppAngle of each image).
"""
import argparse
import glob
import math
import os

import numpy as np

from tm2d_utils.scripts import _common as C


def power_spectrum(image, box=1024):
    """Average |FFT|^2 of Hann-windowed box x box tiles (half overlapping), zero frequency at [box//2, box//2]
    (fftshifted), scaled to mean 1. The window keeps the tile edges from adding a cross along the axes."""
    H, W = image.shape
    if box > min(H, W):
        raise ValueError(f"box {box} is larger than the image {image.shape}")
    window = np.outer(np.hanning(box), np.hanning(box))
    acc, n = np.zeros((box, box)), 0
    for r in range(0, H - box + 1, box // 2):
        for c in range(0, W - box + 1, box // 2):
            tile = image[r:r + box, c:c + box]
            acc += np.abs(np.fft.fft2((tile - tile.mean()) * window)) ** 2
            n += 1
    acc = np.fft.fftshift(acc / n)
    return acc / acc.mean()


def _radius(box):
    y, x = np.mgrid[:box, :box] - box // 2
    return x, y, np.hypot(x, y)


def flatten(psd):
    """The spectrum divided by its radial average (annuli one frequency pixel wide)."""
    _, _, r = _radius(psd.shape[0])
    rb = np.rint(r).astype(int)
    radial = np.bincount(rb.ravel(), psd.ravel()) / np.maximum(np.bincount(rb.ravel()), 1)
    return psd / np.maximum(radial[rb], 1e-30)


def angle_profile(flat, pixel, angles_deg, s_min=0.03, s_max=0.30, half_width=0.008):
    """Mean of the flattened spectrum in the strip |distance from the line through the origin at each angle| <
    half_width [1/A], s_min < |s| < s_max [1/A]. Both halves of the line count (the spectrum is symmetric).
    The strip should be about as wide as the stripe: a narrower one follows noise and the lines that detectors
    leave on the axes of a spectrum."""
    box = flat.shape[0]
    x, y, r = _radius(box)
    df = 1.0 / (box * pixel)                              # spatial frequency pixel size [1/A]
    ring = (r * df > s_min) & (r * df < s_max)
    xs, ys, v = x[ring], y[ring], flat[ring]
    out = np.empty(len(angles_deg))
    for i, a in enumerate(np.radians(angles_deg)):
        dist = np.abs(-xs * math.sin(a) + ys * math.cos(a)) * df
        out[i] = v[dist < half_width].mean()
    return out


def darkest_angle(flat, pixel, search=(-20.0, 20.0), step=0.05, **kw):
    """(angle [deg] of the darkest strip refined by a parabola over +-0.5 deg, trial angles, profile)."""
    trial = np.arange(search[0], search[1] + step / 2, step)
    prof = angle_profile(flat, pixel, trial, **kw)
    k = int(np.argmin(prof))
    sel = (trial > trial[k] - 0.5) & (trial < trial[k] + 0.5)
    c2, c1, _ = np.polyfit(trial[sel], prof[sel], 2)
    best = -c1 / (2 * c2) if c2 > 0 else trial[k]
    return float(np.clip(best, trial[sel][0], trial[sel][-1])), trial, prof


def measure(paths, pixel=None, box=1024, star_pixels=None, **kw):
    """Measure lpp_angle from the images in `paths`. The pixel size is `pixel` if given, else each image's from
    star_pixels ({path: pixel size}, from the optics of a STAR file) or from its MRC header; they must agree.
    Returns a dict: angle (from the average spectrum), angle_sem (standard error from the per-image angles, None for
    one image), per_image angles, pixel, the average flattened spectrum, trial angles and profile."""
    spectra, pixels = [], []
    for p in paths:
        img, px = C.read_micrograph(p)
        spectra.append(power_spectrum(img, box))
        pixels.append((star_pixels or {}).get(p) or px)
    if pixel is None:
        known = {round(p, 4) for p in pixels if p}
        if len(known) != 1:
            raise ValueError(f"pixel sizes in the headers: {sorted(known) or 'none'}; give --pixel")
        pixel = known.pop()
    flat = flatten(np.mean(spectra, axis=0))
    angle, trial, prof = darkest_angle(flat, pixel, **kw)
    per = [darkest_angle(flatten(s), pixel, **kw)[0] for s in spectra] if len(spectra) > 1 else []
    sem = float(np.std(per, ddof=1) / np.sqrt(len(per))) if len(per) > 2 else None
    return dict(angle=angle, angle_sem=sem, per_image=per, pixel=pixel, box=box, n_images=len(paths), flat=flat,
                trial=trial, profile=prof, settings=kw)


def _smooth(a, sigma):
    """Gaussian blur by FFT (periodic), sigma in pixels."""
    if sigma <= 0:
        return a
    ky = np.fft.fftfreq(a.shape[0])[:, None]
    kx = np.fft.fftfreq(a.shape[1])[None, :]
    return np.fft.ifft2(np.fft.fft2(a) * np.exp(-2 * (math.pi * sigma) ** 2 * (kx ** 2 + ky ** 2))).real


def _rotate(a, angle_deg):
    """sampled on axes turned by angle_deg about the center (bilinear), so line at angle_deg becomes horizontal."""
    box = a.shape[0]
    x, y, _ = _radius(box)
    t = math.radians(angle_deg)
    xs = x * math.cos(t) - y * math.sin(t) + box // 2
    ys = x * math.sin(t) + y * math.cos(t) + box // 2
    x0 = np.clip(np.floor(xs).astype(int), 0, box - 2)
    y0 = np.clip(np.floor(ys).astype(int), 0, box - 2)
    fx, fy = np.clip(xs - x0, 0, 1), np.clip(ys - y0, 0, 1)
    return ((1 - fy) * ((1 - fx) * a[y0, x0] + fx * a[y0, x0 + 1]) + fy * ((1 - fx) * a[y0 + 1, x0] + fx * a[y0 + 1, x0 + 1]))


def plot(result, out_path, title_extra=""):
    """Make the PDF."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    flat, pixel, box = result["flat"], result["pixel"], result["box"]
    angle, sem = result["angle"], result["angle_sem"]
    kw = result["settings"]
    s_min, s_max = kw.get("s_min", 0.03), kw.get("s_max", 0.30)
    df = 1.0 / (box * pixel)
    show = _smooth(flat, 1.5)
    lo, hi = np.percentile(show, [2, 98])
    half = int(min(box // 2 - 1, round(1.15 * s_max / df)))
    c = box // 2
    ext = (-half * df, half * df, half * df, -half * df)                  # s_y down, as rows

    fig = plt.figure(figsize=(13, 9.5))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.25, 1])
    ax0 = fig.add_subplot(gs[0, 0])
    panel = show[c - half:c + half + 1, c - half:c + half + 1]
    ax0.imshow(panel, cmap="gray", vmin=lo, vmax=hi, extent=ext)
    L = half * df
    for sgn in (-1, 1):                                                    # the measured direction, at the edges only
        ax0.plot([sgn * 0.82 * L, sgn * L], [sgn * 0.82 * L * math.tan(math.radians(angle)),
                                             sgn * L * math.tan(math.radians(angle))], color="#ff3d00", lw=2.5)
    for r in (s_min, s_max):
        ax0.add_patch(plt.Circle((0, 0), r, fill=False, color="#00b7ff", lw=0.8, ls="--"))
    ax0.set_xlabel("s$_x$ (columns) [1/Å]")
    ax0.set_ylabel("s$_y$ (rows, down) [1/Å]")
    ax0.set_title("flattened power spectrum\nred: measured stripe direction; blue: the annulus used", fontsize=10)

    ax1 = fig.add_subplot(gs[0, 1])                                       # rotated so the stripe should be horizontal
    rot = _rotate(flat, angle)
    h = int(round(0.03 / df))
    w = int(round(s_max / df))
    strip = rot[c - h:c + h + 1, c - w:c + w + 1]
    strip = 0.5 * (strip + strip[::-1, ::-1])                              # s and -s: the spectrum is symmetric
    ks = int(round(0.01 / df))                                             # smooth along the stripe over 0.01 1/A
    kern = np.ones(2 * ks + 1) / (2 * ks + 1)
    strip = np.apply_along_axis(lambda v: np.convolve(v, kern, mode="same"), 1, strip)
    strip = strip / np.median(strip, axis=0, keepdims=True)                # each column against its own median
    xs = (np.arange(strip.shape[1]) - w) * df
    ys = (np.arange(strip.shape[0]) - h) * df
    keep = np.abs(xs) >= s_min
    shown = np.where(keep[None, :], strip, np.nan)
    slo, shi = np.nanpercentile(shown, [2, 98])
    ax1.imshow(shown, cmap="gray", vmin=slo, vmax=shi, aspect="auto", extent=(xs[0], xs[-1], ys[-1], ys[0]))
    ax1.axhline(0, color="#ff3d00", lw=1.0, ls=(0, (6, 6)))
    centers = []                                                           # the band's center in bins along it
    edges = np.arange(s_min, s_max + 1e-9, 0.02)
    for a0, a1 in zip(edges[:-1], edges[1:]):
        cols = (np.abs(xs) >= a0) & (np.abs(xs) < a1)
        prof = strip[:, cols].mean(1)
        k = int(np.argmin(prof))
        if 2 <= k <= len(prof) - 3:
            c2, c1, _ = np.polyfit(ys[k - 2:k + 3], prof[k - 2:k + 3], 2)
            yk = -c1 / (2 * c2) if c2 > 0 else ys[k]
            centers.append(((a0 + a1) / 2, yk))
    if centers:
        cx, cy = np.array(centers).T
        ax1.plot(cx, cy, "o", color="#00b7ff", ms=5)
        ax1.plot(-cx, -cy, "o", color="#00b7ff", ms=5, label="band center, per 0.02 1/Å")
        ax1.legend(loc="lower right", fontsize=8)
    ax1.set_xlabel("along the measured direction [1/Å]")
    ax1.set_ylabel("across [1/Å] (stretched)")
    ax1.set_title(f"rotated by {-angle:+.2f}°, each column against its median: the band should lie on the red line",
                  fontsize=10)

    ax2 = fig.add_subplot(gs[1, :])
    ax2.plot(result["trial"], result["profile"], color="k", lw=1)
    ax2.axvline(angle, color="#ff3d00", lw=1)
    ax2.set_xlabel("strip angle [°] (from +s$_x$ toward +s$_y$, as tm2d's lpp_angle)")
    ax2.set_ylabel("mean flattened power in the strip")
    ax2.set_title(f"strip {2 * kw.get('half_width', 0.008):.3f} 1/Å wide, {s_min}–{s_max} 1/Å; darkest at "
                  f"{angle:+.2f}°", fontsize=10)
    if result["per_image"]:
        ax2.plot(result["per_image"], np.full(len(result["per_image"]), np.min(result["profile"])), "|", color="#00b7ff",
                 ms=12, label="per image")
        ax2.legend(loc="lower right", fontsize=9)
    err = f" ± {sem:.2f}°" if sem is not None else ""
    fig.suptitle(f"lpp_angle = {angle:+.2f}°{err}   ({result['n_images']} image{'s' if result['n_images'] > 1 else ''}, "
                 f"{pixel:g} Å/px, {box}² tiles){title_extra}", fontsize=14)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def write_results(path, result, paths):
    """The numbers of `measure` as a STAR file: data_lpp_angle (key-value) and data_micrographs (one row per image)."""
    import pandas as pd
    from tm2d_utils import write_star
    kw = result["settings"]
    values = {"tmLppAngle": result["angle"],
              "tmLppAngleError": result["angle_sem"] if result["angle_sem"] is not None else float("nan"),
              "tmImageCount": result["n_images"], "tmPixelSize": result["pixel"], "tmPowerSpectrumBox": result["box"],
              "tmFrequencyMin": kw.get("s_min"), "tmFrequencyMax": kw.get("s_max"), "tmStripHalfWidth": kw.get("half_width")}
    per = result["per_image"] if result["per_image"] else [result["angle"]]
    write_star(path, blocks={"lpp_angle": {k: v for k, v in values.items() if v is not None},
                             "micrographs": pd.DataFrame({"rlnMicrographName": paths, "tmLppAngle": per})})


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m tm2d_utils.scripts.lpp_angle", description=__doc__.split("\n\n")[0],
                                 formatter_class=C.formatter(), epilog=__doc__.split("\n\n", 1)[1])
    ap.add_argument("images", nargs="*", help="MRC files (wildcards allowed) or RELION micrographs STAR files")
    ap.add_argument("--project", default=".", help="directory the micrograph names of STAR files are relative to")
    ap.add_argument("--out", default="lpp_angle.pdf", help="the figure (PDF); <name>.star (the numbers) and "
                    "<name>_settings.json are written beside it")
    ap.add_argument("--pixel", type=float, help="pixel size [A] (default: from the MRC headers)")
    ap.add_argument("--box", type=int, default=1024, help="tile size of the power spectrum [px]")
    ap.add_argument("--s-min", type=float, default=0.03, help="inner radius of the annulus [1/A]")
    ap.add_argument("--s-max", type=float, default=0.30, help="outer radius of the annulus [1/A]")
    ap.add_argument("--half-width", type=float, default=0.008, help="half-width of the strip [1/A]")
    ap.add_argument("--search", type=float, nargs=2, default=(-20.0, 20.0), help="range of angles searched [deg]")
    C.add_settings_arg(ap)
    args = C.parse_args(ap, argv)
    if not args.images:
        ap.error("give at least one image or STAR file")

    paths, star_pixels = [], {}
    for pat in args.images:
        if pat.endswith(".star"):
            optics, mics = C.read_micrographs(pat)
            for _, m in mics.iterrows():
                p = os.path.join(args.project, m["rlnMicrographName"])
                paths.append(p)
                star_pixels[p] = C.pixel_of(args, C.optics_of(optics, m), None)
        else:
            paths += glob.glob(pat) or [pat]
    paths = sorted(set(paths))
    paths = [p for p in paths if not p.endswith("_PS.mrc")]
    result = measure(paths, pixel=args.pixel, box=args.box, star_pixels=star_pixels, search=tuple(args.search),
                     s_min=args.s_min, s_max=args.s_max, half_width=args.half_width)
    plot(result, args.out)
    prefix = os.path.join(args.project, "")         # names from STAR files go back to RELION's, relative to the project
    names = [p[len(prefix):] if args.project != "." and p.startswith(prefix) else p for p in paths]
    write_results(os.path.splitext(args.out)[0] + ".star", result, names)
    C.write_settings(os.path.splitext(args.out)[0] + "_settings.json", args)
    err = f" +- {result['angle_sem']:.2f}" if result["angle_sem"] is not None else ""
    print(f"lpp_angle = {result['angle']:+.2f}{err} deg from {result['n_images']} image(s); figure {args.out}")


if __name__ == "__main__":
    main()
