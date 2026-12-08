"""Dynamic tracks in 2D: once something is seen moving it is followed for as long as it is visible, both ways in time.

Inputs: <run> frames (crop) and dyn/<det> (dyn_mask.py --sam: per frame the SAM masks of the regions that move against
the static world, `dyn`, and the dynamic pixels, `pix`). Per frame: SAM 3 image encoder, RAFT flow to the neighbours.
Each track holds K prompt points (mask interior maxima), their SAM feature (tracker map s2), and appearance templates
(mask-pooled s2 features).

1 birth   a detected dynamic mask that no track holds, seen again at the flow-carried place (IoU >= .3) in 2 of 3
          frames, becomes a track - or revives a lost track it looks like (template cos >= --relook).
2 carry   prompt points moved by the flow, each then to the best-matching SAM feature cell within +-1 cell if
          clearly better; a point whose feature then matches < --pt_look is dropped (the flow lost it). Negative points:
          --neg static pixels (geometric residual < 1) on a ring --ring px outside the carried mask, spread by angle.
          All one SAM prompt -> 3 candidates. --box_only: the box alone. --center: the box and its centre point
          (moved onto the carried mask when it falls off it).
3 present prompt = the points + the box of the flow-carried last mask (its extent). A candidate passes when:
          stability >= .5, template cos >= --look, IoU with the carried mask >= --min_iou, area within --grow x of it;
          of those the best look + IoU, minus (while the track moves) its share of static pixels (a mask creeps into the background a little each frame when these are loose). Else the track is absent this frame (occluded / out of view) and keeps its memory.
4 revive  a lost track is never searched for by looks alone (that finds walls): it comes back only through 1 - a new
          detection that looks like it (lost <= --keep frames) - and then fills its gap backwards (5).
5 back    after the forward pass each track runs 2-3 backwards in time from its first frame (the moment it was seen
          moving only once it already moved: the pick-up and its rest before) until --back_stop failures in a row.
Every mask a track takes is one piece (the connected component that overlaps the carried mask most; at birth the
largest): two objects in one mask make the next box hold both and SAM then switches between them.
With --hands, hand pixels (SAM 3 text "hand", hand_mask.py) are their own class: taken out of the carried mask, the
candidates and the birth masks, so an object track cannot slide onto the hand holding it.
A track is confirmed (kept) when it was seen moving in >= --confirm frames over its whole life.
A track's frame is `moving` when >= half its mask is dynamic there, else `rest`.
Writes <run>/dyn/<tag>/frame_%06d.npz: label (track id per pixel, 0 none), moving (track ids moving then);
<run>/dyn/<tag>/tracks.json."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from scipy import ndimage

PERSIST_EGO = Path(__file__).resolve().parents[1]


class Frames:
    """Per frame (cached): image, SAM encoding (features + s2 map), RAFT flows to t-1 / t+1."""

    def __init__(self, run, S, sam):
        from torchvision.models.optical_flow import Raft_Large_Weights, raft_large
        self.run, self.S, self.sam = run, S, sam
        self.raft = raft_large(weights=Raft_Large_Weights.DEFAULT).cuda().eval()
        self.img, self.flows, self.enc = {}, {}, None
        self.ix = None

    def image(self, t):
        if t not in self.img:
            if len(self.img) > 8:
                self.img.pop(min(self.img, key=lambda k: abs(k - t) * -1))
            self.img[t] = cv2.resize(cv2.imread(str(self.run / f"frames/{t:06d}.jpg")), (self.S, self.S), interpolation=cv2.INTER_AREA)
        return self.img[t]

    @torch.no_grad()
    def flow(self, a, b):
        """flow a -> b [S, S, 2] (x, y)."""
        if (a, b) not in self.flows:
            if len(self.flows) > 8:
                self.flows.pop(next(iter(self.flows)))
            to = lambda x: torch.from_numpy(x[..., ::-1].copy()).permute(2, 0, 1)[None].float().cuda() / 127.5 - 1
            self.flows[a, b] = self.raft(to(self.image(a)), to(self.image(b)))[-1][0].permute(1, 2, 0).cpu().numpy()
        return self.flows[a, b]

    def hand(self, t):
        """Hand pixels of frame t (hand_mask.py), none without --hands."""
        if self.hands is None:
            return np.zeros((self.S, self.S), bool)
        return np.load(self.hands / f"frame_{t:06d}.npz")["hand"]

    def res(self, t):
        """Geometric residual / allowed of frame t (dyn_mask.py): < 1 static-consistent."""
        return np.load(self.det / f"frame_{t:06d}.npz")["res"].astype(np.float32)

    def encode(self, t):
        """Encode frame t (once in a row); returns the normalised s2 map [72, 72, 256]."""
        if self.enc != t:
            img = Image.open(self.run / f"frames/{t:06d}.jpg").convert("RGB")
            self.ix = ((np.arange(self.S) + 0.5) * img.size[0] / self.S).astype(int); self.sc = img.size[0] / self.S
            self.sam.set(img); self.enc = t
            f = self.sam.maps["s2"].float().permute(1, 2, 0)
            self.F = torch.nn.functional.normalize(f, dim=-1).cpu().numpy()
        return self.F

    @torch.no_grad()
    def prompt(self, pts, box=None, neg=()):
        """One SAM prompt: positive points, negative points, box x0 y0 x1 y1 (S coords) -> masks [3, S, S], stability [3]."""
        pred = self.sam.model.inst_interactive_predictor
        pp = list(pts) + list(neg)
        p = (np.asarray(pp, np.float64) * self.sc)[None] if pp else None
        lab = np.r_[np.ones(len(pts)), np.zeros(len(neg))][None] if pp else None
        bx = None if box is None else (np.asarray(box, np.float64) * self.sc)[None]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            mi, uc, lb, ub = pred._prep_prompts(p, lab, bx, None, True)
            if ub is not None:                             # the box as two corner points first, as SAM's _predict
                bc = ub.reshape(-1, 2, 2); bl = torch.tensor([[2, 3]], dtype=torch.int, device=bc.device)
                uc, lb = (bc, bl) if uc is None else (torch.cat([bc, uc], 1), torch.cat([bl.to(lb.dtype), lb], 1))
            se, de = pred.model.sam_prompt_encoder(points=(uc, lb), boxes=None, masks=None)
            lo, q, _, _ = pred.model.sam_mask_decoder(
                image_embeddings=pred._features["image_embed"][-1].unsqueeze(0), image_pe=pred.model.sam_prompt_encoder.get_dense_pe(),
                sparse_prompt_embeddings=se, dense_prompt_embeddings=de, multimask_output=True, repeat_image=False,
                high_res_features=[f[-1].unsqueeze(0) for f in pred._features["high_res_feats"]])
            lof = lo.float()[0]
            stab = ((lof > 1).sum((1, 2)) / (lof > -1).sum((1, 2)).clamp(min=1)).cpu().numpy()
            m = pred._transforms.postprocess_masks(lo, pred._orig_hw[-1])[0] > pred.mask_threshold
        ixt = torch.as_tensor(self.ix, device=m.device)
        return m[:, ixt][:, :, ixt].cpu().numpy(), stab


def cell(F, S, x, y):
    n = F.shape[0]
    return F[min(int(y * n / S), n - 1), min(int(x * n / S), n - 1)]


def pooled(F, m):
    n = F.shape[0]; S = m.shape[0]
    w = cv2.resize(m.astype(np.float32), (n, n), interpolation=cv2.INTER_AREA)
    if w.sum() < 1e-6:
        return None
    v = (F * w[..., None]).sum((0, 1)); return v / (np.linalg.norm(v) + 1e-9)


def interior(m, k):
    """Up to k interior maxima of the mask (each suppressing a disc of twice its depth)."""
    d = ndimage.distance_transform_edt(m); S = m.shape[0]; pts = []
    yy, xx = np.ogrid[:S, :S]
    for _ in range(k):
        y, x = np.unravel_index(np.argmax(d), d.shape)
        if d[y, x] < 2:
            break
        pts.append((x + 0.5, y + 0.5)); d[(yy - y) ** 2 + (xx - x) ** 2 <= (2 * d[y, x]) ** 2] = 0
    return pts


def warp(mask, fl_back):
    """mask at a carried to b, with fl_back = flow b -> a: m_b(x) = m_a(x + fl_back(x))."""
    S = mask.shape[0]; yy, xx = np.mgrid[0:S, 0:S]
    u = np.clip(np.round(xx + fl_back[..., 0]), 0, S - 1).astype(int); v = np.clip(np.round(yy + fl_back[..., 1]), 0, S - 1).astype(int)
    return mask[v, u]


iou = lambda a, b: (a & b).sum() / max((a | b).sum(), 1)


def one_piece(m, ref=None):
    """One object is one piece: the connected component overlapping ref most (no ref: the largest)."""
    comp, nc = ndimage.label(m)
    if nc <= 1:
        return m
    w = np.bincount(comp[ref].ravel(), minlength=nc + 1) if ref is not None else np.bincount(comp.ravel(), minlength=nc + 1)
    w[0] = 0
    return comp == int(np.argmax(w))


class Track:
    def __init__(self, tid, t, m, F, args):
        self.id, self.args = tid, args
        self.masks = {t: m}; self.first = self.last_seen = t; self.absent = 0
        self.templ = []; self.set_state(m, F)

    def set_state(self, m, F):
        S = m.shape[0]
        self.pts = interior(m, self.args.k); self.pf = [cell(F, S, x, y) for x, y in self.pts]
        f = pooled(F, m)
        if f is not None and (not self.templ or max(float(f @ g) for g in self.templ) < 0.95):
            self.templ = (self.templ + [f])[-self.args.bank:]
        self.area = m.sum(); self.last = m

    def look(self, f):
        return max(float(f @ g) for g in self.templ) if f is not None and self.templ else -1


def carry(tr, fr, a, b, args):
    """Track tr present at a -> its mask at b (or None)."""
    F = fr.encode(b); S = fr.S
    fl = fr.flow(a, b); flb = fr.flow(b, a); n = F.shape[0]
    hand = fr.hand(b)
    if args.box_only or args.center:                       # the carried mask's box (+ its centre point)
        prev = warp(tr.last, flb) & ~hand
        if not prev.any():
            return None
        return verify(tr, fr, F, centre(prev) if args.center else [], prev, args)
    pts = []
    for (x, y), pf in zip(tr.pts, tr.pf):
        xi, yi = int(np.clip(x, 0, S - 1)), int(np.clip(y, 0, S - 1))
        x2, y2 = x + fl[yi, xi, 0], y + fl[yi, xi, 1]
        if not (0 <= x2 < S and 0 <= y2 < S):
            continue
        cx, cy = min(int(x2 * n / S), n - 1), min(int(y2 * n / S), n - 1)
        here = float(F[cy, cx] @ pf); best = (here, x2, y2)
        for dy in (-1, 0, 1):                              # feature correction: a clearly better cell nearby
            for dx in (-1, 0, 1):
                qx, qy = cx + dx, cy + dy
                if 0 <= qx < n and 0 <= qy < n and float(F[qy, qx] @ pf) > best[0] + args.snap:
                    best = (float(F[qy, qx] @ pf), (qx + 0.5) * S / n, (qy + 0.5) * S / n)
        if best[0] >= args.pt_look:                        # a point that no longer looks like itself: flow error, dropped
            pts.append(best[1:])
    if not pts:
        return None
    prev = warp(tr.last, flb) & ~hand
    if not prev.any():
        return None
    return verify(tr, fr, F, pts, prev, args, negatives(prev, fr.res(b), args))


def centre(m):
    """The box centre of mask m as a positive point; moved to the nearest mask pixel when it falls off the mask (a bent
    hand's box centre is background)."""
    ys, xs = np.nonzero(m)
    if not len(xs):
        return []
    cx, cy = (xs.min() + xs.max() + 1) / 2, (ys.min() + ys.max() + 1) / 2
    if not m[min(int(cy), m.shape[0] - 1), min(int(cx), m.shape[1] - 1)]:
        j = np.argmin((xs - cx) ** 2 + (ys - cy) ** 2); cx, cy = xs[j] + 0.5, ys[j] + 0.5
    return [(cx, cy)]


def negatives(prev, res, args):
    """Negative points: static pixels (geometric residual < 1) on a ring just outside the carried mask, spread by angle."""
    out = ndimage.binary_dilation(prev, iterations=args.ring) & ~ndimage.binary_dilation(prev, iterations=2) & (res < 1)
    ys, xs = np.nonzero(out)
    if not len(xs):
        return []
    my, mx = np.nonzero(prev)
    ang = np.arctan2(ys - my.mean(), xs - mx.mean()); bins = ((ang + np.pi) / (2 * np.pi) * args.neg).astype(int) % args.neg
    return [(xs[bins == b][len(xs[bins == b]) // 2] + 0.5, ys[bins == b][len(ys[bins == b]) // 2] + 0.5) for b in range(args.neg) if (bins == b).any()]


def verify(tr, fr, F, pts, prev, args, neg=()):
    ys, xs = np.nonzero(prev)
    if len(xs) < args.min_area / 4:
        return None
    w, h = xs.max() - xs.min() + 1, ys.max() - ys.min() + 1; pad = args.pad
    box = (xs.min() - pad * w, ys.min() - pad * h, xs.max() + 1 + pad * w, ys.max() + 1 + pad * h)   # the carried extent
    M, stab = fr.prompt(pts, box, neg); best = None
    # gates against the carried mask; while the track moves (>= --mov_share of the carried mask dynamic) the candidates
    #   that pass rank lower the more static pixels they hold (the carried mask may hold background picked up earlier;
    #   the geometry only says which pixels move, a part of the object, so it ranks and does not gate)
    res = fr.res(fr.enc); moving = ((prev & (res >= 1)).sum() >= args.mov_share * prev.sum()); static = res < 1
    hand = fr.hand(fr.enc)
    for k in range(3):
        m = one_piece(M[k] & ~hand, prev); a = m.sum()
        if stab[k] < 0.5 or a < args.min_area or not (1 / args.grow <= a / max(prev.sum(), 1) <= args.grow):
            continue
        lk = tr.look(pooled(F, m))
        if lk < args.look:
            continue
        ov = iou(m, prev)
        if ov < args.min_iou:
            continue
        sc = lk + ov - ((m & static).sum() / a if moving else 0)
        if best is None or sc > best[0]:
            best = (sc, m, k)
    if fr.dbg_dir is not None:                             # --debug: what SAM was given and what it gave back
        fr.dbg_n += 1
        np.savez_compressed(fr.dbg_dir / f"t{fr.enc:06d}_id{tr.id}_{fr.dbg_n}.npz", box=np.array(box), prev=np.packbits(prev),
                            cands=np.packbits(M), stab=stab, chosen=-1 if best is None else best[2], pts=np.array(pts).reshape(-1, 2),
                            neg=np.array(list(neg)).reshape(-1, 2))
    return None if best is None else best[1]


def run_back(tr, fr, t0, stop, taken, args):
    """Track tr carried backwards from its frame t0 down to (not past) stop; taken: frame -> masks of other tracks."""
    a, fails, saved = t0, 0, (tr.pts, tr.pf, tr.area, tr.last)
    tr.set_state(tr.masks[t0], fr.encode(t0))
    t = t0 - 1
    while t > stop and fails < args.back_stop:
        m = carry(tr, fr, a, t, args)
        if m is not None and any(iou(m, o) > 0.5 for o in taken.get(t, [])):
            m = None
        if m is None:
            fails += 1
        else:
            tr.masks[t] = m; tr.set_state(m, fr.encode(t)); a, fails = t, 0
        t -= 1
    tr.pts, tr.pf, tr.area, tr.last = saved                 # the forward state stays the forward one


def main(args):
    from sam_points import Sam
    run = Path(args.output) / args.name; det = run / "dyn" / args.det; out = run / "dyn" / args.tag; out.mkdir(parents=True, exist_ok=True)
    n = len(list((run / "frames").glob("*.jpg"))); n = min(n, args.frames or n)
    S = np.load(det / "frame_000000.npz")["pix"].shape[0]
    fr = Frames(run, S, Sam("cuda")); fr.det = det; fr.dbg_dir, fr.dbg_n = None, 0
    fr.hands = run / "hands" / args.hands if args.hands else None
    if args.debug:
        fr.dbg_dir = out / "debug"; fr.dbg_dir.mkdir(exist_ok=True)
    tracks, pend = [], []                                 # pend: (mask, t, hits) candidates waiting for a 2nd sighting
    log = {"born": 0, "revived": 0, "carried": 0, "absent": 0}
    for t in range(n):
        z = np.load(det / f"frame_{t:06d}.npz"); F = fr.encode(t)
        holds = []                                         # masks held at t
        for tr in tracks:                                  # 2 carry
            if tr.last_seen != t - 1:                      # lost: only a new detection revives it (1)
                continue
            m = carry(tr, fr, t - 1, t, args)
            if m is not None and any(iou(m, h) > 0.5 for h in holds):
                m = None
            if m is None:
                tr.absent += 1; log["absent"] += 1
            else:
                tr.masks[t] = m; tr.set_state(m, F); tr.last_seen, tr.absent = t, 0; holds.append(m); log["carried"] += 1
        # 1 birth: detected dynamic masks nobody holds, seen again at the carried place in 2 of 3 frames
        hand = fr.hand(t)                                  # hands are their own class (hand_mask.py), never an object
        cands = [one_piece((z["label"] == k) & ~hand) for k in z["dyn"]]
        cands = [c for c in cands if c.sum() >= args.min_area and not any((c & h).sum() > 0.5 * c.sum() for h in holds)]
        if t > 0:
            flb = fr.flow(t, t - 1)
            pend = [(warp(m, flb), t0, h) for m, t0, h in pend if t - t0 <= 2]
        new_pend = []
        for c in cands:
            match = [p for p in pend if iou(c, p[0]) >= 0.3]
            hits = 1 + max((p[2] for p in match), default=0)
            if hits >= 2:
                f = pooled(F, c); lost = [tr for tr in tracks if t - args.keep <= tr.last_seen < t and tr.look(f) >= args.relook]
                if lost:
                    tr = max(lost, key=lambda tr: tr.look(f)); tr.masks[t] = c; tr.set_state(c, F); log["revived"] += 1
                    gap_from = tr.last_seen; tr.last_seen, tr.absent = t, 0
                    run_back(tr, fr, t, gap_from, {}, args); fr.encode(t)
                else:
                    tracks.append(Track(len(tracks) + 1, t, c, F, args)); log["born"] += 1
                holds.append(c)
            else:
                new_pend.append((c, t, hits))
        pend = [p for p in pend if not any(iou(c, p[0]) >= 0.3 for c in cands)] + new_pend
        if t % 50 == 0:
            print(f"frame {t}: tracks {len(tracks)} (present {sum(tr.last_seen == t for tr in tracks)}), {log}", flush=True)
    # 5 back: from each track's first frame into the past
    taken = {}
    for tr in tracks:
        for t, m in tr.masks.items():
            taken.setdefault(t, []).append(m)
    for tr in tracks:
        first = min(tr.masks)
        own = {t: [m for m in ms if m is not tr.masks.get(t)] for t, ms in taken.items()}
        before = len(tr.masks); run_back(tr, fr, first, -1, own, args)
        for t in tr.masks:
            if t < first:
                taken.setdefault(t, []).append(tr.masks[t])
        print(f"track {tr.id}: first {first} -> {min(tr.masks)} (+{len(tr.masks) - before} frames back), {len(tr.masks)} frames", flush=True)
    # confirm: a track is dynamic when it was seen moving in >= --confirm frames over its life; others were born from
    #   a few false detections and then only followed a static surface
    pix = {t: np.load(det / f"frame_{t:06d}.npz")["pix"] for t in range(n)}
    nmov = {tr.id: sum((m & pix[t]).sum() >= 0.5 * m.sum() for t, m in tr.masks.items()) for tr in tracks}
    dropped = [tr.id for tr in tracks if nmov[tr.id] < args.confirm]
    tracks = [tr for tr in tracks if nmov[tr.id] >= args.confirm]
    print(f"confirmed {len(tracks)} tracks, dropped {len(dropped)} seen moving in < {args.confirm} frames: {dropped}", flush=True)
    # write: big first, smaller on top
    info = []
    for t in range(n):
        lab = np.zeros((S, S), np.uint16); mov = []
        pix = np.load(det / f"frame_{t:06d}.npz")["pix"]
        for tr in sorted([tr for tr in tracks if t in tr.masks], key=lambda tr: -tr.masks[t].sum()):
            m = tr.masks[t]; lab[m] = tr.id
            if (m & pix).sum() >= 0.5 * m.sum():
                mov.append(tr.id)
        np.savez_compressed(out / f"frame_{t:06d}.npz", label=lab, moving=np.array(mov, int), hand=fr.hand(t))
    for tr in tracks:
        info.append({"id": tr.id, "first": min(tr.masks), "last": max(tr.masks), "frames": len(tr.masks), "moving": int(nmov[tr.id])})
    json.dump({"params": vars(args), "log": log, "tracks": info, "dropped": dropped}, open(out / "tracks.json", "w"), indent=1)
    print(f"{len(tracks)} tracks, {log} -> {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--output", default=str(PERSIST_EGO / "output"))
    ap.add_argument("--det", default="fb2sam", help="dyn/<det>: dyn_mask.py --sam output")
    ap.add_argument("--tag", default="track")
    ap.add_argument("--k", type=int, default=4, help="prompt points per track")
    ap.add_argument("--bank", type=int, default=8, help="appearance templates per track")
    ap.add_argument("--snap", type=float, default=0.05, help="a feature cell this much more alike moves the point there")
    ap.add_argument("--look", type=float, default=0.6, help="present: template cos")
    ap.add_argument("--relook", type=float, default=0.75, help="revive: template cos")
    ap.add_argument("--keep", type=int, default=300, help="a lost track can be revived this many frames later")
    ap.add_argument("--back_stop", type=int, default=3, help="backward run stops after this many failures in a row")
    ap.add_argument("--confirm", type=int, default=10, help="a track is kept when seen moving in >= this many frames")
    ap.add_argument("--debug", action="store_true", help="save every SAM call (box, points, carried mask, candidates) to <tag>/debug")
    ap.add_argument("--hands", default="", help="hands/<tag> (hand_mask.py): hand pixels are taken out of every object mask")
    ap.add_argument("--center", action="store_true", help="carry with the box + its centre point (on the carried mask)")
    ap.add_argument("--box_only", action="store_true", help="carry with the box of the carried mask only (no points)")
    ap.add_argument("--pt_look", type=float, default=0.5, help="a carried point is kept when its feature cos >= this")
    ap.add_argument("--neg", type=int, default=4, help="negative points around the carried mask")
    ap.add_argument("--ring", type=int, default=8, help="negative points this many px outside the carried mask")
    ap.add_argument("--mov_share", type=float, default=0.3, help="the track counts as moving at a frame when this share of its carried mask is dynamic there")
    ap.add_argument("--pad", type=float, default=0.03, help="box = carried extent + this share each side")
    ap.add_argument("--min_iou", type=float, default=0.5, help="present: IoU with the flow-carried last mask")
    ap.add_argument("--grow", type=float, default=1.5, help="present: area within this factor of the carried last mask")
    ap.add_argument("--min_area", type=int, default=150)
    ap.add_argument("--frames", type=int, default=0, help="first n frames only (0 = all)")
    main(ap.parse_args())
