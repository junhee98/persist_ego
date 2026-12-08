"""Open-vocabulary text queries on the joint 3DGS (gs_joint.py) with per-id SigLIP2 embeddings (lang_ids.py), ADT only.
Every eval frame (gs_exp.py's valid + test) renders the instance feature; each pixel takes the id of the nearest
prototype (dynamic objects placed at the frame's pose). A text query (an ADT category, "a photo of a <category>.")
selects the id whose embedding is the most similar (top-1); its pixels are the predicted mask, scored by IoU against
the category's GT pixels summed over the frames where the category is visible (>= 0.2 % of the image).
Also: top-1 hit (most of the chosen id's pixels on that category) and the oracle id (the best single id for the
category: what perfect language matching could reach with these ids). Writes gs/<model>/lang_eval.json."""
import argparse, json
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from gs_compose import qmul

PERSIST_EGO = Path(__file__).resolve().parents[1]
FS = 256


def main(args):
    from gsplat import rasterization
    from eval_sam31 import load_gt_mask
    dev = "cuda"; run = Path(args.output) / args.name; mdir = run / "gs" / args.model
    fj = json.load(open(run / "frames/frames.json")); seq = next((PERSIST_EGO / "dataset").glob(f"*/processed/{fj['seq']}"))
    inst = json.load(open(seq / "instances.json")); tfm = {x["image_path"]: x for x in json.load(open(seq / "transforms.json"))["frames"]}
    c2w = np.loadtxt(run / "da3/camera_poses.txt").reshape(-1, 4, 4).astype(np.float32); n = len(c2w)
    K = np.load(run / "da3/results_output/frame_0.npz")["intrinsics"] * np.array([FS / 504, FS / 504, 1], np.float32)[:, None]
    sc = json.load(open(run / f"scene/{args.scene}/scene.json"))["ids"]; ids_sorted = np.array(sorted(int(i) for i in sc))
    L = np.load(run / f"scene/{args.scene}/lang_{args.lang}.npz"); lid, lemb, texts, temb = L["ids"], L["emb"], list(L["texts"]), L["text_emb"]
    g = np.load(mdir / "gaussians.npz"); ow = g["owner"].round().astype(int)
    P = {k: torch.tensor(g[k], dtype=torch.float32, device=dev) for k in ("means", "quats", "scales", "opacities", "feat", "protos")}
    poses = {}
    for i in np.unique(ow[ow > 0]):
        z = np.load(run / f"gsdyn/{i}/object.npz"); fr = z["frames"]
        poses[i] = (fr, z["poses"])
    owt = torch.tensor(ow, device=dev)
    def ids_at(t):
        m, q = P["means"].clone(), P["quats"] / P["quats"].norm(dim=1, keepdim=True); o = torch.sigmoid(P["opacities"]).clone()
        for i, (fr, ps) in poses.items():
            sel = owt == i
            if not (fr[0] <= t <= fr[-1]):
                o[sel] = 0; continue
            T = ps[int(np.argmin(np.abs(fr - t)))]; R = torch.tensor(T[:3, :3], dtype=torch.float32, device=dev)
            m[sel] = P["means"][sel] @ R.T + torch.tensor(T[:3, 3], dtype=torch.float32, device=dev)
            qq = torch.tensor(Rotation.from_matrix(T[:3, :3]).as_quat()[[3, 0, 1, 2]], dtype=torch.float32, device=dev); q[sel] = qmul(qq[None], q[sel])
        f, a, _ = rasterization(m, q, torch.exp(P["scales"]), o, P["feat"], torch.linalg.inv(torch.tensor(c2w[t], device=dev))[None],
                                torch.tensor(K, device=dev)[None], FS, FS, near_plane=0.05)
        lab = ids_sorted[torch.cdist(f[0].reshape(-1, f.shape[-1]), P["protos"]).argmin(1).cpu().numpy()].reshape(FS, FS)
        return np.where(a[0, ..., 0].cpu().numpy() > 0.5, lab, 0)
    seen = np.arange(int(0.8 * n)); evf = np.concatenate([seen[2::5], np.arange(int(0.8 * n), n)[::2]])[::args.every]
    cat_of = {int(k): v["category"] for k, v in inst.items()}
    inter, union, onid, idpix = {}, {}, {}, {}
    cats_vis = set()
    with torch.no_grad():
        for t in evf:
            t = int(t); pred = ids_at(t)
            gt = load_gt_mask(seq, tfm[fj["frames"][t]["src_image"]]["segmentation_path"], fj["crop_box"], 1); r = np.arange(FS) * gt.shape[0] // FS; gt = gt[np.ix_(r, r)]
            gcat = np.vectorize(lambda u: cat_of.get(int(u), ""))(gt)
            for c in np.unique(gcat):
                if c and (gcat == c).mean() >= 0.002:
                    cats_vis.add(c)
            for c in set(texts) & set(np.unique(gcat).tolist()):
                gm = gcat == c
                for i in np.unique(pred[gm]):
                    if i:
                        k = (c, int(i)); onid[k] = onid.get(k, 0) + int((pred[gm] == i).sum())
            for i, cnt in zip(*np.unique(pred[pred > 0], return_counts=True)):
                idpix[int(i)] = idpix.get(int(i), 0) + int(cnt)
            for c in texts:
                gm = gcat == c; union.setdefault(c, {}); inter.setdefault(c, {})
                union[c]["gt"] = union[c].get("gt", 0) + int(gm.sum())
    res = {}; hits, ious, oious = [], [], []
    emb_of = {int(i): e for i, e in zip(lid, lemb)}
    cand = [int(i) for i in ids_sorted if int(i) in emb_of and idpix.get(int(i), 0) > 0]
    E = np.stack([emb_of[i] for i in cand])
    for c in sorted(cats_vis & set(texts)):
        s = E @ temb[texts.index(c)]; i = cand[int(np.argmax(s))]
        gtp = union[c]["gt"]; tp = onid.get((c, i), 0); iou = tp / max(1, gtp + idpix.get(i, 0) - tp)
        best = max(((onid.get((c, j), 0) / max(1, gtp + idpix.get(j, 0) - onid.get((c, j), 0))), j) for j in cand)
        hit = tp >= 0.5 * idpix.get(i, 0)
        res[c] = {"id": i, "iou": round(iou, 3), "hit": bool(hit), "oracle_id": best[1], "oracle_iou": round(best[0], 3)}
        ious.append(iou); oious.append(best[0]); hits.append(hit)
    # vocabulary assignment: each id takes its most similar category among the sequence's (a category may hold many
    #   instances: books, shelves); a category's mask is the union of its ids
    vis = sorted(cats_vis & set(texts)); Tv = np.stack([temb[texts.index(c)] for c in vis]); lab_of = {i: vis[int(np.argmax(Tv @ emb_of[i]))] for i in cand}
    vio = []
    for c in vis:
        ids_c = [i for i in cand if lab_of[i] == c]; tp = sum(onid.get((c, i), 0) for i in ids_c); pp = sum(idpix.get(i, 0) for i in ids_c)
        vio.append(tp / max(1, union[c]["gt"] + pp - tp)); res[c]["vocab_iou"] = round(vio[-1], 3)
    out = {"categories": len(ious), "miou_top1": float(np.mean(ious)), "top1_hit": float(np.mean(hits)), "miou_oracle_id": float(np.mean(oious)),
           "miou_vocab": float(np.mean(vio)),
           "frames": len(evf), "per_category": res}
    print(json.dumps({k: v for k, v in out.items() if k != "per_category"}), flush=True)
    json.dump(out, open(mdir / "lang_eval.json", "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--output", default=str(PERSIST_EGO / "output"))
    ap.add_argument("--model", default="joint")
    ap.add_argument("--scene", default="scene")
    ap.add_argument("--lang", default="siglip2-so400m-patch14-384")
    ap.add_argument("--every", type=int, default=2)
    main(ap.parse_args())
