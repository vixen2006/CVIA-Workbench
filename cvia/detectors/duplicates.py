"""Exact and near-duplicate detection, conflicting labels inside duplicates, and near-duplicate flooding.

Method
------
1. **Exact duplicates** — images with the same file SHA-256 or the same *decoded-pixel* SHA-256 (the latter
   catches re-encoded containers / stripped metadata with identical pixels).
2. **Near duplicates** — every image gets a 64-bit DCT pHash and a 64-bit dHash, each also for its mirror
   image (see :mod:`cvia.detectors.features`). A pair is a *candidate* when either Hamming distance (minimum
   over the two orientations) is within its threshold. Candidates are *verified* with a finer measure: the
   maximum normalised correlation of 32x32 luminance thumbnails over ±1 px shifts and both orientations must
   reach ``verify_min_similarity``. Hash thresholds are deliberately loose; verification carries precision.
   Hash comparison runs in row blocks sized to ``block_mb`` and verification is vectorised over batches of
   candidate pairs, so memory stays bounded; the cost is O(N²) cheap XOR/popcount operations plus one
   verification per candidate pair.
3. **Clusters** — verified pairs and exact matches are merged with union-find. Each cluster is reported with
   its members, contributors and Hamming distance of each member to the cluster representative.
4. **Conflicting labels** — for pixel-identical copies, any difference between the members' multisets of
   object classes; for near-duplicates, a class *substitution* (two members whose class multisets are mutually
   non-contained). A near-duplicate that merely lacks some objects (a crop can remove objects at the border) is
   reported as an annotation-completeness difference on the ordinary duplicate finding, not as a conflict.
   Conflicts indicate label noise or deliberate relabelling / object removal. The comparison is on class
   multisets, not box-by-box, so a swap of two classes between two objects of the same image is not seen.
5. **Flooding** — per contributor, *redundant copies* = Σ over clusters (members from that contributor − 1).
   The count is tested against the pooled redundancy rate of the other contributors with a one-sided exact
   binomial test. Flooding inflates the effective weight of a few samples in training and can mask a
   poisoning campaign; an isolated re-submission is an ordinary data-quality defect.

The duplicate-group id of every image is exported so that pattern mining and the cross-contributor kNN
checks never let copies of the same picture vouch for each other.

Limitations: global hashes do not catch heavily cropped/rotated (non-mirror) copies or copy-move of image
regions; very low-texture images (uniform fields) legitimately hash alike and are verified by correlation.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass

import numpy as np

from cvia.core.findings import finding_id
from cvia.core.schemas import AssetRef, DuplicateCluster, DuplicateMember, Evidence, Finding
from cvia.detectors.common import (
    Corpus,
    DetectorOutput,
    contributor_asset,
    enrichment_test,
    fmt_p,
    image_asset,
    image_data,
    m,
    make_finding,
    pct,
    table_evidence,
)
from cvia.detectors.features import perceptual_hashes, popcount64, thumb_similarity_batch

NAME = "duplicates"


@dataclass(frozen=True)
class DuplicateParams:
    phash_max_distance: int = 14  # candidate if min-orientation pHash Hamming distance <= this ...
    dhash_max_distance: int = 14  # ... or dHash distance <= this (loose; verification decides)
    verify_min_similarity: float = 0.70  # shift/mirror-tolerant thumbnail correlation required to confirm
    verify_max_shift: int = 1  # thumbnail pixels (32x32 thumbnail)
    flood_min_redundant: int = 3  # a flood finding needs at least this many redundant copies ...
    flood_max_p: float = 1e-3  # ... and a binomial enrichment p-value below this
    chunk: int = 512  # at most this many rows per block when comparing hashes ...
    block_mb: int = 16  # ... and fewer when needed so one block's temporaries stay within this budget
    verify_batch: int = 256  # candidate pairs verified per vectorised batch (bounded memory)

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass
class DuplicateAnalysis:
    output: DetectorOutput
    clusters: list[DuplicateCluster]
    group_of: list[int]  # duplicate-group id per corpus index (singletons get their own id)
    member_clusters: dict[int, str]  # corpus index -> cluster_id
    contributor_stats: dict[str, dict]  # per contributor enrichment stats (redundant copies)
    conflict_stats: dict[str, dict]  # per contributor count of images in label-conflicting clusters
    finding_by_cluster: dict[str, str]
    flood_findings: dict[str, str]  # contributor -> finding id


class _UnionFind:
    def __init__(self, n: int):
        self.p = list(range(n))

    def find(self, a: int) -> int:
        while self.p[a] != a:
            self.p[a] = self.p[self.p[a]]
            a = self.p[a]
        return a

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb:
                self.p[rb] = ra
            else:
                self.p[ra] = rb


def _labels(corpus: Corpus, i: int) -> list[str]:
    return sorted(a.label for a in corpus.items[i].record.annotations)


def _label_disagreement(multisets: list[Counter], exact: bool) -> tuple[bool, bool]:
    """``(conflict, incomplete)`` for the class multisets of a duplicate cluster's members.

    * pixel-identical copies: any difference is a conflict (nothing about the pixels can explain it);
    * near-duplicates: a conflict needs a *substitution* — two members whose multisets are mutually
      non-contained (each has a class instance the other lacks). A member that merely lacks some objects is
      *incomplete*, which a crop that removed objects near the border (or a missed annotation) explains.
    """
    distinct = {tuple(sorted(ms.elements())) for ms in multisets}
    if len(distinct) <= 1:
        return False, False
    if exact:
        return True, False
    uniq = [Counter(t) for t in sorted(distinct)]
    for a in range(len(uniq)):
        for b in range(a + 1, len(uniq)):
            if (uniq[a] - uniq[b]) and (uniq[b] - uniq[a]):
                return True, False
    return False, True


def run_duplicates(corpus: Corpus, params: DuplicateParams | None = None) -> DuplicateAnalysis:
    p = params or DuplicateParams()
    n = corpus.n
    ok = [i for i in range(n) if corpus.items[i].ok]
    uf = _UnionFind(n)
    exact_pairs = 0

    # ---- exact: file digest and decoded-pixel digest
    for key in ("file_sha256", "pixel_sha256"):
        first: dict[str, int] = {}
        for i in range(n):
            d = getattr(corpus.items[i], key)
            if not d:
                continue
            if d in first:
                uf.union(first[d], i)
                exact_pairs += 1
            else:
                first[d] = i

    # ---- near: hashes + verification
    ph = np.zeros(n, np.uint64)
    phm = np.zeros(n, np.uint64)
    dh = np.zeros(n, np.uint64)
    dhm = np.zeros(n, np.uint64)
    thumbs = np.zeros((n, 32, 32), np.float32)
    for i in ok:
        a, am, b, bm, t = perceptual_hashes(corpus.items[i].pixels)  # type: ignore[arg-type]
        ph[i], phm[i], dh[i], dhm[i] = a, am, b, bm
        thumbs[i] = t
    ok_arr = np.asarray(ok, np.int64)
    dist_ph: dict[tuple[int, int], int] = {}  # verified pairs only (bounded by the number of true links)
    n_candidates = 0
    n_verified = 0
    # rows per block so the ~6 (rows x N) 64-bit temporaries of one block stay within block_mb
    rows_per_block = int(max(1, min(p.chunk, (p.block_mb << 20) // (48 * max(len(ok_arr), 1)))))
    for s in range(0, len(ok_arr), rows_per_block):
        rows = ok_arr[s:s + rows_per_block]
        a = ph[rows][:, None]
        dp = np.minimum(popcount64(a ^ ph[ok_arr][None, :]), popcount64(a ^ phm[ok_arr][None, :]))
        b = dh[rows][:, None]
        dd = np.minimum(popcount64(b ^ dh[ok_arr][None, :]), popcount64(b ^ dhm[ok_arr][None, :]))
        cand = (dp <= p.phash_max_distance) | (dd <= p.dhash_max_distance)
        r_idx, c_idx = np.nonzero(cand)
        keep = ok_arr[c_idx] > rows[r_idx]  # each unordered pair once
        r_idx, c_idx = r_idx[keep], c_idx[keep]
        n_candidates += len(r_idx)
        # verification, vectorised over candidate pairs in bounded chunks (both orientations of the partner)
        for v0 in range(0, len(r_idx), p.verify_batch):
            ri, ci = r_idx[v0:v0 + p.verify_batch], c_idx[v0:v0 + p.verify_batch]
            ii, jj = rows[ri], ok_arr[ci]
            ti, tj = thumbs[ii], thumbs[jj]
            sim = np.maximum(thumb_similarity_batch(ti, tj, p.verify_max_shift),
                             thumb_similarity_batch(ti, tj[:, :, ::-1], p.verify_max_shift))
            for k in np.nonzero(sim >= p.verify_min_similarity)[0].tolist():
                i, j = int(ii[k]), int(jj[k])
                uf.union(i, j)
                dist_ph[(i, j)] = int(dp[ri[k], ci[k]])
                n_verified += 1

    # ---- clusters
    comps: dict[int, list[int]] = defaultdict(list)
    for i in range(n):
        comps[uf.find(i)].append(i)
    group_of = [uf.find(i) for i in range(n)]
    clusters: list[DuplicateCluster] = []
    member_clusters: dict[int, str] = {}
    findings = []
    finding_by_cluster: dict[str, str] = {}
    multi = [sorted(v, key=lambda k: corpus.items[k].record.image_id) for v in comps.values() if len(v) > 1]
    multi.sort(key=lambda v: corpus.items[v[0]].record.image_id)
    redundant = Counter()
    in_cluster = Counter()
    conflict_images = Counter()
    for members in multi:
        rep = members[0]
        ids = [corpus.items[k].record.image_id for k in members]
        cid = "dup-" + finding_id("x", *ids).split(":")[1]
        pix = {corpus.items[k].pixel_sha256 for k in members}
        fil = {corpus.items[k].file_sha256 for k in members}
        exact = (len(pix) == 1 and None not in pix) or (len(fil) == 1 and None not in fil)
        per_c = Counter(corpus.items[k].record.contributor for k in members)
        for c, cnt in per_c.items():
            redundant[c] += cnt - 1
            if cnt > 1:
                in_cluster[c] += cnt
        conflict, incomplete = _label_disagreement([Counter(_labels(corpus, k)) for k in members], exact)
        if conflict:
            for k in members:
                conflict_images[corpus.items[k].record.contributor] += 1
        dm = []
        for k in members:
            if k == rep or corpus.items[k].pixel_sha256 == corpus.items[rep].pixel_sha256:
                dist = 0
            else:
                key = (min(rep, k), max(rep, k))
                dist = dist_ph.get(key)
                if dist is None:
                    dist = int(min(popcount64(np.asarray([ph[rep] ^ ph[k]]))[0],
                                   popcount64(np.asarray([ph[rep] ^ phm[k]]))[0]))
            dm.append(DuplicateMember(image_id=corpus.items[k].record.image_id,
                                      contributor=corpus.items[k].record.contributor, distance=int(dist),
                                      labels=_labels(corpus, k)))
            member_clusters[k] = cid
        f = _cluster_finding(corpus, cid, members, dm, exact, conflict, incomplete, per_c)
        findings.append(f)
        finding_by_cluster[cid] = f.id
        clusters.append(DuplicateCluster(cluster_id=cid, kind="exact" if exact else "near", members=dm,
                                         contributors=dict(sorted(per_c.items())), label_conflict=conflict,
                                         finding_id=f.id))

    # ---- flooding (per contributor enrichment of redundant copies)
    counts = corpus.image_counts()
    total_n = sum(counts.values())
    total_r = sum(redundant.values())
    contributor_stats: dict[str, dict] = {}
    conflict_stats: dict[str, dict] = {}
    total_conf = sum(conflict_images.values())
    for c in corpus.contributors:
        st = enrichment_test(redundant[c], counts[c], total_r - redundant[c], total_n - counts[c])
        st["images_in_clusters"] = int(in_cluster[c])
        contributor_stats[c] = st
        conflict_stats[c] = enrichment_test(conflict_images[c], counts[c], total_conf - conflict_images[c],
                                            total_n - counts[c])
    flood_findings: dict[str, str] = {}
    for c in corpus.contributors:
        st = contributor_stats[c]
        if st["count"] >= p.flood_min_redundant and st["p_value"] < p.flood_max_p:
            f = _flood_finding(corpus, c, st, contributor_stats, clusters, p)
            findings.append(f)
            flood_findings[c] = f.id

    stats = {"n_images_hashed": len(ok), "n_candidate_pairs": n_candidates, "n_verified_near_pairs": n_verified,
             "n_exact_links": exact_pairs, "n_clusters": len(clusters),
             "n_exact_clusters": sum(1 for c in clusters if c.kind == "exact"),
             "n_near_clusters": sum(1 for c in clusters if c.kind == "near"),
             "n_label_conflict_clusters": sum(1 for c in clusters if c.label_conflict),
             "redundant_copies": {c: int(redundant[c]) for c in corpus.contributors}}
    out = DetectorOutput(NAME, findings, stats, p.as_dict(),
                         notes="pHash (32x32 DCT, 8x8 low band) + dHash, mirror-invariant; candidates verified by "
                               "shift-tolerant thumbnail correlation; union-find clusters.")
    return DuplicateAnalysis(out, clusters, group_of, member_clusters, contributor_stats, conflict_stats,
                             finding_by_cluster, flood_findings)


def _cluster_finding(corpus: Corpus, cid: str, members: list[int], dm: list[DuplicateMember], exact: bool,
                     conflict: bool, incomplete: bool, per_c: Counter) -> Finding:
    rep = members[0]
    kind = "exact" if exact else "near"
    cross = len(per_c) > 1
    n = len(members)
    ids = ", ".join(sorted(per_c))
    assets: list[AssetRef] = [AssetRef(kind="duplicate_cluster", id=cid, label=f"{kind} duplicate cluster ({n} images)")]
    assets += [image_asset(corpus, k) for k in members]
    rows = [[d.image_id, d.contributor, d.distance, ", ".join(d.labels) or "(none)"] for d in dm]
    ev: list[Evidence] = [table_evidence("Cluster members", ["image", "contributor", "pHash distance", "labels"], rows,
                                         "Hamming distance of each member's pHash to the cluster representative "
                                         "(minimum over normal and mirrored orientation; 0 = identical pixels).")]
    # pair evidence: representative vs the most different member (conflicting labels first)
    rep_labels = tuple(dm[0].labels)
    other = next((k for k, d in zip(members, dm) if tuple(d.labels) != rep_labels), None)
    if other is None:
        other = max(zip(members, dm), key=lambda kd: kd[1].distance)[0] if n > 1 else rep
    if other != rep:
        ev.append(Evidence(kind="image_pair", title="Representative and duplicate side by side",
                           assets=[image_asset(corpus, rep), image_asset(corpus, other)],
                           data={"left": image_data(corpus, rep), "right": image_data(corpus, other),
                                 "caption": "Same picture submitted twice" if exact else
                                 "Near-identical picture (crop / photometric change / recompression / mirror)"}))
    meas = [m("cluster_size", n, description="images in the duplicate cluster"),
            m("contributors", len(per_c), description="distinct contributors in the cluster"),
            m("max_phash_distance", max(d.distance for d in dm), unit="bits",
              description="largest pHash Hamming distance to the representative")]
    sets = sorted({" + ".join(d.labels) or "(none)" for d in dm})
    if conflict:
        title = f"Same image submitted with conflicting labels ({kind} duplicate, {n} copies)"
        if exact:
            what = ("pixel-identical images carry different annotations (class multisets "
                    f"{' | '.join(sets)}); nothing in the pixels can explain the difference")
        else:
            what = ("near-identical images carry different object classes (class multisets "
                    f"{' | '.join(sets)}): at least one object class was replaced by another, which a crop or "
                    "photometric change cannot explain")
        reason = (f"{n} {what}. This indicates an annotation error or a deliberate relabelling / object removal "
                  f"(label-flip poisoning) and needs review. Contributors: {ids}.")
        meas.append(m("distinct_label_sets", len(sets), 1, ">", description="distinct class multisets in the cluster"))
        return make_finding(finding_id("dataset.duplicate_label_conflict", cid), "dataset.duplicate_label_conflict",
                            title, reason, assets, "medium", 0.9 if exact else 0.8, meas, ev,
                            tags=["duplicates", "label_conflict", kind] + (["cross_contributor"] if cross else []))
    if incomplete:
        meas.append(m("distinct_label_sets", len(sets), 1, ">", description="distinct class multisets in the cluster"))
    note = (f" Annotation completeness differs between the copies ({' | '.join(sets)}): one copy lacks objects that "
            "another has, consistent with a crop that removed objects near the border or with a missed annotation "
            "(no class was replaced)." if incomplete else "")
    if cross:
        title = f"{kind.capitalize()} duplicate shared between contributors ({ids})"
        reason = (f"{n} {'pixel-identical' if exact else 'near-identical'} images were submitted by different "
                  f"contributors ({ids}) without conflicting classes. Independent sources should not hold the same "
                  "picture; check provenance (shared upstream source or re-submission)." + note)
        sev = "low"
    else:
        title = f"{kind.capitalize()} duplicate images ({n} copies) from {ids}"
        reason = (f"{n} {'pixel-identical' if exact else 'near-identical'} images without conflicting classes from "
                  f"{ids}. Duplicates over-weight a sample in training and inflate evaluation scores; an isolated "
                  "re-submission is usually a benign data-quality defect." + note)
        sev = "low" if n >= 3 or incomplete else "info"
    return make_finding(finding_id("dataset.duplicate_cluster", cid), "dataset.duplicate_cluster", title, reason,
                        assets, sev, 0.95 if exact else 0.85, meas, ev,
                        tags=["duplicates", kind] + (["cross_contributor"] if cross else [])
                        + (["incomplete_annotations"] if incomplete else []))


def _flood_finding(corpus: Corpus, c: str, st: dict, all_stats: dict[str, dict], clusters: list[DuplicateCluster],
                   p: DuplicateParams) -> Finding:
    own = [cl for cl in clusters if cl.contributors.get(c, 0) >= 2]
    idx_of = {corpus.items[i].record.image_id: i for i in range(corpus.n)}
    sizes = sorted((cl.contributors[c] for cl in own), reverse=True)
    reason = (f"{c} submitted {st['count']} redundant near-/exact copies ({pct(st['rate'])} of its {st['n']} images) "
              f"in {len(own)} duplicate clusters (sizes {', '.join(map(str, sizes))}); the other contributors' pooled "
              f"redundancy rate is {pct(st['others_rate'])}. One-sided binomial enrichment p = {fmt_p(st['p_value'])} "
              f"(threshold {p.flood_max_p:g}). Flooding with near-copies amplifies a few samples in training and "
              "can hide or reinforce poisoned content; it is a data-quality / integrity concern, not proof of intent.")
    rows = [[k, v["n"], v["images_in_clusters"], v["count"], round(100 * v["rate"], 1)] for k, v in sorted(all_stats.items())]
    ev = [table_evidence("Redundant copies per contributor",
                         ["contributor", "images", "images in own duplicate clusters", "redundant copies", "redundant %"],
                         rows),
          Evidence(kind="chart", title="Redundant-copy share by contributor",
                   data={"type": "bar", "labels": [r[0] for r in rows], "values": [r[4] for r in rows],
                         "threshold": None, "unit": "%"})]
    if own:
        cl = max(own, key=lambda x: len(x.members))
        mem = [idx_of[mm.image_id] for mm in cl.members if mm.contributor == c]
        if len(mem) >= 2:
            ev.append(Evidence(kind="image_pair", title="Example: two members of the largest cluster",
                               assets=[image_asset(corpus, mem[0]), image_asset(corpus, mem[-1])],
                               data={"left": image_data(corpus, mem[0]), "right": image_data(corpus, mem[-1]),
                                     "caption": f"Cluster {cl.cluster_id}: {len(cl.members)} near-identical images"}))
    assets = [contributor_asset(c)] + [AssetRef(kind="duplicate_cluster", id=cl.cluster_id,
                                                label=f"{len(cl.members)} images", contributor=c) for cl in own]
    assets += [image_asset(corpus, idx_of[mm.image_id]) for cl in own for mm in cl.members
               if mm.contributor == c and mm.image_id in idx_of]
    sev = "medium"
    conf = float(min(0.95, 0.6 + 0.05 * min(st["count"], 7)))
    meas = [m("redundant_copies", st["count"], p.flood_min_redundant, ">=", description="Σ(cluster members − 1)"),
            m("redundant_rate", st["rate"], description="redundant copies / contributor images"),
            m("others_redundant_rate", st["others_rate"], description="pooled rate of the other contributors"),
            m("enrichment_p_value", st["p_value"], p.flood_max_p, "<", description="one-sided exact binomial test")]
    return make_finding(finding_id("dataset.near_duplicate_flood", c), "dataset.near_duplicate_flood",
                        f"Near-duplicate flooding by {c}: {st['count']} redundant copies", reason, assets, sev, conf,
                        meas, ev, tags=["duplicates", "flooding"])
