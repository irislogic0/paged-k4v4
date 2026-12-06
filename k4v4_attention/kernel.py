import triton
import triton.language as tl


@triton.autotune(
    configs=[
        triton.Config({}, num_warps=2, num_stages=2),
        triton.Config({}, num_warps=4, num_stages=2),
        triton.Config({}, num_warps=4, num_stages=3),
        triton.Config({}, num_warps=8, num_stages=2),
    ],
    key=["D", "BLK"],
)
@triton.jit
def paged_k4v4_kernel(
    Q, Kp, Ksc, Kzr, Vp, Vsc, Vzr, BT, Lens, Out, M, L,
    sm_scale, kv_groups,
    sqb, sqh, sqd, skp, skh, skl, skd, sksp, sksh, sksd,
    svp, svh, svl, svd, svsp, svsh, svsl, svsg,
    sbtb, sbtl, sob, soh, sos, sod, smb, smh, sms,
    D: tl.constexpr, BLK: tl.constexpr, SPLITS: tl.constexpr,
):
    b, hq, sid = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    hkv = hq // kv_groups
    clen = tl.load(Lens + b)
    tot_b = tl.cdiv(clen, BLK)
    bps = tl.cdiv(tot_b, SPLITS)
    sb, eb = sid * bps, tl.minimum((sid + 1) * bps, tot_b)

    if sb >= tot_b:
        tl.store(M + b * smb + hq * smh + sid * sms, -float("inf"))
        tl.store(L + b * smb + hq * smh + sid * sms, 0.0)
        tl.store(Out + b * sob + hq * soh + sid * sos + tl.arange(0, D) * sod, 0.0)
        return

    od2, ol = tl.arange(0, D // 2), tl.arange(0, BLK)
    gidx = (od2 * 2) // 32

    qe = tl.load(Q + b * sqb + hq * sqh + (od2 * 2) * sqd).to(tl.float32)
    qo = tl.load(Q + b * sqb + hq * sqh + (od2 * 2 + 1) * sqd).to(tl.float32)

    ae = tl.zeros([D // 2], dtype=tl.float32)
    ao = tl.zeros([D // 2], dtype=tl.float32)
    mi = -float("inf")
    li = 0.0

    for bi in range(sb, eb):
        pp = tl.load(BT + b * sbtb + bi * sbtl)
        ml = (bi * BLK + ol) < clen

        ksce = tl.load(Ksc + pp * sksp + hkv * sksh + (od2 * 2) * sksd).to(tl.float32)
        kzre = tl.load(Kzr + pp * sksp + hkv * sksh + (od2 * 2) * sksd).to(tl.float32)
        ksco = tl.load(Ksc + pp * sksp + hkv * sksh + (od2 * 2 + 1) * sksd).to(tl.float32)
        kzro = tl.load(Kzr + pp * sksp + hkv * sksh + (od2 * 2 + 1) * sksd).to(tl.float32)

        kb = tl.load(Kp + pp * skp + hkv * skh + ol[:, None] * skl + od2[None, :] * skd, mask=ml[:, None], other=0)
        ke = (kb & 0x0F).to(tl.float32) * ksce[None, :] + kzre[None, :]
        ko = ((kb >> 4) & 0x0F).to(tl.float32) * ksco[None, :] + kzro[None, :]

        sc = tl.where(ml, (tl.sum(ke * qe[None, :], 1) + tl.sum(ko * qo[None, :], 1)) * sm_scale, -float("inf"))
        mn = tl.maximum(mi, tl.max(sc, 0))
        al = tl.where(mi == -float("inf"), 0.0, tl.exp(mi - mn))
        p = tl.where(ml, tl.exp(sc - mn), 0.0)
        li, mi = li * al + tl.sum(p, 0), mn

        vb = tl.load(Vp + pp * svp + hkv * svh + ol[:, None] * svl + od2[None, :] * svd, mask=ml[:, None], other=0)
        vsc = tl.load(Vsc + pp * svsp + hkv * svsh + ol[:, None] * svsl + gidx[None, :] * svsg, mask=ml[:, None], other=1.0).to(tl.float32)
        vzr = tl.load(Vzr + pp * svsp + hkv * svsh + ol[:, None] * svsl + gidx[None, :] * svsg, mask=ml[:, None], other=0.0).to(tl.float32)

        ve = (vb & 0x0F).to(tl.float32) * vsc + vzr
        vo = ((vb >> 4) & 0x0F).to(tl.float32) * vsc + vzr

        ae = ae * al + tl.sum(p[:, None] * ve, 0)
        ao = ao * al + tl.sum(p[:, None] * vo, 0)

    tl.store(Out + b * sob + hq * soh + sid * sos + tl.arange(0, D) * sod, tl.interleave(ae, ao))
    tl.store(M + b * smb + hq * smh + sid * sms, mi)
    tl.store(L + b * smb + hq * smh + sid * sms, li)
