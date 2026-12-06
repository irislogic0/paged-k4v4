import triton
import triton.language as tl


@triton.autotune(
    configs=[
        triton.Config({}, num_warps=4, num_stages=2),
        triton.Config({}, num_warps=4, num_stages=3),
        triton.Config({}, num_warps=8, num_stages=2),
    ],
    key=["D", "BLK"],
)
@triton.jit
def paged_k4v4_gqa_kernel(
    Q, Kp, Ksc, Kzr, Vp, Vsc, Vzr, BT, Lens, Out, M, L,
    sm_scale,
    sqb, sqh, sqd, skp, skh, skl, skd, sksp, sksh, sksd,
    svp, svh, svl, svd, svsp, svsh, svsl, svsg,
    sbtb, sbtl, sob, soh, sos, sod, smb, smh, sms,
    G: tl.constexpr, D: tl.constexpr, BLK: tl.constexpr, SPLITS: tl.constexpr,
):
    b, hkv, sid = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    clen = tl.load(Lens + b)
    tot_b = tl.cdiv(clen, BLK)
    bps = tl.cdiv(tot_b, SPLITS)
    sb, eb = sid * bps, tl.minimum((sid + 1) * bps, tot_b)

    G_PAD: tl.constexpr = 16 if G < 16 else G
    og = tl.arange(0, G_PAD)
    mask_g = og < G
    od = tl.arange(0, D)

    if sb >= tot_b:
        tl.store(M + b * smb + (hkv * G + og) * smh + sid * sms, -float("inf"), mask=mask_g)
        tl.store(L + b * smb + (hkv * G + og) * smh + sid * sms, 0.0, mask=mask_g)
        tl.store(Out + b * sob + (hkv * G + og[:, None]) * soh + sid * sos + od[None, :] * sod, 0.0, mask=mask_g[:, None])
        return

    od2 = tl.arange(0, D // 2)
    ol = tl.arange(0, BLK)
    gidx = (od2 * 2) // 32

    q_base = Q + b * sqb + (hkv * G + og[:, None]) * sqh
    qe = tl.load(q_base + (od2 * 2)[None, :] * sqd, mask=mask_g[:, None], other=0.0).to(tl.float16)
    qo = tl.load(q_base + (od2 * 2 + 1)[None, :] * sqd, mask=mask_g[:, None], other=0.0).to(tl.float16)

    acc_e = tl.zeros([G_PAD, D // 2], dtype=tl.float32)
    acc_o = tl.zeros([G_PAD, D // 2], dtype=tl.float32)
    mi = tl.full([G_PAD], -float("inf"), dtype=tl.float32)
    li = tl.zeros([G_PAD], dtype=tl.float32)

    for bi in range(sb, eb):
        pp = tl.load(BT + b * sbtb + bi * sbtl)
        ml = (bi * BLK + ol) < clen

        ksce = tl.load(Ksc + pp * sksp + hkv * sksh + (od2 * 2) * sksd).to(tl.float16)
        kzre = tl.load(Kzr + pp * sksp + hkv * sksh + (od2 * 2) * sksd).to(tl.float16)
        ksco = tl.load(Ksc + pp * sksp + hkv * sksh + (od2 * 2 + 1) * sksd).to(tl.float16)
        kzro = tl.load(Kzr + pp * sksp + hkv * sksh + (od2 * 2 + 1) * sksd).to(tl.float16)

        kb = tl.load(Kp + pp * skp + hkv * skh + ol[:, None] * skl + od2[None, :] * skd, mask=ml[:, None], other=0)
        ke = (kb & 0x0F).to(tl.float16) * ksce[None, :] + kzre[None, :]
        ko = ((kb >> 4) & 0x0F).to(tl.float16) * ksco[None, :] + kzro[None, :]

        sc = (tl.dot(qe, tl.trans(ke)) + tl.dot(qo, tl.trans(ko))) * sm_scale
        sc = tl.where(ml[None, :], sc, -float("inf"))

        mn = tl.maximum(mi, tl.max(sc, axis=1))
        al = tl.where(mi == -float("inf"), 0.0, tl.exp(mi - mn))
        p = tl.where(ml[None, :], tl.exp(sc - mn[:, None]), 0.0)
        li = li * al + tl.sum(p, axis=1)
        mi = mn

        vb = tl.load(Vp + pp * svp + hkv * svh + ol[:, None] * svl + od2[None, :] * svd, mask=ml[:, None], other=0)
        vsc = tl.load(Vsc + pp * svsp + hkv * svsh + ol[:, None] * svsl + gidx[None, :] * svsg, mask=ml[:, None], other=1.0).to(tl.float16)
        vzr = tl.load(Vzr + pp * svsp + hkv * svsh + ol[:, None] * svsl + gidx[None, :] * svsg, mask=ml[:, None], other=0.0).to(tl.float16)

        ve = (vb & 0x0F).to(tl.float16) * vsc + vzr
        vo = ((vb >> 4) & 0x0F).to(tl.float16) * vsc + vzr

        p_f16 = p.to(tl.float16)
        acc_e = acc_e * al[:, None] + tl.dot(p_f16, ve)
        acc_o = acc_o * al[:, None] + tl.dot(p_f16, vo)

    # Jawne i bezbłędne sklejenie parzystych i nieparzystych kanałów wzdłuż D!
    acc_full = tl.reshape(tl.join(acc_e, acc_o), [G_PAD, D])
    tl.store(Out + b * sob + (hkv * G + og[:, None]) * soh + sid * sos + od[None, :] * sod, acc_full, mask=mask_g[:, None])
    tl.store(M + b * smb + (hkv * G + og) * smh + sid * sms, mi, mask=mask_g)
    tl.store(L + b * smb + (hkv * G + og) * smh + sid * sms, li, mask=mask_g)

paged_k4v4_kernel = paged_k4v4_gqa_kernel
