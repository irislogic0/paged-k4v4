import triton
import triton.language as tl


@triton.jit
def quantize_and_append_kv_kernel(
    K_in, V_in, Kp, Ksc, Kzr, Vp, Vsc, Vzr, BT, Lens,
    skib, skih, skil, skid, svib, svih, svil, svid,
    skp, skh, skl, skd, sksp, sksh, sksd,
    svp, svh, svl, svd, svsp, svsh, svsl, svsg,
    sbtb, sbtl,
    D: tl.constexpr, BLK: tl.constexpr,
):
    b, hkv, blk_idx = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    seq_len = tl.load(Lens + b)
    start_tok = blk_idx * BLK
    if start_tok >= seq_len:
        return
    phys_page = tl.load(BT + b * sbtb + blk_idx * sbtl)
    offs_l = tl.arange(0, BLK)
    mask_l = (start_tok + offs_l) < seq_len
    offs_d2 = tl.arange(0, D // 2)

    base_kin = K_in + b * skib + hkv * skih + (start_tok + offs_l[:, None]) * skil
    k_e = tl.load(base_kin + (offs_d2 * 2)[None, :] * skid, mask=mask_l[:, None], other=0.0).to(tl.float32)
    k_o = tl.load(base_kin + (offs_d2 * 2 + 1)[None, :] * skid, mask=mask_l[:, None], other=0.0).to(tl.float32)

    kmin_e = tl.min(tl.where(mask_l[:, None], k_e, 1e9), axis=0)
    kmax_e = tl.max(tl.where(mask_l[:, None], k_e, -1e9), axis=0)
    ksc_e = tl.maximum((kmax_e - kmin_e) / 15.0, 1e-6)

    kmin_o = tl.min(tl.where(mask_l[:, None], k_o, 1e9), axis=0)
    kmax_o = tl.max(tl.where(mask_l[:, None], k_o, -1e9), axis=0)
    ksc_o = tl.maximum((kmax_o - kmin_o) / 15.0, 1e-6)

    kq_e = tl.minimum(tl.maximum(tl.floor((k_e - kmin_e[None, :]) / ksc_e[None, :] + 0.5), 0.0), 15.0).to(tl.uint8)
    kq_o = tl.minimum(tl.maximum(tl.floor((k_o - kmin_o[None, :]) / ksc_o[None, :] + 0.5), 0.0), 15.0).to(tl.uint8)
    tl.store(Kp + phys_page * skp + hkv * skh + offs_l[:, None] * skl + offs_d2[None, :] * skd, kq_e | (kq_o << 4), mask=mask_l[:, None])
    tl.store(Ksc + phys_page * sksp + hkv * sksh + (offs_d2 * 2) * sksd, ksc_e)
    tl.store(Kzr + phys_page * sksp + hkv * sksh + (offs_d2 * 2) * sksd, kmin_e)
    tl.store(Ksc + phys_page * sksp + hkv * sksh + (offs_d2 * 2 + 1) * sksd, ksc_o)
    tl.store(Kzr + phys_page * sksp + hkv * sksh + (offs_d2 * 2 + 1) * sksd, kmin_o)

    NUM_GROUPS: tl.constexpr = D // 32
    offs_g, offs_p = tl.arange(0, NUM_GROUPS), tl.arange(0, 16)
    base_vin = V_in + b * svib + hkv * svih + (start_tok + offs_l[:, None, None]) * svil
    v_e = tl.load(base_vin + (offs_g[None, :, None] * 32 + offs_p[None, None, :] * 2) * svid, mask=mask_l[:, None, None], other=0.0).to(tl.float32)
    v_o = tl.load(base_vin + (offs_g[None, :, None] * 32 + offs_p[None, None, :] * 2 + 1) * svid, mask=mask_l[:, None, None], other=0.0).to(tl.float32)

    # Naprawione maskowanie min/max dla wartości V (chroni przed przekłamaniem skali przez wartości 0.0 poza sekwencją)
    v_e_min = tl.where(mask_l[:, None, None], v_e, 1e9)
    v_o_min = tl.where(mask_l[:, None, None], v_o, 1e9)
    v_e_max = tl.where(mask_l[:, None, None], v_e, -1e9)
    v_o_max = tl.where(mask_l[:, None, None], v_o, -1e9)

    v_min = tl.minimum(tl.min(v_e_min, axis=2), tl.min(v_o_min, axis=2))
    v_max = tl.maximum(tl.max(v_e_max, axis=2), tl.max(v_o_max, axis=2))
    v_sc = tl.maximum((v_max - v_min) / 15.0, 1e-6)

    vq_e = tl.minimum(tl.maximum(tl.floor((v_e - v_min[:, :, None]) / v_sc[:, :, None] + 0.5), 0.0), 15.0).to(tl.uint8)
    vq_o = tl.minimum(tl.maximum(tl.floor((v_o - v_min[:, :, None]) / v_sc[:, :, None] + 0.5), 0.0), 15.0).to(tl.uint8)
    tl.store(Vp + phys_page * svp + hkv * svh + offs_l[:, None] * svl + offs_d2[None, :] * svd, tl.reshape(vq_e | (vq_o << 4), [BLK, D // 2]), mask=mask_l[:, None])
    tl.store(Vsc + phys_page * svsp + hkv * svsh + offs_l[:, None] * svsl + offs_g[None, :] * svsg, v_sc, mask=mask_l[:, None])
    tl.store(Vzr + phys_page * svsp + hkv * svsh + offs_l[:, None] * svsl + offs_g[None, :] * svsg, v_min, mask=mask_l[:, None])
