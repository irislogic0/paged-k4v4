import triton
import triton.language as tl

@triton.jit
def quantize_and_append_kv_kernel(
	K_in, V_in, Kp, Ksc, Kzr, Vp, Vsc, Vzr, BT, Lens,
	skb, skh, skl, skd, svb, svh, svl, svd,
	skp, skhl, skll, skdl, sksp, sksh, sksd,
	svp, svhl, svll, svdl, svsp, svsh, svsl, svsg,
	sbtb, sbtl, D: tl.constexpr, BLK: tl.constexpr,
):
	b, hkv, bi = tl.program_id(0), tl.program_id(1), tl.program_id(2)
	clen = tl.load(Lens + b)
	start = bi * BLK
	if start >= clen:
		return

	page_idx = tl.load(BT + b * sbtb + bi * sbtl)
	ol = tl.arange(0, BLK)
	od = tl.arange(0, D)
	od2 = tl.arange(0, D // 2)
	mask_l = (start + ol) < clen

	# KEYS: Asymmetric Per-Page Per-Channel 4-bit
	k = tl.load(K_in + b * skb + hkv * skh + (start + ol[:, None]) * skl + od[None, :] * skd, mask=mask_l[:, None], other=0.0).to(tl.float32)
	k_for_min = tl.where(mask_l[:, None], k, float('inf'))
	k_for_max = tl.where(mask_l[:, None], k, -float('inf'))
	kmin = tl.min(k_for_min, axis=0)
	kmax = tl.max(k_for_max, axis=0)
	kmin = tl.where(kmin == float('inf'), 0.0, kmin)
	kmax = tl.where(kmax == -float('inf'), 0.0, kmax)
	ksc = tl.maximum((kmax - kmin) / 15.0, 1e-6)
	kzr = kmin

	tl.store(Ksc + page_idx * sksp + hkv * sksh + od * sksd, ksc.to(tl.float16))
	tl.store(Kzr + page_idx * sksp + hkv * sksh + od * sksd, kzr.to(tl.float16))

	kq = tl.clamp(tl.extra.cuda.libdevice.round((k - kzr[None, :]) / ksc[None, :]), 0.0, 15.0).to(tl.uint8)
	kq_e, kq_o = tl.split(tl.reshape(kq, [BLK, D // 2, 2]))
	tl.store(Kp + page_idx * skp + hkv * skhl + ol[:, None] * skll + od2[None, :] * skdl, (kq_e & 0x0F) | ((kq_o & 0x0F) << 4), mask=mask_l[:, None])

	# VALUES: Asymmetric Per-Token Group-32 4-bit (maksymalna precyzja bez rozmywania po stronie!)
	v = tl.load(V_in + b * svb + hkv * svh + (start + ol[:, None]) * svl + od[None, :] * svd, mask=mask_l[:, None], other=0.0).to(tl.float32)
	v_grp = tl.reshape(v, [BLK, D // 32, 32])
	vmin = tl.min(v_grp, axis=2)
	vmax = tl.max(v_grp, axis=2)
	vsc = tl.maximum((vmax - vmin) / 15.0, 1e-6)
	vzr = vmin

	og = tl.arange(0, D // 32)
	tl.store(Vsc + page_idx * svsp + hkv * svsh + ol[:, None] * svsl + og[None, :] * svsg, vsc.to(tl.float16), mask=mask_l[:, None])
	tl.store(Vzr + page_idx * svsp + hkv * svsh + ol[:, None] * svsl + og[None, :] * svsg, vzr.to(tl.float16), mask=mask_l[:, None])

	vq = tl.clamp(tl.extra.cuda.libdevice.round((v_grp - vzr[:, :, None]) / vsc[:, :, None]), 0.0, 15.0).to(tl.uint8)
	vq_flat = tl.reshape(vq, [BLK, D])
	vq_e, vq_o = tl.split(tl.reshape(vq_flat, [BLK, D // 2, 2]))
	tl.store(Vp + page_idx * svp + hkv * svhl + ol[:, None] * svll + od2[None, :] * svdl, (vq_e & 0x0F) | ((vq_o & 0x0F) << 4), mask=mask_l[:, None])
