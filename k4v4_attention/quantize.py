import torch
import triton
import triton.language as tl

@triton.jit
def quantize_and_append_kv_kernel(
	K_in, V_in, Kp, Ksc, Kzr, Vp, Vsc, Vzr, BT, Lens,
	skb, skh, skl, skd, svb, svh, svl, svd,
	skp, skhl, skll, skdl, sksp, sksh, sksd,
	svp, svhl, svll, svdl, svsp, svsh, svsg,
	sbtb, sbtl, D: tl.constexpr, BLK: tl.constexpr,
):
	b, hkv, lbid = tl.program_id(0), tl.program_id(1), tl.program_id(2)
	clen = tl.load(Lens + b)
	sl = lbid * BLK
	if sl >= clen:
		return
	pp = tl.load(BT + b * sbtb + lbid * sbtl)
	ol = tl.arange(0, BLK)
	ml = (sl + ol) < clen
	od2 = tl.arange(0, D // 2)

	# --- KEYS: Asymmetric Per-Channel 4-bit ---
	ke = tl.load(K_in + b * skb + hkv * skh + (sl + ol[:, None]) * skl + (od2[None, :] * 2) * skd, mask=ml[:, None], other=0.0).to(tl.float32)
	ko = tl.load(K_in + b * skb + hkv * skh + (sl + ol[:, None]) * skl + (od2[None, :] * 2 + 1) * skd, mask=ml[:, None], other=0.0).to(tl.float32)
	kemin = tl.min(tl.where(ml[:, None], ke, float('inf')), axis=0)
	kemax = tl.max(tl.where(ml[:, None], ke, -float('inf')), axis=0)
	ksce = tl.maximum((kemax - kemin) / 15.0, 1e-6)
	qe = tl.extra.cuda.libdevice.rint(tl.clamp((ke - kemin[None, :]) / ksce[None, :], 0.0, 15.0)).to(tl.uint8)
	komin = tl.min(tl.where(ml[:, None], ko, float('inf')), axis=0)
	komax = tl.max(tl.where(ml[:, None], ko, -float('inf')), axis=0)
	ksco = tl.maximum((komax - komin) / 15.0, 1e-6)
	qo = tl.extra.cuda.libdevice.rint(tl.clamp((ko - komin[None, :]) / ksco[None, :], 0.0, 15.0)).to(tl.uint8)
	tl.store(Kp + pp * skp + hkv * skhl + ol[:, None] * skll + od2[None, :] * skdl, qe | (qo << 4), mask=ml[:, None])
	tl.store(Ksc + pp * sksp + hkv * sksh + (od2 * 2) * sksd, ksce.to(tl.float16))
	tl.store(Kzr + pp * sksp + hkv * sksh + (od2 * 2) * sksd, kemin.to(tl.float16))
	tl.store(Ksc + pp * sksp + hkv * sksh + (od2 * 2 + 1) * sksd, ksco.to(tl.float16))
	tl.store(Kzr + pp * sksp + hkv * sksh + (od2 * 2 + 1) * sksd, komin.to(tl.float16))

	# --- VALUES: Asymmetric Per-Page Group-32 4-bit (v3.0 Fast Metadata) ---
	og = tl.arange(0, D // 32)
	o32_2 = tl.arange(0, 16)
	ve = tl.load(V_in + b * svb + hkv * svh + (sl + ol[:, None, None]) * svl + (og[None, :, None] * 32 + o32_2[None, None, :] * 2) * svd, mask=ml[:, None, None], other=0.0).to(tl.float32)
	vo = tl.load(V_in + b * svb + hkv * svh + (sl + ol[:, None, None]) * svl + (og[None, :, None] * 32 + o32_2[None, None, :] * 2 + 1) * svd, mask=ml[:, None, None], other=0.0).to(tl.float32)
	vmin = tl.minimum(tl.min(tl.min(tl.where(ml[:, None, None], ve, float('inf')), axis=0), axis=1), tl.min(tl.min(tl.where(ml[:, None, None], vo, float('inf')), axis=0), axis=1))
	vmax = tl.maximum(tl.max(tl.max(tl.where(ml[:, None, None], ve, -float('inf')), axis=0), axis=1), tl.max(tl.max(tl.where(ml[:, None, None], vo, -float('inf')), axis=0), axis=1))
	vsc = tl.maximum((vmax - vmin) / 15.0, 1e-6)
	qve = tl.extra.cuda.libdevice.rint(tl.clamp((ve - vmin[None, :, None]) / vsc[None, :, None], 0.0, 15.0)).to(tl.uint8)
	qvo = tl.extra.cuda.libdevice.rint(tl.clamp((vo - vmin[None, :, None]) / vsc[None, :, None], 0.0, 15.0)).to(tl.uint8)
	tl.store(Vp + pp * svp + hkv * svhl + ol[:, None, None] * svll + (og[None, :, None] * 16 + o32_2[None, None, :]) * svdl, qve | (qvo << 4), mask=ml[:, None, None])
	tl.store(Vsc + pp * svsp + hkv * svsh + og * svsg, vsc.to(tl.float16))
	tl.store(Vzr + pp * svsp + hkv * svsh + og * svsg, vmin.to(tl.float16))