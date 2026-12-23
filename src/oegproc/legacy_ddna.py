"""Legacy packed normal/gloss adapter, scoped to explicit SpecGloss DDS bindings."""
import hashlib

import cv2
import numpy as np

from .bitstream import (
    CHF_ALPHA, CHF_AO, CHF_DDNA, CHF_DIFF, CHF_DISPL, CHF_EMI, CHF_GLOSS_VAR,
    CHF_ROUGH_VAR, CHF_SPEC, CHF_SPEC_COLOR, CHF_SPEC_VAR,
)


def specgloss_to_metalrough(diffuse_rgb, specular_rgb, glossiness):
    """Convert effective SpecGloss values using the glTF dielectric F0 model."""
    diffuse = np.asarray(diffuse_rgb, dtype=np.float32)
    specular = np.asarray(specular_rgb, dtype=np.float32)
    gloss = np.asarray(glossiness, dtype=np.float32)
    if diffuse.shape[-1] != 3 or specular.shape != diffuse.shape or gloss.shape != diffuse.shape[:-1]:
        raise ValueError("SpecGloss arrays must be RGB/RGB/scalar with matching leading dimensions")
    if not (np.isfinite(diffuse).all() and np.isfinite(specular).all() and np.isfinite(gloss).all()):
        raise ValueError("SpecGloss arrays must be finite")

    dielectric = np.float32(0.04)
    luminance = np.array([0.3, 0.59, 0.11], dtype=np.float32)
    specular_strength = np.max(specular, axis=-1)
    one_minus_specular = np.clip(1.0 - specular_strength, 0.0, 1.0)
    diffuse_brightness = np.sum(diffuse * luminance, axis=-1)
    specular_brightness = np.sum(specular * luminance, axis=-1)
    a = dielectric
    b = diffuse_brightness * one_minus_specular / (1.0 - dielectric) + specular_brightness - 2.0 * dielectric
    c = dielectric - specular_brightness
    discriminant = np.maximum(b * b - 4.0 * a * c, 0.0)
    metallic = np.clip((-b + np.sqrt(discriminant)) / (2.0 * a), 0.0, 1.0)

    one_minus_metallic = 1.0 - metallic
    base_from_diffuse = (
        diffuse * (one_minus_specular / (1.0 - dielectric))[..., None]
        / np.maximum(one_minus_metallic, 1e-6)[..., None]
    )
    base_from_specular = (
        specular - dielectric * one_minus_metallic[..., None]
    ) / np.maximum(metallic, 1e-6)[..., None]
    blend = metallic * metallic
    base_color = np.clip(
        base_from_specular * blend[..., None] + base_from_diffuse * (1.0 - blend[..., None]),
        0.0,
        1.0,
    )
    roughness = np.clip(1.0 - gloss, 0.04, 1.0)
    return base_color.astype(np.float32), roughness.astype(np.float32), metallic.astype(np.float32)


def is_ddna_material(gltf, bindings, workflow):
    normal = bindings.get("nm")
    if workflow != "specular_glossiness" or not normal:
        return False
    ext = gltf["textures"][normal.texture].get("extensions", {})
    uri = gltf["images"][normal.image].get("uri", "")
    return "MSFT_texture_dds" in ext and uri.lower().endswith("_ddna.dds")


def ddna_images(material):
    roles = {"bc": "diff", "mr": "spec", "nm": "ddna", "em": "em", "oc": "oc"}
    return {roles[k]: b.image for k, b in material.bindings.items() if k in roles}


def load_ddna_maps(scene, entry, billed, slot_hashes, is_alpha_mode, _resolve_native_or_capped_hw):
    raw_imgs = {}
    max_h = max_w = 0
    orig_bytes = sum(scene.image_byte_length(i) for i in billed)
    for sfx, im_idx in entry["sfx_images"].items():
        rgba, _ = scene.load_image_rgba(im_idx)
        raw_imgs[sfx] = rgba
        h_im = hashlib.md5(rgba.tobytes()).hexdigest()[:16]
        if sfx == "diff":
            slot_hashes["bc"] = h_im
        elif sfx == "ddna":
            slot_hashes["nm"] = h_im
        elif sfx == "spec":
            slot_hashes["mr"] = h_im
        max_h = max(max_h, rgba.shape[0])
        max_w = max(max_w, rgba.shape[1])

    He, We = _resolve_native_or_capped_hw(max_h, max_w)
    ch_flags = 0

    if "diff" in raw_imgs:
        ch_flags |= CHF_DIFF
        d_rgba = cv2.resize(raw_imgs.pop("diff"), (We, He), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        diff_f = d_rgba[..., :3]
        if is_alpha_mode and float(d_rgba[..., 3].min()) < 1.0:
            ch_flags |= CHF_ALPHA
            alpha_f = d_rgba[..., 3]
        else:
            alpha_f = np.ones((He, We), dtype=np.float32)
    else:
        has_em = any(k in raw_imgs for k in ("emi", "em", "emt", "emmitance"))
        diff_f = np.full((He, We, 3), 0.12 if has_em else 0.56, dtype=np.float32)
        alpha_f = np.ones((He, We), dtype=np.float32)

    if "ddna" in raw_imgs:
        ch_flags |= CHF_DDNA
        dn = cv2.resize(raw_imgs.pop("ddna"), (We, He), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        nx_f = dn[..., 0] * 2.0 - 1.0
        ny_f = dn[..., 1] * 2.0 - 1.0
        gloss_f = dn[..., 3]
        if float(gloss_f.std()) > 0.008:
            ch_flags |= CHF_GLOSS_VAR | CHF_ROUGH_VAR
    else:
        nx_f = np.zeros((He, We), dtype=np.float32)
        ny_f = np.zeros((He, We), dtype=np.float32)
        gloss_f = np.full((He, We), 0.52, dtype=np.float32)

    if "spec" in raw_imgs:
        ch_flags |= CHF_SPEC
        spec_f = cv2.resize(raw_imgs.pop("spec")[..., :3], (We, He), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        if float(spec_f.std()) > 0.012:
            ch_flags |= CHF_SPEC_VAR
        if float(np.abs(spec_f[..., 0] - spec_f[..., 2]).mean()) > 0.025:
            ch_flags |= CHF_SPEC_COLOR
    else:
        spec_f = np.full((He, We, 3), 56.0 / 255.0, dtype=np.float32)

    rough_f = np.clip(1.0 - gloss_f, 0.04, 1.0)
    spec_l = spec_f.mean(axis=-1)
    diff_l = np.maximum(diff_f.mean(axis=-1), 0.25)
    metal_f = np.clip((spec_l - 0.22) / np.maximum(diff_l - 0.22, 0.15), 0.0, 1.0)
    ao_f = np.ones((He, We), dtype=np.float32)
    if "oc" in raw_imgs:
        ao_f = cv2.resize(raw_imgs["oc"][..., 0], (We, He), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        ch_flags |= CHF_AO

    emi_src = None
    for ek in ("emi", "em", "emt", "emmitance"):
        if ek in raw_imgs:
            emi_src = raw_imgs.pop(ek)
            break
    if emi_src is not None:
        emi_f = cv2.resize(emi_src[..., :3], (We, He), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        del emi_src
        if float(emi_f.max()) > 0.015:
            ch_flags |= CHF_EMI
    else:
        emi_f = np.zeros((He, We, 3), dtype=np.float32)

    if "displ" in raw_imgs:
        displ_f = cv2.resize(raw_imgs.pop("displ")[..., 0], (We, He), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        if float(displ_f.std()) > 0.008:
            ch_flags |= CHF_DISPL
    else:
        displ_f = np.zeros((He, We), dtype=np.float32)
    raw_imgs.clear()
    return (He, We, max_h, max_w, ch_flags, orig_bytes, diff_f, alpha_f, nx_f, ny_f,
            rough_f, metal_f, ao_f, gloss_f, spec_f, emi_f, displ_f)
