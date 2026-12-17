#!/usr/bin/env python3
"""Build LangCore pack for Qianwen normal-proportion version from raw/ layers.
Registration from QA-16layers.md: all layers native-coordinate except headwear,
split into beret + 2 earrings:
  beret      crop(219,130,1041,1206) x0.34 cx=790 top=50
  earring_R  crop(579,1095,656,1334) x0.38 cx=792 top=368 (viewer-left)
  earring_L  crop(1095,1066,1171,1308) x0.38 cx=968 top=368 (viewer-right)
Bounds from alpha>128 bbox + 8px pad. Combined L/R layers split at x=878.
Face landmarks measured from raw layers: eyeR[827,347] eyeL[930,334]
mouth[879,405] chin y~455 -> chinHeight=(455-340)/104=1.11.
"""
import json
import os
import shutil

import numpy as np
from PIL import Image

BASE = os.path.expanduser("~/workspace/live2d-qianwen-normal")
RAW = os.path.join(BASE, "raw")
PACK = os.path.join(BASE, "pack")
CHAR = os.path.join(PACK, "characters", "qianwen")
W, H = 1752, 2336
SPLIT_X = 878


def load(name):
    return Image.open(os.path.join(RAW, name + ".png")).convert("RGBA")


def clean(im):
    a = np.array(im)
    a[a[:, :, 3] < 16, 3] = 0
    return Image.fromarray(a, "RGBA")


def bbox128(im):
    a = np.array(im)[:, :, 3]
    ys, xs = np.where(a > 128)
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def place_crop_scaled(src, box, scale, cx, top):
    crop = src.crop(box)
    w, h = int(round(crop.width * scale)), int(round(crop.height * scale))
    crop = crop.resize((w, h), Image.LANCZOS)
    canvas = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    canvas.alpha_composite(crop, (int(round(cx - w / 2)), int(top)))
    return canvas


def split_lr(im):
    left = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    right = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    left.alpha_composite(im.crop((0, 0, SPLIT_X, H)), (0, 0))
    right.alpha_composite(im.crop((SPLIT_X, 0, W, H)), (SPLIT_X, 0))
    return left, right  # viewer-left = character R, viewer-right = character L


def headwear_parts():
    src = load("headwear")
    # beret crop contains the top of earring_R; mask it out to avoid doubling
    beret_src = src.copy()
    a = np.array(beret_src)
    a[1050:, 540:700, 3] = 0
    beret_src = Image.fromarray(a, "RGBA")
    beret = place_crop_scaled(beret_src, (219, 130, 1041, 1206), 0.34, 790, 50)
    ear_r = place_crop_scaled(src, (579, 1095, 656, 1334), 0.38, 792, 368)
    ear_l = place_crop_scaled(src, (1095, 1066, 1171, 1308), 0.38, 968, 368)
    return beret, ear_r, ear_l


def nose_mouth_parts():
    src = load("nose_mouth")  # nose rows 365-378, mouth rows 402-407 (native)
    nose = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    nose.alpha_composite(src.crop((0, 0, W, 390)), (0, 0))
    mouth = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    mouth.alpha_composite(src.crop((0, 390, W, H)), (0, 390))
    return nose, mouth


def registered_layers():
    layers = {}
    layers["back_hair"] = load("back_hair")
    arm_r, arm_l = split_lr(load("arms"))
    layers["arm_R"], layers["arm_L"] = arm_r, arm_l
    layers["body_inner"] = load("body_inner")
    layers["face_base"] = load("face_base")
    nose, mouth_closed = nose_mouth_parts()
    layers["nose"] = nose
    for raw_name, base_id in [
        ("eye_sclera", "eye_{}_sclera"),
        ("eye_iris", "eye_{}_iris"),
        ("eye_highlight", "eye_{}_highlight_main"),
        ("lashes_lower", "eye_{}_lashes_lower"),
        ("lashes_upper", "eye_{}_lashes_upper"),
        ("eyes_closed", "eye_{}_closed"),
        ("brows", "brow_{}"),
    ]:
        r, l = split_lr(load(raw_name))
        layers[base_id.format("R")] = r
        layers[base_id.format("L")] = l
    layers["mouth_lip_open"] = load("mouth_open")
    layers["mouth_pout"] = load("mouth_pout")
    layers["mouth_closed"] = mouth_closed
    layers["hair_bangs"] = load("hair_front")
    beret, ear_r, ear_l = headwear_parts()
    layers["earring_R"], layers["earring_L"] = ear_r, ear_l
    layers["beret"] = beret
    return {k: clean(v) for k, v in layers.items()}


# id, name, nameZh, group, meshCols, meshRows, pivot(or None=bounds center)
PART_DEFS = [
    ("back_hair", "Back Hair", "后发", "hair", 16, 14, [881, 240]),
    ("arm_R", "Arm R", "右臂与宽袖", "body", 10, 14, [620, 700]),
    ("arm_L", "Arm L", "左臂与宽袖", "body", 10, 14, [1150, 700]),
    ("body_inner", "Body Inner", "白裙与外袍躯干", "body", 16, 36, [875, 560]),
    ("face_base", "Face Base", "脸模与颈", "head", 14, 14, [883, 340]),
    ("nose", "Nose", "鼻尖", "face", 2, 2, None),
    ("eye_R_sclera", "Eye R Sclera", "右眼白", "face", 8, 4, None),
    ("eye_L_sclera", "Eye L Sclera", "左眼白", "face", 8, 4, None),
    ("eye_R_iris", "Eye R Iris", "右虹膜", "face", 6, 6, None),
    ("eye_L_iris", "Eye L Iris", "左虹膜", "face", 6, 6, None),
    ("eye_R_highlight_main", "Eye R Highlight", "右眼高光", "face", 4, 4, None),
    ("eye_L_highlight_main", "Eye L Highlight", "左眼高光", "face", 4, 4, None),
    ("eye_R_lashes_lower", "Eye R Lashes Lower", "右下睫毛", "face", 6, 2, None),
    ("eye_L_lashes_lower", "Eye L Lashes Lower", "左下睫毛", "face", 6, 2, None),
    ("eye_R_lashes_upper", "Eye R Lashes Upper", "右上睫毛", "face", 8, 4, None),
    ("eye_L_lashes_upper", "Eye L Lashes Upper", "左上睫毛", "face", 8, 4, None),
    ("eye_R_closed", "Eye R Closed", "右闭眼", "face", 8, 4, None),
    ("eye_L_closed", "Eye L Closed", "左闭眼", "face", 8, 4, None),
    ("mouth_lip_open", "Mouth Open", "张口", "face", 8, 6, None),
    ("mouth_pout", "Mouth Pout", "嘟嘴", "face", 8, 4, None),
    ("mouth_closed", "Mouth Closed", "闭嘴微笑", "face", 8, 4, None),
    ("brow_R", "Brow R", "右眉", "face", 8, 2, None),
    ("brow_L", "Brow L", "左眉", "face", 8, 2, None),
    ("earring_R", "Earring R", "右耳坠", "accessory", 4, 8, [792, 380]),
    ("earring_L", "Earring L", "左耳坠", "accessory", 4, 8, [968, 380]),
    ("hair_bangs", "Hair Front", "前发侧发与麻花辫", "hair", 14, 16, [880, 200]),
    ("beret", "Beret", "贝雷帽与蝴蝶结", "accessory", 12, 10, [790, 180]),
]


def stack(layers, hide=()):
    canvas = Image.new("RGBA", (W, H), (242, 242, 245, 255))
    for pid, *_ in PART_DEFS:
        if pid in hide:
            continue
        canvas.alpha_composite(layers[pid], (0, 0))
    return canvas


def main():
    layers = registered_layers()
    if os.path.isdir(PACK):
        shutil.rmtree(PACK)
    os.makedirs(os.path.join(CHAR, "parts"))

    parts = []
    for z, (pid, name, name_zh, group, cols, rows, pivot) in enumerate(PART_DEFS):
        im = layers[pid]
        x0, y0, x1, y1 = bbox128(im)
        pad = 8
        x0, y0 = max(0, x0 - pad), max(0, y0 - pad)
        x1, y1 = min(W, x1 + pad), min(H, y1 + pad)
        im.crop((x0, y0, x1, y1)).save(os.path.join(CHAR, "parts", pid + ".png"))
        if pivot is None:
            pivot = [(x0 + x1) // 2, (y0 + y1) // 2]
        parts.append({
            "id": pid, "name": name, "nameZh": name_zh, "group": group,
            "zIndex": z, "pivot": pivot, "meshCols": cols, "meshRows": rows,
            "src": f"parts/{pid}.png",
            "bounds": {"x": x0, "y": y0, "w": x1 - x0, "h": y1 - y0},
            "visible": True, "opacity": 1,
        })
        print(pid, parts[-1]["bounds"])

    rig = {
        "schema": 2,
        "modelName": "qianwen-normal",
        "version": "1.0.0",
        "canvasWidth": W,
        "canvasHeight": H,
        "headPivot": [883, 460],
        "neckPivot": [883, 505],
        "eyeLCenter": [930, 334],
        "eyeRCenter": [827, 347],
        "mouthCenter": [879, 405],
        # 正常比例小脸开 faceTurn 头部曲面投影（大肥鱼经验：平移视差对
        # 小脸相对位移过大、动态脸崩）；chinHeight=(下巴455-眼线340)/眼距104。
        "faceTurn": {"chinHeight": 1.11},
        # bust 严禁写 true（parseRig 只接受对象/false/null，曾致加载失败）；
        # 明确写 false 关闭 bust 形变。
        "bust": False,
        "parts": parts,
    }
    with open(os.path.join(CHAR, "rig.json"), "w", encoding="utf-8") as f:
        json.dump(rig, f, ensure_ascii=False, indent=2)

    pack = {
        "schema": 1,
        "id": "qianwen",
        "creator": {"name": "guxixi278", "url": "https://github.com/guxixi278"},
        "order": 98,
        "accent": "#6366F1",
        "assetBase": ".",
        "rig": "rig.json",
        "avatar": {"candidates": ["avatar.png", "parts/face_base.png"],
                   "badgeStyle": "portrait"},
        "render": {"bangsShadow": {"alpha": 0.09, "offsetY": 5.5}},
        "license": "CC-BY-NC-ND-4.0",
        "i18n": {
            "zh-CN": {
                "name": "千问",
                "studioTitle": "千问 Studio",
                "tagline": "浅蓝紫长发 · 贝雷帽麻花辫正常比例 · 27 件（NB3 逐层生成）",
                "featureHint": "斜戴贝雷帽、耳坠与前置麻花辫摆动",
                "keywords": "千问 qianwen 贝雷帽 麻花辫 换角色",
            },
            "en": {
                "name": "Qianwen",
                "studioTitle": "Qianwen Studio",
                "tagline": "Pale blue-violet hair, beret and braid, normal proportions, 27 parts (NB3 layered)",
                "featureHint": "Tilted beret, earrings and front braid sway",
                "keywords": "qianwen beret braid switch character",
            },
        },
    }
    with open(os.path.join(CHAR, "pack.json"), "w", encoding="utf-8") as f:
        json.dump(pack, f, ensure_ascii=False, indent=2)

    with open(os.path.join(PACK, "langcore.json"), "w", encoding="utf-8") as f:
        json.dump({"schema": 1, "characters": [
            {"id": "qianwen", "pack": "characters/qianwen/pack.json"}]},
            f, ensure_ascii=False, indent=2)

    with open(os.path.join(CHAR, "LICENSE.md"), "w", encoding="utf-8") as f:
        f.write("""# License / 许可（草案，待权利人确认）

> 状态：草案。发布前须经角色权利人确认后生效。

本角色包的美术素材（立绘拆层图、头像、预览图）按
[Creative Commons Attribution-NonCommercial-NoDerivatives 4.0 International（CC BY-NC-ND 4.0）](https://creativecommons.org/licenses/by-nc-nd/4.0/)
授权：署名（BY）、非商业（NC）、禁止演绎（ND）。
商业推广及其他商用须事先取得原作者书面授权。

绑定数据（rig.json / pack.json）的使用遵循 LangCore Live2D Studio 角色包规范。

Artwork in this pack is licensed under CC BY-NC-ND 4.0 (draft, pending
rights-holder confirmation). Credit required; non-commercial use only;
no derivatives. Commercial use requires separate prior written permission
from the original creator.
""")

    with open(os.path.join(PACK, "README.md"), "w", encoding="utf-8") as f:
        f.write("""# 千问 · LangCore Live2D 角色包

《星见丘的六重奏》千问正常比例版：浅蓝紫长发、斜戴深蓝贝雷帽、
前置麻花辫、耳坠，白裙+深蓝宽袖外袍。

- 27 个部件（后发/双臂/躯干/脸模/双眼 12 件/嘴 3 件/双眉/耳坠 2 件/
  前发麻花辫/贝雷帽），画布 1752×2336，rig schema 2，faceTurn 开。
- 图层由 Gemini Nano Banana 3 逐层生成（Neon+高思考），headwear
  拆贝雷帽+双耳坠三件配准，其余原生同坐标。
- 试玩：https://langcore-live2d-studio.togetherconsider.workers.dev/?pkg=guxixi278/qianwen-live2d

美术素材 CC BY-NC-ND 4.0（草案，待权利人确认），见
characters/qianwen/LICENSE.md。
""")

    default = stack(layers, hide={
        "eye_R_closed", "eye_L_closed", "mouth_lip_open", "mouth_pout"})
    default.convert("RGB").save(os.path.join(BASE, "stack-registered-final.jpg"),
                                 quality=90)
    default.resize((876, 1168)).convert("RGB").save(
        os.path.join(PACK, "preview.jpg"), quality=88)
    default.crop((610, 10, 1140, 540)).resize((512, 512)).convert("RGB").save(
        os.path.join(CHAR, "avatar.png"))
    master = Image.open(os.path.expanduser(
        "~/workspace/user/伙伴设定图/正常立绘/千问-正常立绘.jpeg")).convert("RGB")
    mh = 1168
    master = master.resize((int(master.width * mh / master.height), mh))
    ours = default.resize((876, 1168)).convert("RGB")
    sheet = Image.new("RGB", (master.width + ours.width + 10, mh), "white")
    sheet.paste(master, (0, 0))
    sheet.paste(ours, (master.width + 10, 0))
    sheet.save(os.path.join(BASE, "gate-vs-master.jpg"), quality=88)
    print("pack written:", PACK, "parts:", len(parts))


if __name__ == "__main__":
    main()
