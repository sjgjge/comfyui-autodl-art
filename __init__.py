"""AutoDL.Art cloud API node for local ComfyUI.

Submits a hosted MiniMax H3 workflow task to autodl.art, polls until it
finishes, downloads the video into ComfyUI/output/autodl/ and previews it.

Token: paste your AutoDL.Art token (group: ComfyUI) into the node's token
field, or put it in token.txt next to this file, or set the AUTODL_TOKEN
environment variable. Warning: a token typed into the node field IS saved
if you save the workflow file - clear it before sharing a workflow.

Prices observed 2026-12-28 (recheck on the website): 768p = CNY 0.05/s peak
(08:00-24:00), CNY 0.04/s off-peak. Every run spends account balance.
"""

import base64
import io
import json
import os
import time
import urllib.error
import urllib.request

try:
    import folder_paths
except Exception:  # pragma: no cover - only inside ComfyUI
    folder_paths = None

BASE = "https://autodl.art/api/v1/comfyui/comfyui_workflow"

WORKFLOWS = {
    "H3 多图生视频15秒 (推荐)": "minimax_h3_image_audio_to_video_v2_15s",
    "H3 快速版 int8": "minimax_h3_adl_int8",
    "H3 首尾帧生视频": "minimax_h3_lightx2v",
    "H3 纯文字生视频": "minimax_h3_lightx2v_no_pic",
}

RESOLUTIONS = ["768p竖", "480p竖", "768p横", "480p横"]


def _load_token():
    token = os.environ.get("AUTODL_TOKEN", "").strip()
    if token:
        return token
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "token.txt")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return f.read().strip()
    return ""


def _call(method, url, token, body=None):
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = urllib.request.Request(url, data=data, method=method)
    req.add_header("Content-Type", "application/json")
    req.add_header("Authorization", token)  # raw token, no Bearer prefix
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", "replace")
        try:
            return e.code, json.loads(raw)
        except json.JSONDecodeError:
            return e.code, {"raw": raw[:2000]}


def _image_to_data_url(image):
    """ComfyUI IMAGE tensor [B,H,W,C] float 0-1 -> jpeg base64 data URL."""
    import numpy as np
    from PIL import Image

    arr = image[0].detach().cpu().numpy()
    arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="JPEG", quality=92)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def _result_url(payload):
    results = (payload.get("data") or {}).get("results") or []
    for item in results:
        if isinstance(item, str) and item.startswith("http"):
            return item
        if isinstance(item, dict):
            for key in ("url", "file_url", "video_url", "download_url"):
                if item.get(key):
                    return item[key]
    return None


class AutoDLH3Video:
    @classmethod
    def INPUT_TYPES(cls):
        optional = {
            "令牌": ("STRING", {"default": "", "tooltip": "AutoDL.Art 令牌（分组 ComfyUI）。粘贴到这里即可；保存工作流前记得清空，别把令牌发给别人。留空则读取 token.txt"}),
        }
        for i in range(1, 6):
            optional[f"参考图{i}"] = ("IMAGE",)
        return {
            "required": {
                "工作流": (list(WORKFLOWS.keys()),),
                "提示词": ("STRING", {"multiline": True, "default": ""}),
                "时长秒": ("INT", {"default": 10, "min": 1, "max": 15}),
                "分辨率": (RESOLUTIONS,),
                "种子": ("INT", {"default": 0, "min": 0, "max": 2**31 - 1}),
            },
            "optional": optional,
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("视频文件路径",)
    FUNCTION = "generate"
    CATEGORY = "AutoDL云端"
    OUTPUT_NODE = True

    def generate(self, 工作流, 提示词, 时长秒, 分辨率, 种子, **kwargs):
        token = (kwargs.get("令牌") or "").strip() or _load_token()
        if not token:
            raise RuntimeError(
                "AutoDL token not found. Paste your token into the node's "
                "token field (create it at autodl.art -> token management, "
                "group ComfyUI), or put it in token.txt next to the node."
            )
        if not 提示词.strip():
            raise RuntimeError("提示词不能为空")

        workflow_id = WORKFLOWS[工作流]
        body = {
            "prompt": 提示词,
            "duration": int(时长秒),
            "resolution": 分辨率,
            "seed": int(种子),
        }
        ref_index = 0
        for i in range(1, 6):
            image = kwargs.get(f"参考图{i}")
            if image is not None:
                body[f"ref_image_{ref_index}"] = _image_to_data_url(image)
                ref_index += 1

        print(f"[AutoDL] submitting {workflow_id} duration={时长秒}s "
              f"resolution={分辨率} ref_images={ref_index}")
        status, payload = _call("POST", f"{BASE}/{workflow_id}", token, body)
        data = payload.get("data") or {}
        task_id = data.get("task_id")
        if status >= 400 or not task_id:
            raise RuntimeError(
                f"AutoDL submit failed HTTP {status}: "
                f"{json.dumps(payload, ensure_ascii=False)[:500]}"
            )
        print(f"[AutoDL] task queued: {task_id}")

        deadline = time.time() + 1800
        last_state = None
        while time.time() < deadline:
            try:
                import comfy.model_management as mm
                mm.throw_exception_if_processing_interrupted()
            except ImportError:
                pass
            time.sleep(10)
            status, payload = _call("GET", f"{BASE}/result/{task_id}", token)
            data = payload.get("data") or {}
            state = data.get("status")
            if state != last_state:
                print(f"[AutoDL] status={state}")
                last_state = state
            if state == "SUCCESS":
                break
            if state == "FAILED":
                raise RuntimeError(
                    "AutoDL task FAILED: "
                    f"{json.dumps(payload, ensure_ascii=False)[:500]}"
                )
        else:
            raise RuntimeError(f"AutoDL task timed out after 30 min: {task_id}")

        url = _result_url(payload)
        if not url:
            raise RuntimeError(
                "AutoDL task succeeded but no result URL found: "
                f"{json.dumps(payload, ensure_ascii=False)[:500]}"
            )

        if folder_paths is not None:
            out_dir = os.path.join(folder_paths.get_output_directory(), "autodl")
        else:
            out_dir = os.path.join(os.getcwd(), "output", "autodl")
        os.makedirs(out_dir, exist_ok=True)
        filename = f"autodl_{task_id[:8]}_{time.strftime('%Y%m%d_%H%M%S')}.mp4"
        path = os.path.join(out_dir, filename)
        print(f"[AutoDL] downloading result to {path}")
        urllib.request.urlretrieve(url, path)
        print("[AutoDL] done")

        return {
            "ui": {
                "images": [
                    {
                        "filename": filename,
                        "subfolder": "autodl",
                        "type": "output",
                        "format": "video/mp4",
                    }
                ],
                "text": [path],
            },
            "result": (path,),
        }


NODE_CLASS_MAPPINGS = {"AutoDLH3Video": AutoDLH3Video}
NODE_DISPLAY_NAME_MAPPINGS = {"AutoDLH3Video": "AutoDL H3 生视频（云端）"}
