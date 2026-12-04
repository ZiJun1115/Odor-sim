"""装置搭建画布的 Streamlit 组件声明（必须在可导入的模块里声明，不能写在页面脚本里）。

器材图标直接读取 static/icons/*.svg，转成 data URI 交给画布：
不依赖 Streamlit 的静态文件服务（那需要 .streamlit/config.toml，且只在项目文件夹里启动时才生效）。
"""

import base64
from functools import lru_cache
from pathlib import Path

import streamlit.components.v1 as components

ROOT = Path(__file__).resolve().parents[1]
_canvas = components.declare_component("odor_builder", path=str(Path(__file__).resolve().parent / "builder_frontend"))


@lru_cache(maxsize=1)
def icon_data_uris() -> dict:
    out = {}
    for f in sorted((ROOT / "static" / "icons").glob("*.svg")):
        out[f.stem] = "data:image/svg+xml;base64," + base64.b64encode(f.read_bytes()).decode("ascii")
    return out


def builder_canvas(**kwargs):
    return _canvas(icons=icon_data_uris(), **kwargs)


_view3d = components.declare_component("odor_view3d", path=str(Path(__file__).resolve().parent / "view3d_frontend"))


def view3d(**kwargs):
    """3D 物理回放视图：layout = 画布布局，payload = anim3d.build_payload 的结果（None = 静态示意）。"""
    return _view3d(**kwargs)
