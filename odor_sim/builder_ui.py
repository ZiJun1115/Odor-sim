"""装置搭建画布的 Streamlit 组件声明（必须在可导入的模块里声明，不能写在页面脚本里）。"""

from pathlib import Path

import streamlit.components.v1 as components

builder_canvas = components.declare_component(
    "odor_builder", path=str(Path(__file__).resolve().parent / "builder_frontend"))
