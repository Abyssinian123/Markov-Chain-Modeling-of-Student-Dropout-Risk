"""Shared portable CJK font discovery for locally generated charts."""

from matplotlib import font_manager


def chinese_font():
    installed = {entry.name for entry in font_manager.fontManager.ttflist}
    names = [
        "Microsoft YaHei",
        "Noto Sans CJK SC",
        "Source Han Sans SC",
        "PingFang SC",
        "SimHei",
        "WenQuanYi Micro Hei",
    ]
    return next((name for name in names if name in installed), "sans-serif")
