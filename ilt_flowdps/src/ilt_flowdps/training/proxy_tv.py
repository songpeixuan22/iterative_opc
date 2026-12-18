"""SFT uses the same functional Adam refinement as frozen inference."""

from ..sampling.proxy_tv import proxy_tv_config, refine_proxy_tv

__all__ = ["proxy_tv_config", "refine_proxy_tv"]
