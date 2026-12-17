"""A system spec at another device count, with sustained-to-nameplate deflators.

The multi-box system files (`b200.multibox`, `h100.multibox`, `gb200.multibox`, ...) are
templates: the outer fabric tier's port count follows the device count they are loaded
at. These helpers do that resize, and scale the compute peak and memory bandwidth by
calibration factors. They used to live in `benchmark/validate/common.py`, which still
re-exports them.
"""

from __future__ import annotations

import dataclasses

from ..specs.system_spec import SystemSpec

__all__ = ["resize_outer_fabric_tier", "system_with_eta"]


def resize_outer_fabric_tier(system: SystemSpec, num_devices: int) -> SystemSpec:
    """For multi-tier systems, set the outer fabric tier's `ports` to
    `ceil(num_devices / inner_tier.ports)` so the IB tier scales with the
    declared cluster size. Inert for single-tier systems.

    Used to parameterize multibox templates (b200.multibox, b300.multibox,
    h100.multibox, h200.multibox) by `num_devices` rather than carrying one
    pre-shaped JSON per supported GPU count.
    """
    tp_chain = system.collective_fabrics.get("TP")
    if not isinstance(tp_chain, list) or len(tp_chain) < 2:
        return system
    inner_name = tp_chain[0]
    outer_name = tp_chain[-1]
    if inner_name == outer_name:
        return system
    inner_tier = system.fabrics[inner_name].tiers[0]
    n_boxes = (num_devices + inner_tier.ports - 1) // inner_tier.ports
    outer_fab = system.fabrics[outer_name]
    new_outer_tiers = [dataclasses.replace(outer_fab.tiers[0], ports=n_boxes), *outer_fab.tiers[1:]]
    new_outer = dataclasses.replace(outer_fab, tiers=new_outer_tiers)
    new_fabrics = {**system.fabrics, outer_name: new_outer}
    return dataclasses.replace(system, fabrics=new_fabrics)


def system_with_eta(
    system: SystemSpec,
    *,
    num_devices: int | None = None,
    flops_eta: float = 1.0,
    bw_eta: float = 1.0,
) -> SystemSpec:
    """Apply nameplate-to-sustained discount factors and override device count.

    `flops_eta ∈ (0, 1]` scales `device.peak_flops_TF` (effective compute peak).
    `bw_eta > 0` scales every memory tier's `bandwidth_GBps` (and the
    legacy `hbm_bandwidth_GBps` field on single-tier devices). It multiplies
    the sustained fraction the system spec already carries (`hbm_eta_beta`),
    so a fitted value above 1 is legal when that fraction is conservative for
    a setup; the product should stay at or below nameplate.
    `num_devices` overrides the cluster size if provided. For multi-tier
    systems it also auto-resizes the outer fabric tier's `ports` to match
    (so `b200.multibox` template loads correctly at any GPU count).
    Returns a new SystemSpec; the original is not mutated.
    """
    if num_devices is None:
        s = system
    else:
        s = dataclasses.replace(system, num_devices=num_devices)
        s = resize_outer_fabric_tier(s, num_devices)
    if flops_eta == 1.0 and bw_eta == 1.0:
        return s

    d = s.device
    new_d = dataclasses.replace(d, peak_flops_TF=d.peak_flops_TF * flops_eta)
    if bw_eta != 1.0:
        if d.tiers:
            new_tiers = [
                dataclasses.replace(t, bandwidth_GBps=t.bandwidth_GBps * bw_eta)
                for t in d.tiers
            ]
            new_d = dataclasses.replace(new_d, tiers=new_tiers)
        else:
            new_d = dataclasses.replace(new_d, hbm_bandwidth_GBps=d.hbm_bandwidth_GBps * bw_eta)
    return dataclasses.replace(s, device=new_d)
