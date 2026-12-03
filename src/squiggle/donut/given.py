"""Locator 'given': the donut pose is supplied in obs.meta['donut'] (synthetic scenes, or a hand click)."""
from ..registry import LOCATORS


@LOCATORS.register("given")
def given(obs, spec):
    return obs.meta["donut"]
