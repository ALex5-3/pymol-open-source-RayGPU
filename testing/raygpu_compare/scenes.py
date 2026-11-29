"""
Scene definitions for the CPU versus GPU ray tracing comparison harness.

Each scene is a function that builds a fully specified scene in a freshly
reinitialized PyMOL session. Every setting that affects the ray traced image
is set explicitly, so that changes in PyMOL defaults do not silently change
the reference images.

Scenes are tagged with the GPU milestone they belong to (see
notes/ray-tracer-gpu-map.md). Milestone 1 scenes use only the features the
first GPU path is expected to support (orthoscopic camera, spheres,
cylinders, sausages, triangles, one light with opaque shadows, specular,
depth cue, solid background, ray_trace_mode 0, no transparency). Scenes with
a higher milestone exercise features that the GPU path should route to the
CPU fallback until they are implemented, so they double as fallback checks.
"""

import os

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
DATA_1HPV = os.path.join(REPO, "data", "tut", "1hpv.pdb")
DATA_PEPT = os.path.join(REPO, "data", "demo", "pept.pdb")

# Settings applied to every scene before the scene specific setup.
BASE_SETTINGS = {
    "orthoscopic": 1,
    "ray_trace_mode": 0,
    "antialias": 1,
    "ray_shadows": 1,
    "light_count": 2,
    "ambient": 0.14,
    "direct": 0.45,
    "reflect": 0.45,
    "specular": 1,
    "spec_reflect": 0.5,
    "shininess": 55,
    "depth_cue": 1,
    "ray_trace_fog": -1,
    "two_sided_lighting": -1,
    "ray_opaque_background": 1,
    "bg_rgb": "white",
    "transparency": 0.0,
    "cartoon_transparency": 0.0,
    "sphere_transparency": 0.0,
    "stick_transparency": 0.0,
    "field_of_view": 20.0,
    "ray_texture": 0,
    "ray_interior_color": -1,
}

SCENES = {}


def scene(name, milestone, features):
    """Register a scene builder."""

    def deco(fn):
        SCENES[name] = {
            "name": name,
            "milestone": milestone,
            "features": features,
            "build": fn,
            "doc": (fn.__doc__ or "").strip(),
        }
        return fn

    return deco


def apply_base(cmd):
    for key, value in BASE_SETTINGS.items():
        cmd.set(key, value)


def _load_1hpv(cmd):
    cmd.load(DATA_1HPV, "1hpv")
    cmd.remove("solvent")
    cmd.hide("everything")


# ----------------------------------------------------------------------
# Milestone 1: features the first GPU path must match
# ----------------------------------------------------------------------


@scene("cartoon", 1, ["triangles", "sausages", "shadows", "specular", "depth_cue"])
def cartoon(cmd):
    """1hpv protease as cartoon, colored by chain."""
    _load_1hpv(cmd)
    cmd.show("cartoon")
    cmd.color("skyblue", "chain A")
    cmd.color("salmon", "chain B")
    cmd.orient("1hpv")


@scene("sticks", 1, ["cylinders", "spheres", "shadows", "specular"])
def sticks(cmd):
    """Inhibitor (resn 478) and binding site residues as sticks."""
    _load_1hpv(cmd)
    cmd.show("sticks", "resn 478 or (byres (polymer within 5 of resn 478))")
    cmd.util.cbag("polymer")
    cmd.util.cbay("resn 478")
    cmd.orient("rep sticks")


@scene("spheres", 1, ["spheres", "shadows", "specular", "depth_cue"])
def spheres(cmd):
    """Whole protein as spheres (many overlapping sphere primitives)."""
    _load_1hpv(cmd)
    cmd.show("spheres")
    cmd.util.cbc("1hpv")
    cmd.orient("1hpv")
    cmd.zoom("1hpv", 2, complete=1)


@scene("surface", 1, ["triangles", "shadows", "specular"])
def surface(cmd):
    """Molecular surface of the dimer (large triangle mesh), colored by chain."""
    _load_1hpv(cmd)
    cmd.set("surface_quality", 0)
    cmd.show("surface", "polymer")
    cmd.color("palecyan", "chain A")
    cmd.color("lightpink", "chain B")
    cmd.orient("polymer")
    cmd.zoom("polymer", 3, complete=1)


@scene("ball_and_stick", 1, ["cylinders", "spheres", "no_shadows"])
def ball_and_stick(cmd):
    """Small peptide as ball and stick with shadows off."""
    cmd.load(DATA_PEPT, "pept")
    cmd.hide("everything")
    cmd.show("sticks")
    cmd.show("spheres")
    cmd.set("sphere_scale", 0.25)
    cmd.set("stick_radius", 0.15)
    cmd.util.cbag("pept")
    cmd.set("ray_shadows", 0)
    cmd.orient("pept")


# ----------------------------------------------------------------------
# Later milestones: expected to fall back to CPU at first
# ----------------------------------------------------------------------


@scene("perspective", 2, ["perspective", "cylinders", "spheres"])
def perspective(cmd):
    """Sticks scene with a perspective camera."""
    sticks(cmd)
    cmd.set("orthoscopic", 0)


@scene("transparent_surface", 2, ["transparency", "triangles", "cartoon"])
def transparent_surface(cmd):
    """Half transparent surface over a cartoon (persist loop)."""
    _load_1hpv(cmd)
    cmd.set("surface_quality", 0)
    cmd.show("cartoon")
    cmd.show("surface", "chain A")
    cmd.set("transparency", 0.5)
    cmd.color("wheat", "chain A")
    cmd.color("slate", "chain B")
    cmd.orient("1hpv")


@scene("outline", 2, ["ray_trace_mode_1", "triangles", "sausages"])
def outline(cmd):
    """Cartoon with ray_trace_mode 1 outlines (image space edge pass)."""
    cartoon(cmd)
    cmd.set("ray_trace_mode", 1)


@scene("multi_light", 2, ["light_count_4", "spheres", "cylinders"])
def multi_light(cmd):
    """Sticks scene lit by three directional lights plus ambient."""
    sticks(cmd)
    cmd.set("light_count", 4)


def get(names=None, milestone=None):
    """Return scene records, optionally filtered by name list or max milestone."""
    records = list(SCENES.values())
    if names:
        unknown = [n for n in names if n not in SCENES]
        if unknown:
            raise KeyError("unknown scene(s): " + ", ".join(unknown))
        records = [SCENES[n] for n in names]
    if milestone is not None:
        records = [r for r in records if r["milestone"] <= milestone]
    return records
