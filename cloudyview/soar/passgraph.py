"""The passes a surface is drawn in, as shader/manifest.json lists them.

A surface that is traced before the march (the night city) declares there its
`targets` (textures of the picture's size) and its `passes`: what each reads
at group 1, what it writes, and its draws, each a fragment entry of the
surface's module over the whole picture. This module makes the textures and
pipelines and encodes the passes; web/soar/passgraph.js is the browser's twin,
over the same list.

A pass with a `depth` target draws against it in one of two ways:

- "test": "always" or "nearer". The shader writes the depth, and a fragment
  stands if it is nearer than what is there (or always).
- "class": k. The draw touches only the pixels whose stored depth is k / 16:
  the viewport's depth range is closed on that value, so every fragment of
  the draw has it exactly, and the test is "equal" against a depth the pass
  does not write. The GPU then drops the other pixels before the shader
  runs, which is what lets each class of surface have a small shader of its
  own.

A target listed `over` another may take the other's texture: by the time it
is written nothing reads the other any more. The browser does that. This host
draws a frame in bands, which a shared texture would carry wrongly from one
to the next, so here every target has its own.
"""

from . import shader

CLASS_STEP = 1.0 / 16.0

_SAMPLE_TYPE = {"rgba32uint": "uint", "rgba32float": "unfilterable-float",
                "rgba16float": "unfilterable-float"}


def surface_passes(surface: str) -> list:
    """The passes `surface` is drawn in, in order; none for one the march
    draws itself (the sea)."""
    return shader.manifest()["surfaces"][surface].get("passes", [])


def surface_targets(surface: str) -> dict:
    return shader.manifest()["surfaces"][surface].get("targets", {})


class PassGraph:
    """`surface`'s passes on `device`. `scene_layout` is group 0's, and
    `table_layout` group 2's: what the surface has worked out once
    (blocktable.py)."""

    def __init__(self, device, wgpu, surface: str, scene_layout,
                 table_layout):
        self.device, self.wgpu = device, wgpu
        self.targets = surface_targets(surface)
        self.passes = surface_passes(surface)
        self._layouts = []
        self.pipeline_specs = {}
        for p in self.passes:
            group = device.create_bind_group_layout(entries=[
                {"binding": int(b), "visibility": wgpu.ShaderStage.FRAGMENT,
                 "texture": {
                     "sample_type": _SAMPLE_TYPE[self.targets[t]["format"]],
                     "view_dimension": "2d"}}
                for b, t in p["reads"].items()])
            self._layouts.append(group)
            layout = device.create_pipeline_layout(
                bind_group_layouts=[scene_layout, group, table_layout])
            formats = tuple(self.targets[t]["format"] for t in p["writes"])
            for d in p["draws"]:
                self.pipeline_specs[self._key(p, d)] = dict(
                    entry=d["entry"], formats=formats, layout=layout,
                    depth_stencil=self._depth_stencil(p, d))

    @staticmethod
    def _key(p, d):
        return p["name"], d["entry"]

    def _depth_stencil(self, p, d):
        if "depth" not in p:
            return None
        if "class" in d:
            write, compare = False, "equal"
        else:
            write = True
            compare = {"always": "always", "nearer": "less"}[d["test"]]
        return {"format": self.targets[p["depth"]]["format"],
                "depth_write_enabled": write, "depth_compare": compare}

    def make_targets(self, size) -> dict:
        """The textures for pictures of `size` (w, h), by target name."""
        usage = self.wgpu.TextureUsage
        out = {}
        for name, spec in self.targets.items():
            out[name] = self.device.create_texture(
                size=(*size, 1), dimension="2d", format=spec["format"],
                usage=(usage.RENDER_ATTACHMENT | usage.TEXTURE_BINDING
                       | usage.COPY_SRC))
        return out

    def bind(self, textures: dict) -> list:
        """Group 1 of each pass over `textures` (make_targets')."""
        return [self.device.create_bind_group(
                    layout=layout, entries=[
                        {"binding": int(b),
                         "resource": textures[t].create_view()}
                        for b, t in p["reads"].items()])
                for p, layout in zip(self.passes, self._layouts)]

    def encode(self, encoder, scene_group, table_group, pipelines: dict,
               textures: dict, groups: list, size, rows=None,
               timestamps=None) -> None:
        """Every pass, over the whole picture or the `rows` (y, count) of it.
        `pipelines` by pipeline_specs' keys. `timestamps(name)`, when given,
        gives a pass's timestamp_writes."""
        w, h = size
        y, count = rows or (0, h)
        for p, group in zip(self.passes, groups):
            # A band is cleared as it is drawn: the first band clears the
            # target and the later ones keep it.
            first = y == 0
            load = "clear" if first else "load"
            desc = dict(color_attachments=[
                {"view": textures[t].create_view(), "load_op": load,
                 "store_op": "store",
                 "clear_value": tuple(self.targets[t]["clear"])}
                for t in p["writes"]])
            by_class = any("class" in d for d in p["draws"])
            if "depth" in p:
                view = textures[p["depth"]].create_view()
                desc["depth_stencil_attachment"] = (
                    {"view": view, "depth_read_only": True} if by_class else
                    {"view": view, "depth_load_op": load,
                     "depth_store_op": "store",
                     "depth_clear_value": self.targets[p["depth"]]["clear"]})
            if timestamps is not None:
                desc["timestamp_writes"] = timestamps(p["name"])
            rp = encoder.begin_render_pass(**desc)
            rp.set_bind_group(0, scene_group)
            rp.set_bind_group(1, group)
            rp.set_bind_group(2, table_group)
            for d in p["draws"]:
                rp.set_pipeline(pipelines[self._key(p, d)])
                z = CLASS_STEP * d["class"] if "class" in d else None
                rp.set_viewport(0, 0, w, h, *((0.0, 1.0) if z is None
                                              else (z, z)))
                rp.set_scissor_rect(0, y, w, count)
                rp.draw(3)
            rp.end()
