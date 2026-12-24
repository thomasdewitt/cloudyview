"""The start page: its three modes, its ways in, and the way back to it."""

import re

import pytest


def mode(tab):
    return tab.page.locator('#mode-toggle [aria-checked="true"]').text_content()


def choices(tab):
    return tab.page.locator(".hero .own:visible").all_inner_texts()


def test_a_new_visitor_gets_basic_mode(tab, base):
    tab.page.goto(f"{base}/soar/")
    tab.page.wait_for_selector("#fly-less:visible")
    assert mode(tab) == "Basic mode"
    assert [c.split("\n")[0] for c in choices(tab)] == [
        "Fly less detailed clouds", "Fly more detailed clouds"]
    assert not tab.page.locator("#rail").is_visible()


def test_the_mode_picked_is_kept(tab):
    tab.visit("basic")
    for name in ("Research mode", "Cyberpunk mode", "Basic mode", "Research mode"):
        tab.page.locator("#mode-toggle button", has_text=name).click()
        assert mode(tab) == name
    tab.page.reload()
    assert mode(tab) == "Research mode"


def test_research_mode_lists_every_demo(tab, demos):
    tab.visit("research")
    tab.page.wait_for_selector("#rail button")
    assert tab.page.locator("#rail button").count() == len(demos.ids)
    assert "Render your own 3D cloud volume" in choices(tab)


def test_the_page_says_what_it_will_draw_with(tab):
    tab.visit("basic")
    # "warn" where the adapter's textures are the least WebGPU promises.
    tab.page.wait_for_selector("#capability.good, #capability.warn")
    assert re.match(r"WebGPU is available on .+ Fields up to [\d,]+",
                    tab.page.locator("#capability").inner_text().replace("\n", " "))


def test_no_adapter_at_first_is_asked_for_again(tab):
    """A browser just started, or whose GPU process starts anew, has none for
    the first request; the page took that for the machine's last word."""
    tab.page.add_init_script("""{
      const ask = GPU.prototype.requestAdapter;
      window.__asked = 0;
      GPU.prototype.requestAdapter = function (...of) {
        return ++window.__asked < 3 ? Promise.resolve(null) : ask.apply(this, of); };
    }""")
    tab.visit("basic")
    tab.page.wait_for_selector("#capability.good, #capability.warn")
    assert tab.js("window.__asked") >= 3


def test_a_demo_on_the_list_flies(tab, demos):
    tab.visit("research")
    tab.page.wait_for_selector("#rail button")
    tab.page.locator("#rail button").nth(demos.ids.index(demos.small)).click()
    tab.loaded()
    assert tab.js("soar.scene.demoMeta.id") == demos.small


# The mean level of the view as a frame draws it at an exposure of 2, at one of
# 8, and at that with the white point down from 30 to 4: what passes on the
# scene's light in place of a picture of it answers to neither.
LEVELS = """async () => {
  const { createOfflineTarget } = await import("./capture.js");
  const { device, renderer } = soar;
  const size = [256, 144];
  soar._capturing = true;
  await new Promise((ok) => setTimeout(ok, 300));
  const { texture, view, format } = createOfflineTarget(device, size, "levels");
  const out = [];
  for (const [exposure, toneMapWhitePoint] of [[2, 30], [8, 30], [8, 4]]) {
    renderer.resetAccumulation();
    await renderer.drawFrame(view, format, size,
      { ...soar._viewKwargs(), frameIndex: 0, exposure, toneMapWhitePoint },
      { deltaSeconds: null });
    const buffer = device.createBuffer({ size: 1024 * size[1],
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const encoder = device.createCommandEncoder();
    encoder.copyTextureToBuffer({ texture }, { buffer, bytesPerRow: 1024 }, size);
    device.queue.submit([encoder.finish()]);
    await buffer.mapAsync(GPUMapMode.READ);
    const levels = new Uint8Array(buffer.getMappedRange());
    out.push(levels.reduce((sum, v, i) => sum + (i % 4 < 3 ? v : 0), 0));
    buffer.destroy();
  }
  texture.destroy();
  soar._capturing = false;
  return out;
}"""


@pytest.mark.parametrize("name, ground", [("basic", "ocean"), ("cyberpunk", "city")])
def test_the_button_flies_the_less_detailed_clouds(tab, name, ground):
    tab.visit(name)
    tab.page.locator("#fly-less:enabled").click()
    tab.loaded()
    assert tab.js("soar.ui.mode") == name
    assert tab.js("Boolean(soar.scene.city)") == (ground == "city")
    tab.open("capture", "capture")
    assert tab.button("Behold").is_disabled() == (ground == "city")
    dark, bright, whiter = tab.js(LEVELS)
    assert bright > 1.2 * dark and whiter > bright


def test_the_night_city_is_lit_by_the_moon(tab):
    """In words too: neither the menu nor its panel speaks of the sun."""
    tab.visit("cyberpunk")
    tab.page.locator("#fly-less:enabled").click()
    tab.loaded()
    row = tab.menu().row("sun")
    assert "Moon position" in row.inner_text() and "moon to the NW" in row.inner_text()
    row.click()
    words = tab.page.locator("#menu").inner_text().lower()
    assert "moon zenith" in words and "moon azimuth" in words
    assert not any(w in words for w in ("sun", "solar", "midday", "golden", "time of day"))
    tab.button("Moonset").click()
    assert "Current: moonset" in tab.menu().row("sun").inner_text()


def test_back_to_the_start_page(tab, demos):
    tab.fly(demos.small, "basic")
    tab.menu().row("leave").click()
    tab.page.wait_for_url("**/soar/")            # without the ?demo that flew it
    tab.page.wait_for_selector("#viewer", state="hidden")
    assert choices(tab)


def test_a_long_compile_is_counted_off(tab):
    """The city's programs take a graphics driver that has not met them from a
    quarter of a minute to over half of one: the loading screen says how far
    it is. Here each program is slow, one after another."""
    tab.page.add_init_script("""{
      const build = GPUDevice.prototype.createRenderPipelineAsync;
      let last = Promise.resolve();
      GPUDevice.prototype.createRenderPipelineAsync = function (...of) {
        const built = build.apply(this, of);
        last = last.then(() => new Promise((done) => { setTimeout(done, 150); }));
        return last.then(() => built);
      };
    }""")
    tab.visit("cyberpunk")
    tab.page.locator(".hero .own:visible").first.click()
    counted = re.compile(r"Compiling the shaders… \((\d+) of (\d+)\)")
    seen = []
    while len(seen) < 3:
        tab.until("/\\(\\d+ of \\d+\\)/.test(document.getElementById('loading-stage').textContent)"
                  " || document.getElementById('loading').hidden", "a count", 60)
        found = counted.search(tab.page.locator("#loading-stage").text_content())
        assert found and not tab.js("document.getElementById('loading').hidden"), seen
        done, of = map(int, found.groups())
        assert 0 <= done <= of and of > 1
        if not seen or done > seen[-1]:
            seen.append(done)
    assert seen == sorted(seen)
    tab.loaded()
