# webgl-model-extractor

A browser extension that extracts models and textures out of WebGL web applications.

It hooks the page's own graphics calls, reconstructs the geometry the GPU was
asked to draw, and writes a single **glTF 2.0 binary (`.glb`)** with materials,
textures, node transforms and instancing.

Built for WebGL2 model viewers.

> Extracting assets may be against a site's terms of service. Assets may be copyrighted.

## Quickstart

```bash
git clone https://github.com/binbuf/webgl-model-extractor.git
cd webgl-model-extractor
npm install
npm run build
```

That writes `dist/chrome` and `dist/firefox`. Then load it unpacked:

- **Chrome** — `chrome://extensions` → enable Developer mode → *Load unpacked* →
  select `dist/chrome`.
- **Firefox 128+** — `about:debugging` → *This Firefox* → *Load Temporary
  Add-on* → select `dist/firefox/manifest.json`.

Now open a page with 3D content, **orbit the camera so it is actively drawing**,
and press <kbd>Alt</kbd>+<kbd>Shift</kbd>+<kbd>R</kbd>. A `.glb` downloads.

That last part is the most common reason a capture fails: most viewers render on
demand and sit idle. Nudge the scene, then trigger.

Four ways to trigger, all equivalent:

| Trigger | Notes |
| --- | --- |
| <kbd>Alt</kbd>+<kbd>Shift</kbd>+<kbd>R</kbd> | Rebindable at `chrome://extensions/shortcuts` |
| Toolbar button | Shows live status and counts |
| Right-click → *Capture 3D scene* | Works on frames and canvases |
| <kbd>F8</kbd> in the page | Configurable in Options; ignored while typing |

If the 3D view is in an `<iframe>`, use the toolbar button or the keyboard
shortcut — those reach every frame in the tab.

## Output

One `.glb` containing positions, normals, tangents, every UV set, vertex colors,
PBR materials, embedded PNG textures at their true resolution, a node hierarchy
preserving each object's transform, and instanced draws expanded to one node per
instance sharing a single mesh.

Wavefront OBJ is available in Options for tools that need it, but it cannot
carry PBR materials, vertex colors, multiple UV sets, skinning or hierarchy.

Everything runs locally. The extension makes no network requests.

## What it handles

| | |
| --- | --- |
| **Works well** | WebGL2 model viewers. Geometry is captured by re-running the page's own vertex shader through transform feedback, so quantized, skinned and procedurally deformed meshes come out correct rather than guessed at. |
| **Partial** | Materials beyond base color. Engines that name their samplers generically (`Texture0`, `Texture7`) defeat name-based slot matching, so slots are decided from the pixels instead — which is deliberately conservative. A texture it cannot positively type is still embedded, just not wired into a slot; look for `extras.unassignedTextures`. Scenes land in camera space when the shader only exposes a modelView matrix. |
| **Not supported** | WebGL1 falls back to reading raw vertex attributes, so quantized positions decode wrong and rigged meshes export in bind pose. Renderers running on an `OffscreenCanvas` in a Web Worker are unreachable. Cube, 3D and 2D-array samplers are detected and reported but not exported. WebGPU has a backend but is unproven against real sites. |

Only what is drawn in the captured frame ends up in the file. Anything culled,
occluded or LOD-swapped out is not there.

## Troubleshooting

Raise the log level to `debug` in Options first — the console names the specific
failure.

| Symptom | Cause |
| --- | --- |
| Nothing happens | Usually no context in this frame, or the page has not drawn. The console says which. |
| *"No WebGL context in this frame."* | The canvas is in an iframe. Use the toolbar button or keyboard shortcut. |
| *"The page has not drawn a frame."* | The app is idle. Interact with the scene and trigger again. |
| *"Unidentified vertex attributes."* | The shader defeated all three tiers of attribute detection. The reported attribute names are the useful thing to put in a bug report. |
| Textures are the wrong size | Dimensions are tracked from the GL calls, so this is rare. When they cannot be determined the fallback size in Options applies. |

The overlay's **Copy diagnostics** button puts a full trace on the clipboard.

## Development

```bash
npm run build     # dist/chrome and dist/firefox
npm run watch     # rebuild on change; reload the extension to pick it up
npm test          # unit: exporters, geometry decoding, shader analysis
npm run test:e2e  # end-to-end: real extension, real browser
```

There is no `manifest.json` in the source tree — `build.mjs` generates one per
target.

`npm run test:e2e` needs Playwright's full Chromium
(`npx playwright install chromium`), not the default headless shell: the shell
cannot load extensions, and stable Chrome 137+ no longer honours
`--load-extension`.

### Capturing from a real site, reproducibly

The interesting failures only happen on real pages, so there is a harness that
drives one end to end without a human holding the browser:

```bash
npm run rip -- <url> [--gpu hardware] [--headed] [--settle ms] [--set key=value]
npm run verify -- <file.glb>
```

`rip` loads the built extension into Chromium, finds the frame that is actually
rendering, nudges on-demand renderers into drawing, and writes the `.glb`
alongside the extension's diagnostics, the page console and the capture's stage
timeline — on failure too, which is when they matter. `--set` overrides any
extension setting for the run.

`verify` grades a capture on three independent axes and writes a JSON scorecard
next to it: **structure** (duplicate draws, unreferenced vertices, attribute
coverage, bytes per triangle), **conformance** (the Khronos glTF-Validator), and
**usability** (a headless Blender import reporting objects, materials, images
with real pixels and UV coverage, plus a rendered preview PNG). Blender and the
validator are both optional; `verify` degrades rather than failing.

The three axes are not redundant. The capture this harness was built to diagnose
passed the validator with zero errors and zero warnings while being completely
unusable: no textures, no UVs, position-only meshes, and the whole scene in the
file twice.

### Debugging a page

`window.__webglRipper` is exposed on captured pages:

```js
__webglRipper.contexts      // WebGL contexts hooked in this frame
__webglRipper.gpuDevices    // WebGPU devices hooked in this frame
__webglRipper.settings      // resolved settings
__webglRipper.capture()     // trigger a capture
__webglRipper.cancel()      // abort one in progress
__webglRipper.diagnostics() // full log dump
```

## Issues

Include browser version, OS, the site, and the output of **Copy diagnostics**.

> This extension is not published on the Chrome Web Store or on AMO. Anything
> you find there under this name was not published by the author.
