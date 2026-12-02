# CloudFrame

CloudFrame is a local workbench for reviewing photographs from a fixed, upward-looking daytime sky camera. It retains the supplied camera bytes, independent measured support, capture time and angular calibration with each finding.

## Start

Run `./start.sh` and open [CloudFrame](http://127.0.0.1:8429/). The compose project binds only to loopback. Set `CLOUDFRAME_WEB_PORT` for a different port. Stop the service with `docker compose stop` and keep the named inspection volume. If the locked offline wheels are available, put them in `.wheelhouse/` before building.

For standalone Python 3.11 use a virtual environment with `requirements.lock` and run `CLOUDFRAME_DATA=/path/to/new/station CLOUDFRAME_BIND=127.0.0.1 python -m cloudframe.web`. The direct server uses port 8080 by default. Change it with `CLOUDFRAME_PORT`.

## Inspect a station

1. Open **CF-05** for five independently generated procedural daylight frames, or use **New survey** and upload camera originals. Enter UTC capture time, the image coordinates of zenith, the horizon radius in detector pixels and the north direction clockwise from the top. The angular tools require these geometry values.
2. Click the original photo to read RGB and angular position. A pixel can have an angular position even when its original color was unavailable. Use the independent support view to see these gaps.
3. In **Angular sky coverage**, set a bearing range and an elevation band, or draw part of the image. For a known obstruction draw its polygon and choose **Keep marks as obstruction**. The report retains observed sky, observed obstruction, clipped sky and unmeasured area separately. **Horizon obstruction cues** reads connected dark foreground on the supported horizon, while **Glare and clipping footprint** measures the actual clipped core and nearby bright halo.
4. Draw along an edge in **Cloud edge sidebands**. The report reads each side at the stated original offset and withholds side-to-side contrast if either strip lacks support. **Registered sky comparison** brings a second capture onto the anchor detector grid. **Time series on one sky sector** sorts the selected originals by recorded time and reports both their individual and shared-support luminance.
5. Save a finding. Reopen it to reproduce the reading from its recorded inputs, inspect support, review status, download its grid or export a table. Click a saved evidence image to see the recorded source positions and read the nearest original pixels. The exact interpolated position is shown separately.
6. **Field handoff** exports chosen findings with raw photos and support, verifies the received ZIP and restores a separate study. A report-only bundle can be verified and inspected as a handoff summary. Import capture sets separately using the **Manifest example**. The import preview shows original roles and support before commit.

## Coordinates and limits

Original positions use zero-based pixel centres. The camera model assumes a zenith-facing equidistant lens with a circular horizon. Azimuth increases clockwise from north, and elevations below the recorded horizon are outside the angular measurement. Angular area is a projected pixel-centre estimate, given in steradians. Detector millimetres in optical tools use the recorded camera pixel scale. They do not estimate cloud size. Cloud-edge responses and foreground cues are image measurements. Use the same direction and imaging conditions for meaningful comparison.

Originals may be single-frame 8-bit PNG, TIFF, JPEG or WebP. Each image or separate monochrome support is limited to 18 MiB. Axes are 8–1024 pixels with at most 750,000 detector pixels. A photograph is EXIF-oriented before its support dimensions are checked. An alpha channel and an additional support mask may both restrict acquisition. A survey holds up to 36 photographs and 96 retained findings. Time-series analysis uses two to six same-grid captures. Batch intake accepts up to 16 captures with a 40 MiB compressed and 56 MiB expanded limit. Field handoffs accept at most 24 findings and are also subject to the archive size limits.

CF-05 is an invented roof station. Its background skyline stays fixed while cloud, glare, camera noise and support vary with each generated capture. The app does not forecast weather or infer atmospheric height from a single camera.

## Stereo translation baseline order

The **Stereo translation baseline order** tool (`stereo-baseline`, under *Fixed station*) implements the two-camera teaching-card work order on a 320×128 zero-based card. The primary camera is fixed and the secondary camera makes one eastward rail translation, so a real marker at height H shifts left by `p = 80 b / H` original pixels. Disparity is recorded in whole pixels with an exact half cell resolving to the larger disparity.

- **Plan mode** selects the primary capture alone. It verifies every work-card marker through the primary's own support mask, then keeps the full allowed height ranges (near board 4–5 m, far board 18–22 m) instead of substituting a nominal height. It reports the projected near-board column envelope against columns 8–170 and the worst-case shared far-board compatible-height band against the 1.8 m limit, and records what must be given up when both boards cannot be delivered together.
- **Verify mode** adds the independently imported secondary return frame (use the normal capture intake with its own photo and support mask). The actual baseline is read only from the magenta pointer on the ruler row (80 original pixels per metre, half-metre cells with half-cell ties resolving upward); a nominal `b` is never substituted and the primary original is never treated as the return frame.
- Near board full shape is signed only when both real cyan ends and the middle support hold in both independent originals and the projected segment stays within columns 8–170 across every allowed height; an out-of-range segment is not rescued by an unseen object shape. Far board height is signed only when both real colour centres are supported, one shared height fits both disparity readings, and the shared band is at most 1.8 m wide. Markers that are individually explainable but incompatible on one board reject the return.
- Every saved finding is reproducible from its recorded inputs, carries its evidence layers and review trail, and remains searchable after refresh through **Findings**.
