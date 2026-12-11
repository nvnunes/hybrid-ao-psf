(() => {
  const root = document.getElementById("hybrid-visualize-sketch");
  const byId = name => root.querySelector("#hv-" + name);
  const api = (window.HYBRID_VISUALIZE_API || "").replace(/\/$/, "");
  const system = byId("system");
  const atmosphere = byId("air");
  const wave = byId("wave");
  const lineCenter = byId("etc-line-center");
  const zoom = byId("zoom");
  const lockFov = byId("lock-fov");
  const psfContours = byId("psf-contours");
  const status = byId("status");
  const field = byId("field");
  const svgNamespace = "http://www.w3.org/2000/svg";
  const percent = new Intl.NumberFormat("en-US", {style: "percent", maximumFractionDigits: 1});
  const signedContribution = new Intl.NumberFormat("en-US", {
    minimumFractionDigits: 1, maximumFractionDigits: 1, signDisplay: "exceptZero",
  });
  const guideRows = [...root.querySelectorAll("[data-guide-star]")];
  const addGuide = byId("add-guide");
  const psfColours = [[16, 25, 46], [38, 55, 96], [105, 79, 149], [190, 104, 138], [248, 175, 127], [255, 239, 183]];
  const densityColours = {
    light: [[237, 244, 241], [38, 116, 108]],
    dark: [[37, 59, 60], [128, 212, 195]],
  };
  const darkMode = window.matchMedia("(prefers-color-scheme: dark)");
  const themeKey = "hybrid-visualize-theme";
  let themePreference = localStorage.getItem(themeKey);
  let catalog;
  let coverage;
  let latestResult;
  let lockedFovMas = null;
  let profileRevision = 0;
  let predictionRevision = 0;
  let pending = null;
  let predicting = false;
  let active = null;
  const etcView = window.createHybridEtcView({
    root,
    request,
    downloadFile: path => window.location.assign(api + path),
    paintMap: image => paint("etc-map", image, psfColours, null),
    paintSource: (name, image, widthMas, heightMas) => paint(
      "etc-" + name, image, psfColours, widthMas / image.pixel_scale_mas, heightMas / image.pixel_scale_mas
    ),
    showScale: (name, limit) => showScale("etc-" + name, limit),
  });
  const wavelength = () => wave.valueAsNumber;

  function setStatus(text, state = "") {
    status.textContent = text;
    status.dataset.state = state;
  }

  function setPredictionStatus(text, state) {
    setStatus(latestResult ? text + " · showing previous prediction" : text, state);
  }

  async function request(path, options, timeout = 15000) {
    const signal = AbortSignal.timeout(timeout);
    try {
      const response = await fetch(api + path, {...options, signal});
      const data = await response.json();
      if (!response.ok) throw Object.assign(new Error(data.error), {status: response.status});
      return data;
    } catch (error) {
      if (signal.aborted || error instanceof TypeError) {
        throw new Error("The prediction service did not respond. Reload to try again.", {cause: error});
      }
      throw error;
    }
  }

  const selection = () => ({system: system.value, profile: atmosphere.value});
  const visibleGuides = () => guideRows.filter(row => !row.hidden);
  const fieldPoint = name => field.querySelector('[data-point="' + name + '"]');
  const fieldRadius = () => coverage?.field_radius_arcsec ?? 60;
  const fieldScale = () => 105 / fieldRadius();
  const clip = (value, low, high) => Math.max(low, Math.min(high, value));

  function placeInField(name, x, y) {
    const distance = Math.hypot(x, y);
    const scale = distance > fieldRadius() ? fieldRadius() / distance : 1;
    byId(name + "-x").value = Math.trunc(x * scale * 100) / 100;
    byId(name + "-y").value = Math.trunc(y * scale * 100) / 100;
  }

  function position(name) {
    const x = byId(name + "-x").valueAsNumber;
    const y = byId(name + "-y").valueAsNumber;
    if (Math.hypot(x, y) <= fieldRadius() + 1e-6) return [x, y];
    return null;
  }

  function updateControls() {
    const scale = fieldScale();
    for (const name of ["science", ...visibleGuides().map(row => row.dataset.guideStar)]) {
      const coordinates = position(name);
      if (!coordinates) continue;
      const [x, y] = coordinates;
      fieldPoint(name).setAttribute("transform", `translate(${140 + x * scale} ${125 - y * scale})`);
    }
    const zenith = byId("za");
    const value = wavelength();
    const formatted = value.toFixed(2);
    const display = Number(formatted) === value ? formatted : wave.value;
    lineCenter.defaultValue = display;
    lineCenter.value = display;
    byId("wave-label").textContent = display + " µm";
    byId("za-label").textContent = zenith.value + "°";
    wave.setAttribute("aria-valuetext", wave.value + " micrometres");
    zenith.setAttribute("aria-valuetext", zenith.value + " degrees");
  }

  function setSlider(name, bounds, format, restoreDefault) {
    const slider = byId(name);
    const value = restoreDefault ? Number(slider.defaultValue) : slider.valueAsNumber;
    [slider.min, slider.max] = bounds;
    // Anchor the step to the fitted range and leave exact endpoints reachable.
    slider.step = name === "wave" ? "0.01" : "0.5";
    const stepCount = (bounds[1] - bounds[0]) / Number(slider.step);
    if (Math.abs(stepCount - Math.round(stepCount)) > 1e-6) slider.step = "any";
    slider.value = clip(value, ...bounds);
    slider.disabled = bounds[0] === bounds[1];
    slider.nextElementSibling.replaceChildren(...bounds.map(value => {
      const label = document.createElement("span");
      label.textContent = format(value);
      return label;
    }));
  }

  function applyCoverage(available, restoreSliders = false) {
    setSlider("wave", available.wavelength_um, value => value.toFixed(2) + " µm", restoreSliders);
    lineCenter.min = wave.min;
    lineCenter.max = wave.max;
    lineCenter.step = wave.step;
    lineCenter.disabled = wave.disabled;
    setSlider("za", available.zenith_deg, value => value + "°", restoreSliders);
    const tick = field.querySelectorAll(".axis");
    tick.forEach((label, index) => {
      const sign = index === 0 || index === 3 ? "−" : "+";
      label.textContent = sign + available.field_radius_arcsec + "″";
    });
    const lgs = field.querySelector(".lgs-markers");
    lgs.replaceChildren(...available.lgs_arcsec.map(([x, y]) => {
      const star = document.createElementNS(svgNamespace, "text");
      star.setAttribute("x", 140 + x * fieldScale());
      star.setAttribute("y", 125 - y * fieldScale());
      star.textContent = "★";
      return star;
    }));
    for (const row of guideRows) {
      const magnitude = byId(row.dataset.guideStar + "-mag");
      [magnitude.min, magnitude.max] = available.magnitude ?? ["", ""];
      if (available.magnitude) magnitude.value = clip(magnitude.valueAsNumber, ...available.magnitude);
    }
    for (const name of ["science", ...guideRows.map(row => row.dataset.guideStar)]) {
      const x = byId(name + "-x").valueAsNumber;
      const y = byId(name + "-y").valueAsNumber;
      const distance = Math.hypot(x, y);
      if (Number.isFinite(distance) && distance > fieldRadius()) placeInField(name, x, y);
    }
    updateControls();
  }

  function paint(name, image, colours, viewWidth = Infinity, viewHeight = null) {
    const {width, height, pixel_scale_mas: scale} = image;
    const pixels = typeof image.pixels === "string"
      ? Uint8Array.from(atob(image.pixels), character => character.charCodeAt(0)) : image.pixels;
    const rgba = new ImageData(width, height);
    for (let i = 0; i < pixels.length; i++) {
      const level = pixels[i] * (colours.length - 1) / 255;
      const low = Math.min(Math.floor(level), colours.length - 2);
      for (let channel = 0; channel < 3; channel++) {
        rgba.data[4 * i + channel] = colours[low][channel]
          + (level - low) * (colours[low + 1][channel] - colours[low][channel]);
      }
      rgba.data[4 * i + 3] = 255;
    }
    const view = byId(name);
    if (viewWidth === null) {
      view.width = width;
      view.height = height;
      view.getContext("2d").putImageData(rgba, 0, 0);
      return;
    }
    const source = document.createElement("canvas");
    source.width = width;
    source.height = height;
    source.getContext("2d").putImageData(rgba, 0, 0);
    const cropWidth = viewHeight === null ? Math.min(width, height, viewWidth) : viewWidth;
    const cropHeight = viewHeight ?? cropWidth;
    view.width = Math.ceil(cropWidth);
    view.height = Math.ceil(cropHeight);
    const context = view.getContext("2d");
    if (cropWidth > width || cropHeight > height) {
      context.fillStyle = `rgb(${colours[0].join(" ")})`;
      context.fillRect(0, 0, view.width, view.height);
    }
    context.drawImage(
      source, (width - cropWidth) / 2, (height - cropHeight) / 2, cropWidth, cropHeight,
      0, 0, view.width, view.height
    );
    return cropWidth * scale / 2;
  }

  function showScale(name, limit) {
    const axis = byId(name + "-axis");
    const extent = Math.round(limit) + " mas";
    axis.firstElementChild.textContent = "−" + extent;
    axis.lastElementChild.textContent = extent;
    axis.classList.add("has-scale");
  }

  function drawCovariance(lo, range) {
    const [[xx, xy], [, yy]] = lo.covariance_mas2;
    const spread = Math.hypot(xx - yy, 2 * xy);
    const major = Math.sqrt(Math.max(0, (xx + yy + spread) / 2)) * 90 / range;
    const minor = Math.sqrt(Math.max(0, (xx + yy - spread) / 2)) * 90 / range;
    const angle = Math.atan2(-2 * xy, xx - yy) * 90 / Math.PI;
    byId("ellipse").setAttribute("transform", `rotate(${angle} 90 90)`);
    byId("contour1").setAttribute("rx", major);
    byId("contour1").setAttribute("ry", minor);
    byId("contour2").setAttribute("rx", 2 * major);
    byId("contour2").setAttribute("ry", 2 * minor);
    byId("principal").setAttribute("d", `M${90 - 2 * major} 90H${90 + 2 * major}`);
  }

  function drawContours(name, contours, range, describe) {
    const scale = 90 / range;
    const paths = contours.map(contour => {
      const path = document.createElementNS(svgNamespace, "path");
      const commands = contour.lines.map(line => line.map(([x, y], index) =>
        (index === 0 ? "M" : "L") + (90 + x * scale).toFixed(2) + " " + (90 - y * scale).toFixed(2)
      ).join(" ")).join(" ");
      path.setAttribute("d", commands);
      const title = document.createElementNS(svgNamespace, "title");
      title.textContent = describe(contour);
      path.append(title);
      return path;
    });
    byId(name).replaceChildren(...paths);
  }

  function setLoView(distribution) {
    const density = distribution && Boolean(latestResult);
    byId("view-covariance").setAttribute("aria-pressed", String(!distribution));
    byId("view-distribution").setAttribute("aria-pressed", String(distribution));
    byId("density").hidden = !density;
    byId("covariance").toggleAttribute("hidden", distribution || !latestResult);
    byId("covariance-key").hidden = distribution || !latestResult;
    byId("density-contours").toggleAttribute("hidden", !density);
    byId("density-key").hidden = !density;
    const plot = byId("lo-plot");
    plot.classList.toggle("show-density", density);
    plot.setAttribute("aria-label", distribution
      ? "Low-order displacement density in milliarcseconds with 50, 80 and 95 percent contours"
      : "One- and two-sigma contours of the low-order covariance");
  }

  function drawDensity() {
    const colours = densityColours[document.documentElement.dataset.theme];
    return paint("density", latestResult.lo.density, colours);
  }

  function lockedCropWidth(pixelScale) {
    return clip(lockedFovMas / pixelScale, Number(zoom.min), Number(zoom.max));
  }

  function configureZoom(result) {
    const {ho, full} = result;
    const maximum = Math.min(ho.width, ho.height, full.width, full.height);
    const minimum = Math.min(10, maximum);
    const width = latestResult ? zoom.valueAsNumber : Math.round(360 / ho.pixel_scale_mas);
    zoom.min = minimum;
    zoom.max = maximum;
    zoom.value = lockedFovMas === null ? clip(width, minimum, maximum) : lockedCropWidth(ho.pixel_scale_mas);
    zoom.disabled = minimum === maximum;
    lockFov.disabled = false;
  }

  function drawPsfs() {
    const pixelScale = latestResult.ho.pixel_scale_mas;
    const width = lockedFovMas === null ? zoom.valueAsNumber : lockedCropWidth(pixelScale);
    zoom.setAttribute("aria-valuetext", lockedFovMas === null
      ? width + " by " + width + " pixels"
      : Math.round(width * pixelScale) + " mas across");
    for (const name of ["ho", "full"]) {
      const image = latestResult[name];
      const range = paint(name, image, psfColours, width);
      showScale(name, range);
      drawContours(name + "-contours", image.contours, range,
        ({peak_fraction}) => `${percent.format(peak_fraction)} of peak intensity`);
      byId(name).hidden = false;
    }
    showPsfContours();
    etcView.drawPsf();
  }

  function showPsfContours() {
    const visible = latestResult && psfContours.getAttribute("aria-pressed") === "true";
    for (const name of ["ho", "full"]) {
      byId(name + "-contours").toggleAttribute("hidden", !visible);
      byId(name + "-key").hidden = !visible;
    }
  }

  function applyTheme() {
    const dark = themePreference === "dark" || (themePreference !== "light" && darkMode.matches);
    document.documentElement.dataset.theme = dark ? "dark" : "light";
    byId("theme-light").setAttribute("aria-pressed", String(!dark));
    byId("theme-dark").setAttribute("aria-pressed", String(dark));
    if (latestResult) drawDensity();
  }

  function setTheme(theme) {
    themePreference = theme;
    localStorage.setItem(themeKey, theme);
    applyTheme();
  }

  function render(result) {
    configureZoom(result);
    latestResult = result;
    drawPsfs();
    for (const name of ["ho", "full"]) {
      const image = result[name];
      const levels = image.contours.map(({peak_fraction}) => percent.format(peak_fraction));
      byId(name + "-key").firstElementChild.textContent = levels.join(", ") + " of peak";
      byId(name + "-width").textContent = image.fwhm_mas.toFixed(1) + " mas";
      byId(name + "-ee").textContent = (image.ee100 * 100).toFixed(1) + "%";
      byId(name + "-strehl").textContent = (image.strehl_ratio * 100).toFixed(1) + "%";
    }
    const range = drawDensity();
    drawCovariance(result.lo, range);
    drawContours("density-contours", result.lo.density.contours, range,
      ({probability}) => `${Math.round(100 * probability)}% probability`);
    showScale("lo", range);
    byId("tilt-anisoplanatism").textContent = result.lo.tilt_anisoplanatism_rms_mas.toFixed(1);
    byId("finite-bandwidth").textContent = signedContribution.format(result.lo.finite_bandwidth_contribution_mas);
    byId("coma").textContent = signedContribution.format(result.lo.coma_contribution_mas);
    byId("noise").textContent = result.lo.noise_rms_mas.toFixed(1);
    byId("total").textContent = result.lo.total_rms_mas.toFixed(1);
    byId("rms").textContent = result.lo.total_rms_mas.toFixed(1) + " mas";
    setLoView(byId("view-distribution").getAttribute("aria-pressed") === "true");
  }

  async function predict() {
    if (!coverage || predicting) return;
    const revision = predictionRevision;
    const ngs = visibleGuides().map(({dataset}) => ({
      position_arcsec: position(dataset.guideStar),
      magnitude: byId(dataset.guideStar + "-mag").valueAsNumber,
    }));
    const science = position("science");
    if (!science || ngs.some(star => !star.position_arcsec)) {
      setPredictionStatus(`Enter x and y within ${fieldRadius()}″ of field centre`, "error");
      return;
    }
    if (ngs.some(star => !Number.isFinite(star.magnitude))) {
      setPredictionStatus("Enter a magnitude for each guide star", "error");
      return;
    }
    const body = {
      ...selection(), ngs,
      science_arcsec: science,
      wavelength_um: wavelength(),
      zenith_deg: byId("za").valueAsNumber,
    };
    predicting = true;
    try {
      const result = await request("/api/predict", {
        method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body),
      });
      if (revision === predictionRevision) {
        render(result);
        etcView.setObservation(body, wavelength());
        setStatus("");
      }
    } catch (error) {
      if (revision === predictionRevision) setPredictionStatus(error.message, "error");
    } finally {
      predicting = false;
      if (revision !== predictionRevision && pending === null) void predict();
    }
  }

  function queuePrediction() {
    etcView.setObservation(null, wavelength());
    predictionRevision++;
    if (latestResult && coverage) setPredictionStatus("Updating prediction", "loading");
    window.clearTimeout(pending);
    pending = window.setTimeout(() => {
      pending = null;
      void predict();
    }, 110);
  }

  function chooseProfiles() {
    const selected = catalog.systems.find(item => item.id === system.value);
    atmosphere.replaceChildren(...selected.profiles.map(name => new Option(name, name)));
    etcView.setInstrument(selected.etc);
  }

  async function selectProfile({restoreSliders = false} = {}) {
    const revision = ++profileRevision;
    predictionRevision++;
    coverage = null;
    lineCenter.disabled = true;
    etcView.setObservation(null, wavelength());
    setPredictionStatus(`Loading ${system.value} · ${atmosphere.value}`, "loading");
    try {
      const available = await request("/api/profile?" + new URLSearchParams(selection()));
      if (revision === profileRevision) {
        coverage = available;
        applyCoverage(available, restoreSliders);
        setPredictionStatus("Computing first prediction", "loading");
        queuePrediction();
      }
    } catch (error) {
      if (revision === profileRevision) setPredictionStatus(error.message, "error");
    }
  }

  function setGuideVisibility(row, visible) {
    row.hidden = !visible;
    fieldPoint(row.dataset.guideStar).toggleAttribute("hidden", !visible);
  }

  function updateGuideButtons() {
    const count = visibleGuides().length;
    addGuide.disabled = count === guideRows.length;
    for (const guide of guideRows) guide.querySelector("button").disabled = count === 1;
  }

  function showGuide(row, visible) {
    setGuideVisibility(row, visible);
    updateGuideButtons();
    updateControls();
    queuePrediction();
  }

  byId("reset").addEventListener("click", () => {
    active = null;
    for (const input of byId("psf-settings").querySelectorAll('input[type="number"]')) {
      input.value = input.defaultValue;
    }
    for (const row of guideRows) setGuideVisibility(row, true);
    updateGuideButtons();
    setLoView(false);
    if (coverage) {
      applyCoverage(coverage, true);
      queuePrediction();
    } else {
      void selectProfile({restoreSliders: true});
    }
  });

  addGuide.addEventListener("click", () => {
    const row = guideRows.find(guide => guide.hidden);
    if (!row) return;
    showGuide(row, true);
    byId(row.dataset.guideStar + "-x").focus();
  });
  for (const row of guideRows) {
    row.querySelector("button").addEventListener("click", () => {
      if (visibleGuides().length === 1) return;
      showGuide(row, false);
      const next = root.querySelector("[data-guide-star]:not([hidden]) .remove-guide:enabled");
      (next || addGuide).focus();
    });
  }

  function move(event) {
    if (!active) return;
    const point = new DOMPoint(event.clientX, event.clientY).matrixTransform(field.getScreenCTM().inverse());
    placeInField(active,
      Math.round((point.x - 140) / fieldScale()), Math.round((125 - point.y) / fieldScale())
    );
    updateControls();
    queuePrediction();
  }

  field.addEventListener("pointerdown", event => {
    if (event.button !== 0 || event.target.closest(".lgs-markers")) return;
    event.preventDefault();
    active = event.target.closest("[data-point]")?.dataset.point || "science";
    field.setPointerCapture(event.pointerId);
    move(event);
  });
  field.addEventListener("pointermove", move);
  field.addEventListener("lostpointercapture", () => { active = null; });
  lineCenter.addEventListener("change", () => {
    if (!lineCenter.reportValidity()) return;
    const previous = wavelength();
    wave.valueAsNumber = lineCenter.valueAsNumber;
    updateControls();
    if (wavelength() !== previous) queuePrediction();
  });
  root.addEventListener("input", event => {
    if (event.target === zoom) {
      if (lockedFovMas !== null) lockedFovMas = zoom.valueAsNumber * latestResult.ho.pixel_scale_mas;
      drawPsfs();
    } else if (event.target instanceof HTMLInputElement && !event.target.closest("#hv-etc-settings")) {
      updateControls();
      queuePrediction();
    }
  });
  lockFov.addEventListener("click", () => {
    const locking = lockedFovMas === null;
    lockedFovMas = locking ? zoom.valueAsNumber * latestResult.ho.pixel_scale_mas : null;
    lockFov.setAttribute("aria-pressed", String(locking));
    drawPsfs();
  });
  byId("view-covariance").addEventListener("click", () => setLoView(false));
  byId("view-distribution").addEventListener("click", () => setLoView(true));
  psfContours.addEventListener("click", () => {
    psfContours.setAttribute("aria-pressed", String(psfContours.getAttribute("aria-pressed") !== "true"));
    showPsfContours();
  });
  for (const theme of ["light", "dark"]) {
    byId("theme-" + theme).addEventListener("click", () => setTheme(theme));
  }
  darkMode.addEventListener("change", applyTheme);
  applyTheme();
  system.addEventListener("change", () => {
    chooseProfiles();
    void selectProfile();
  });
  atmosphere.addEventListener("change", selectProfile);

  async function start() {
    setStatus("Connecting to prediction service", "loading");
    try {
      catalog = await request("/api/catalog");
      system.replaceChildren(...catalog.systems.map(({id}) => new Option(id, id)));
      chooseProfiles();
      byId("reset").disabled = false;
      await selectProfile();
    } catch (error) {
      setStatus(error.message, "error");
    }
  }

  void start();
})();
